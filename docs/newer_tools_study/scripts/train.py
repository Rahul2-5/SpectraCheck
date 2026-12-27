"""Train the demo-only model for newer AI tools from the output of ``recipe.py train``.

    python train.py MODEL.joblib PREFIX...

Each PREFIX stands for PREFIX.npy and PREFIX.csv. A version that was not measured for an image is
NaN there and is left out. MODEL.joblib is a dictionary with three fitted scikit-learn models:
"patch" judges one patch, "image" judges the mean and the spread of an image's patches, and "vote"
turns the mean patch score and the image score into a probability.

"patch" and "image" are teams of small neural networks on the frequency features. The networks of a
team differ in their random start and order only, and the team's score is the mean of their scores.
A team is stored as one network, so the demo needs nothing special. On validation images networks
were right about 3 points more often than kernel models of the same kind as the project's SVM, which
got no better with more training images. Trained again, the model is not the same to the last digit.

The networks are trained side by side, one per processor. The scaled rows lie in a temporary folder
meanwhile, about 50 kB per image; the environment variable TMPDIR chooses another place.
"""

from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
import os
from pathlib import Path
import sys
import tempfile

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(name, "1")  # one process per processor is used instead

import joblib
import numpy as np
import pandas as pd
from scipy.linalg import block_diag
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

SEED = 42
TEAM = 4  # networks of each kind
NETWORKS = {
    # units per layer; share of the units that every training step leaves out at random, so that a
    # network cannot remember single images; pull of the weights towards zero; passes over the rows
    "patch": {"layers": (512, 128), "left_out": 0.2, "decay": 2e-5, "epochs": 12},
    "image": {"layers": (512, 128), "left_out": 0.5, "decay": 2e-4, "epochs": 16},
}
BATCH = 512
LIMIT = 8.0  # standard deviations; stops single extreme features from deciding alone
KEPT_ASIDE = 0.1  # share of the images that only the vote learns from
IMAGES_AT_ONCE = 2000
ROWS_AT_ONCE = 100 * BATCH


class Images:
    """All training images: one table, and the features of their versions, read from the disk in pieces.

    The table is sorted by file name, so that the random choices below do not depend on the order
    of the parts. Images can have fewer versions than others.
    """

    def __init__(self, prefixes):
        tables = [pd.read_csv(prefix + ".csv").assign(part=i) for i, prefix in enumerate(prefixes)]
        table = pd.concat([table.assign(row=range(len(table))) for table in tables], ignore_index=True)
        table["file"] = table["file"].map(lambda path: Path(path).name)
        if table["file"].duplicated().any():
            raise ValueError("An image is listed twice")
        self.table = table.iloc[np.argsort(table["file"].to_numpy(str))].reset_index(drop=True)
        self.parts = [np.load(prefix + ".npy", mmap_mode="r") for prefix in prefixes]
        self.measured = np.zeros((len(table), max(part.shape[1] for part in self.parts)), bool)
        for number, part in enumerate(self.parts):
            rows = np.flatnonzero(self.table["part"] == number)
            self.measured[rows, : part.shape[1]] = np.isfinite(part[:, :, 0, 0])[self.table["row"][rows]]

    def pieces(self, wanted):
        """Of the wanted images and versions: their numbers, and versions x patches x features."""
        for number, part in enumerate(self.parts):
            rows = np.flatnonzero(self.table["part"] == number)
            rows = rows[np.argsort(self.table["row"][rows])]
            for start in range(0, len(rows), IMAGES_AT_ONCE):
                block = rows[start : start + IMAGES_AT_ONCE]
                image, version = np.nonzero(wanted[block, : part.shape[1]])
                if len(image):
                    values = part[self.table["row"][block].to_numpy()]
                    yield block[image], version, values[image, version]


def image_weights(images, used):
    """AI and real count the same; inside a class a source counts with the root of its size."""
    weight = images.groupby(["y", "model"])["model"].transform("size").to_numpy(float) ** -0.5
    for label in (0, 1):
        of_class = images["y"].to_numpy() == label
        weight[of_class] /= weight[of_class & used].sum()
    return weight / weight[used].mean()


def balance_versions(weight, labels, version):
    """Let AI and real count the same inside every version, too.

    Some images have fewer versions than others. Without this, a version that is more frequent
    among the AI images would itself count as a sign of AI.
    """
    weight = weight.astype(float)
    for number in np.unique(version):
        rows = version == number
        half = weight[rows].sum() / 2
        for label in (0, 1):
            weight[rows & (labels == label)] *= half / weight[rows & (labels == label)].sum()
    return weight


def whole_image(values):
    """Mean and spread over the patches."""
    return np.concatenate([values.mean(-2), values.std(-2)], axis=-1)


def patch_rows(values):
    """One row per patch."""
    return values.reshape(-1, values.shape[-1])


def save_scaled(images, wanted, rows_of, path):
    """Fit the scaling, and save the scaled rows of all wanted versions in half precision."""
    scaler = StandardScaler()
    count = sum(len(scaler.partial_fit(rows).scale_) and len(rows)
                for rows in (rows_of(values) for _, _, values in images.pieces(wanted)))
    limiter = FunctionTransformer(np.clip, kw_args={"a_min": -LIMIT, "a_max": LIMIT, "dtype": np.float32})
    result = np.lib.format.open_memmap(path, "w+", np.float16, (count, len(scaler.scale_)))
    first = 0
    for _, _, values in images.pieces(wanted):
        rows = rows_of(values)
        result[first : first + len(rows)] = limiter.transform(scaler.transform(rows))
        first += len(rows)
    result.flush()
    return [("scale", scaler), ("limit", limiter)]


def fit_network(rows, labels, weight, seed, layers, left_out, decay, epochs):
    """Fit one network on scaled rows with Adam and the log loss; return its weights and offsets.

    scikit-learn's own training cannot leave units out. Rows are drawn by their weight. The result is
    the average over the second half of the passes, which was better than the last pass.
    """
    rng, sizes = np.random.default_rng(seed), [rows.shape[1], *layers, 1]
    weights = [(rng.uniform(-1, 1, pair) * (6 / sum(pair)) ** 0.5).astype(np.float32) for pair in zip(sizes, sizes[1:])]
    values = weights + [np.zeros(size, np.float32) for size in sizes[1:]]
    first, second = ([np.zeros_like(value) for value in values] for _ in range(2))
    depth, step, share, kept = len(layers), 0, weight / weight.sum(), np.float32(1 / (1 - left_out))
    for epoch in range(epochs):
        drawn = rng.choice(len(rows), len(rows), p=share)
        drawn = drawn[: max(1, len(drawn) // BATCH) * BATCH]
        for start in range(0, len(drawn), ROWS_AT_ONCE):
            some = drawn[start : start + ROWS_AT_ONCE]
            inputs, wanted = rows[some].astype(np.float32), labels[some].astype(np.float32)[:, None]
            for low in range(0, len(some), BATCH):
                outputs, active = [inputs[low : low + BATCH]], []
                for layer in range(depth):
                    output = outputs[-1] @ values[layer] + values[depth + 1 + layer]
                    active.append(((output > 0) & (rng.random(output.shape, np.float32) >= left_out)) * kept)
                    outputs.append(output * active[-1])
                score = outputs[-1] @ values[depth] + values[-1]
                error = (1 / (1 + np.exp(-score)) - wanted[low : low + BATCH]) / np.float32(len(score))
                slopes = [None] * len(values)
                for layer in range(depth, -1, -1):
                    slopes[layer] = outputs[layer].T @ error + np.float32(decay) * values[layer]
                    slopes[depth + 1 + layer] = error.sum(0)
                    if layer:
                        error = (error @ values[layer].T) * active[layer - 1]
                step += 1
                rate = np.float32(0.001 * (1 - 0.999**step) ** 0.5 / (1 - 0.9**step))
                for value, slope, mean, square in zip(values, slopes, first, second):
                    mean += np.float32(0.1) * (slope - mean)
                    square += np.float32(0.001) * (slope * slope - square)
                    value -= rate * mean / (np.sqrt(square) + np.float32(1e-8))
        count = epoch + 1 - epochs // 2
        if count == 1:
            average = [value.copy() for value in values]
        elif count > 1:
            for value, latest in zip(average, values):
                value += (latest - value) / np.float32(count)
    return average[: depth + 1], average[depth + 1 :]


def one_network(team):
    """Store several networks as one: its score is the mean of their scores."""
    weights, offsets = zip(*team)
    first, *middle, last = zip(*weights)
    joined = [np.hstack(first), *(block_diag(*layer) for layer in middle), np.vstack(last) / len(team)]
    network = MLPClassifier([layer.shape[1] for layer in joined[:-1]], batch_size=2)
    network.partial_fit(np.zeros((2, len(joined[0])), np.float32), [0, 1], classes=[0, 1])  # sets the rest
    for name in ("_optimizer", "_best_coefs", "_best_intercepts"):  # only for more training, 60 MB
        vars(network).pop(name, None)
    network.coefs_ = [layer.astype(np.float32) for layer in joined]
    network.intercepts_ = [np.concatenate(layer) for layer in list(zip(*offsets))[:-1]] + [np.mean([o[-1] for o in offsets], 0)]
    return network


def fit_member(folder, name, seed, settings):
    """One network of a team, in a process of its own."""
    own = np.load(Path(folder) / "own.npz")
    rows = np.load(Path(folder) / f"{name}.npy", mmap_mode="r")
    repeats = len(rows) // len(own["labels"])
    return fit_network(rows, own["labels"].repeat(repeats), own["weight"].repeat(repeats), seed, **settings)


def log_odds(network, rows):
    """Score of a fitted network: below 0 for real, above 0 for AI."""
    parts = [network.predict_proba(rows[i : i + 4000].astype(np.float64)) for i in range(0, len(rows), 4000)]
    real, ai = np.clip(np.concatenate(parts), 1e-7, None).T
    return np.log(ai / real)


def scores(model, values):
    """Mean patch score and image score of every version of every image."""
    shape = values.shape
    patch = log_odds(model["patch"], values.reshape(-1, shape[-1])).reshape(shape[:3]).mean(2)
    image = log_odds(model["image"], whole_image(values).reshape(-1, 2 * shape[-1])).reshape(shape[:2])
    return np.stack([patch, image], axis=-1)


def main():
    if len(sys.argv) < 3:
        raise SystemExit(__doc__)
    output, images = Path(sys.argv[1]), Images(sys.argv[2:])
    labels = images.table["y"].to_numpy(int)
    aside = np.random.default_rng(SEED).random(len(labels)) < KEPT_ASIDE
    weight = image_weights(images.table, ~aside)

    def rows_of_versions(wanted):
        """Labels and weights of the wanted versions, in the order of ``pieces``."""
        numbers = [(image, version) for image, version, _ in images.pieces(wanted)]
        image, version = (np.concatenate(both) for both in zip(*numbers))
        return labels[image], balance_versions(weight[image], labels[image], version)

    learning = images.measured & ~aside[:, None]
    own, own_weight = rows_of_versions(learning)
    steps, networks = {}, {}
    with tempfile.TemporaryDirectory() as folder, ProcessPoolExecutor(mp_context=get_context("spawn")) as pool:
        np.savez(Path(folder) / "own.npz", labels=own, weight=own_weight)
        for name, rows_of in (("patch", patch_rows), ("image", whole_image)):
            steps[name] = save_scaled(images, learning, rows_of, Path(folder) / f"{name}.npy")
            networks[name] = [pool.submit(fit_member, folder, name, SEED + number, NETWORKS[name]) for number in range(TEAM)]
        model = {name: Pipeline([*steps[name], ("network", one_network([member.result() for member in team]))])
                 for name, team in networks.items()}
    voting = images.measured & aside[:, None]
    own, own_weight = rows_of_versions(voting)
    own_weight /= own_weight.mean()
    own_scores = np.concatenate([scores(model, values[:, None])[:, 0] for _, _, values in images.pieces(voting)])
    model["vote"] = LogisticRegression(C=1000).fit(own_scores, own, own_weight)
    right = model["vote"].predict(own_scores) == own
    print(f"{len(labels)} images, {int(labels.sum())} of them AI")
    print(f"Images kept aside: {right[own == 1].mean():.1%} of AI found, {right[own == 0].mean():.1%} of real kept")
    joblib.dump(model, output, compress=3)


if __name__ == "__main__":
    main()
