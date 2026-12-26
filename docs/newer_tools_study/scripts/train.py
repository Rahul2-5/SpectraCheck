"""Train the demo-only model for newer AI tools from the output of ``recipe.py train``.

    python train.py MODEL.joblib PREFIX...

Each PREFIX stands for PREFIX.npy and PREFIX.csv. A version that was not measured for an image is
NaN there and is left out. MODEL.joblib is a dictionary with three fitted
scikit-learn models: "patch" judges one patch, "image" judges the mean and the spread of an image's
patches, and "vote" turns the mean patch score and the image score into a probability.

"patch" and "image" are small neural networks on the frequency features. On validation images they
were right about 3 points more often than kernel models of the same kind as the project's SVM, which
got no better with more training images. Trained again, the model is not the same to the last digit.
"""

import copy
from pathlib import Path
import sys

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

SEED = 42
NETWORKS = {  # layer sizes, regularization, passes over the training rows
    "patch": {"layers": (256, 64), "alpha": 0.01, "epochs": 12},
    "image": {"layers": (256, 64), "alpha": 0.1, "epochs": 16},
}
LIMIT = 8.0  # standard deviations; stops single extreme features from deciding alone
KEPT_ASIDE = 0.1  # share of the images that only the vote learns from
ROWS_AT_ONCE = 4000


def load(prefixes):
    """All training images: images x versions x patches x features, and their table.

    Images with fewer versions than others get NaN for the missing ones.

    Sorted by file name, so that the random choices below do not depend on the order of the parts.
    """
    images = pd.concat([pd.read_csv(prefix + ".csv") for prefix in prefixes], ignore_index=True)
    images["file"] = images["file"].map(lambda path: Path(path).name)
    if images["file"].duplicated().any():
        raise ValueError("An image is listed twice")
    order = np.argsort(images["file"].to_numpy(str))
    parts = [np.load(prefix + ".npy", mmap_mode="r") for prefix in prefixes]
    versions = max(part.shape[1] for part in parts)
    values = np.full((len(images), versions, *parts[0].shape[2:]), np.nan, np.float32)
    place, first = np.argsort(order), 0
    for part in parts:
        values[place[first : first + len(part)], : part.shape[1]] = part
        first += len(part)
    return values, images.iloc[order].reset_index(drop=True)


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


def fit_network(rows, labels, weight, layers, alpha, epochs):
    """Fit one network. Its weights are averaged over the second half of the passes.

    The average was better than the last pass on validation images, for both networks.
    """
    scaler = StandardScaler().fit(rows)
    limiter = FunctionTransformer(np.clip, kw_args={"a_min": -LIMIT, "a_max": LIMIT})
    rows = limiter.fit_transform(scaler.transform(rows)).astype(np.float32)
    network = MLPClassifier(layers, alpha=alpha, batch_size=512, learning_rate_init=0.001, random_state=SEED)
    rng, average = np.random.default_rng(SEED), None
    for epoch in range(epochs):
        drawn = rng.choice(len(rows), len(rows), p=weight / weight.sum())
        network.partial_fit(rows[drawn], labels[drawn], classes=[0, 1])
        count = epoch + 1 - epochs // 2
        if count == 1:
            average = copy.deepcopy(network)
        elif count > 1:
            for mean, latest in zip(average.coefs_ + average.intercepts_, network.coefs_ + network.intercepts_):
                mean += (latest - mean) / count
    return Pipeline([("scale", scaler), ("limit", limiter), ("network", average)])


def log_odds(network, rows):
    """Score of a fitted network: below 0 for real, above 0 for AI."""
    parts = [network.predict_proba(rows[i : i + ROWS_AT_ONCE].astype(np.float64)) for i in range(0, len(rows), ROWS_AT_ONCE)]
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
    output, prefixes = Path(sys.argv[1]), sys.argv[2:]
    values, images = load(prefixes)
    labels = images["y"].to_numpy(int)
    aside = np.random.default_rng(SEED).random(len(images)) < KEPT_ASIDE
    weight = image_weights(images, ~aside)
    patch_count = values.shape[2]
    measured = np.isfinite(values[:, :, 0, 0])
    image, version = np.nonzero(measured & ~aside[:, None])
    learning = values[image, version]  # one row per measured version: patches x features
    own_weight = balance_versions(weight[image], labels[image], version)
    model = {
        "patch": fit_network(
            learning.reshape(-1, learning.shape[-1]),
            labels[image].repeat(patch_count),
            own_weight.repeat(patch_count),
            **NETWORKS["patch"],
        ),
        "image": fit_network(whole_image(learning), labels[image], own_weight, **NETWORKS["image"]),
    }
    image, version = np.nonzero(measured & aside[:, None])
    own = labels[image]
    own_weight = balance_versions(weight[image], own, version)
    own_weight /= own_weight.mean()
    own_scores = scores(model, values[image, version][:, None]).reshape(-1, 2)
    model["vote"] = LogisticRegression(C=1000).fit(own_scores, own, own_weight)
    right = model["vote"].predict(own_scores) == own
    print(f"{len(images)} images, {int(labels.sum())} of them AI")
    print(f"Images kept aside: {right[own == 1].mean():.1%} of AI found, {right[own == 0].mean():.1%} of real kept")
    joblib.dump(model, output, compress=3)


if __name__ == "__main__":
    main()
