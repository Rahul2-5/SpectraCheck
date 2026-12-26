"""Download the study's training images again and check every one against its recorded hash.

    python collect.py FOLDER [SOURCE...]

The sources are openfake, openimages, sun397, spaq, rapidata, flickr, newer_tools, earlier_checks
and made_by_people; without a SOURCE, all are downloaded, about 30 GB. Each source gets its own folder
with an ``index.csv``, ready for ``recipe.py``. A second run only downloads what is missing.

    python collect.py --project DATA_ROOT FOLDER

lists the project's own training images from its data folder (``splits.csv`` and
``audit/active_manifest.csv``). It never reads the rows of the other splits.
"""

from collections.abc import Iterator
import hashlib
from pathlib import Path
import random
import sys
import tarfile
import urllib.request
import zipfile

from huggingface_hub import HfApi, HfFileSystem
import pandas as pd
import pyarrow.parquet as pq

PHOTO_TABLES = {  # source: dataset, revision, rows taken per file, seed
    "openimages": ("finedet/openimages", "d492ad4d6c43af64c27bad62a1cdd6a39c6efaa7", 60, 7),
    "sun397": ("1aurent/SUN397", "07ddcfe3001fcab521ad88230f2064dc335237e7", 40, 8),
}
PHONE_PHOTOS = ("chaofengc/IQA-PyTorch-Datasets", "f97c4f5dbdbdea7039bc9b80db808313347b1bef", "spaq.tgz")
LISTED_PARTS = {  # source: dataset, revision, columns with an image; the list names the parts
    "openfake": ("ComplexDataLab/OpenFake", "d55c35d7425ae688a161c5026000352e0e91d331", ["image"]),
    "rapidata": ("Rapidata/text-to-image-human-feedback-benchmark", "1fbf36fb97f6d9dbc8848d500ed88224dac1ffc9", ["image1", "image2"]),
    "flickr": ("common-canvas/commoncatalog-cc-by", "80f50fe4a1ca937f37a11be3f8eee5199d776ff3", ["jpg"]),
}


def identity(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()[:20]


def listed_parts(source: str, wanted: pd.DataFrame) -> Iterator[bytes]:
    """The list names the file and the row group ("file.parquet#50") of every image."""
    files = HfFileSystem(token=False)
    repository, revision, columns = LISTED_PARTS[source]
    for part in wanted["part"].unique():
        name, group = part.rsplit("#", 1)
        with files.open(f"datasets/{repository}@{revision}/{name}", block_size=2**23) as stream:
            rows = pq.ParquetFile(stream).read_row_group(int(group), columns=columns).to_pylist()
        for value in (row[column] for row in rows for column in columns):
            if value:
                yield value["bytes"] if isinstance(value, dict) else value


def single_files(wanted: pd.DataFrame) -> Iterator[bytes]:
    """The list names the dataset, its revision and the file ("dataset@revision/file.png")."""
    files = HfFileSystem(token=False)
    for part in wanted["part"]:
        yield files.cat_file(f"datasets/{part}")


def files_in_archives(wanted: pd.DataFrame) -> Iterator[bytes]:
    """The list names a table and its row group, or an archive and its file ("photos.zip#a/1.png")."""
    files = HfFileSystem(token=False)
    places = wanted["part"].str.partition("#")
    for archive, members in places.groupby(0)[2]:
        if archive.endswith(".jpg"):
            with urllib.request.urlopen(archive, timeout=60) as photo:
                yield photo.read()
        elif archive.endswith(".tar.gz"):
            left = set(members)
            with urllib.request.urlopen(archive, timeout=60) as stream, tarfile.open(fileobj=stream, mode="r|gz") as tar:
                for member in tar:
                    if member.name in left:
                        yield tar.extractfile(member).read()
                        left.remove(member.name)
                    if not left:
                        break
        else:
            with files.open(f"datasets/{archive}", block_size=2**22) as stream:
                if archive.endswith(".zip"):
                    with zipfile.ZipFile(stream) as opened:
                        yield from (opened.read(member) for member in members)
                else:
                    table = pq.ParquetFile(stream)
                    column = "image" if "image" in table.schema_arrow.names else "images"
                    for group in members.unique():
                        for value in table.read_row_group(int(group), columns=[column])[column].to_pylist():
                            yield from (item["bytes"] for item in (value if isinstance(value, list) else [value]) if item)


def photo_table(repository: str, revision: str, per_file: int, seed: int) -> Iterator[bytes]:
    """The same random files and rows as in the study."""
    listing = HfApi(token=False).dataset_info(repository, revision=revision).siblings
    names = sorted(item.rfilename for item in listing if "train" in item.rfilename and item.rfilename.endswith(".parquet"))
    rng, files = random.Random(seed), HfFileSystem(token=False)
    for name in rng.sample(names, len(names)):
        with files.open(f"datasets/{repository}@{revision}/{name}", block_size=2**23) as stream:
            table = pq.ParquetFile(stream)
            rows = table.read_row_group(rng.randrange(table.num_row_groups), columns=["image"]).to_pylist()
        rng.shuffle(rows)
        yield from (row["image"]["bytes"] for row in rows[:per_file])


def phone_photos() -> Iterator[bytes]:
    repository, revision, name = PHONE_PHOTOS
    with HfFileSystem(token=False).open(f"datasets/{repository}@{revision}/{name}", block_size=2**23) as stream:
        with tarfile.open(fileobj=stream, mode="r|gz") as archive:
            for member in archive:
                if member.isfile() and member.name.lower().endswith((".jpg", ".jpeg")):
                    yield archive.extractfile(member).read()


def payloads(source: str, wanted: pd.DataFrame) -> Iterator[bytes]:
    if source in LISTED_PARTS:
        return listed_parts(source, wanted)
    if source == "newer_tools":
        return single_files(wanted)
    if source in ("earlier_checks", "made_by_people"):
        return files_in_archives(wanted)
    if source == "spaq":
        return phone_photos()
    return photo_table(*PHOTO_TABLES[source])


def list_project_images(data_root: Path, target: Path) -> None:
    splits = pd.read_csv(data_root / "splits.csv", usecols=["id", "label", "split"])
    training = splits[splits["split"] == "train"]
    places = pd.read_csv(data_root / "audit/active_manifest.csv", usecols=["id", "rel_path"])
    images = training.merge(places, on="id", validate="one_to_one")
    images["file"] = [str((data_root / path).resolve()) for path in images["rel_path"]]
    images["model"] = images["label"].map({0: "project photo", 1: "project SD1.5"})
    images["label"] = images["label"].map({0: "real", 1: "fake"})
    target.mkdir(parents=True, exist_ok=True)
    images[["file", "label", "model"]].to_csv(target / "index.csv", index=False)
    print(f"project: {len(images)} training images")


def main() -> None:
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    if sys.argv[1] == "--project":
        return list_project_images(Path(sys.argv[2]), Path(sys.argv[3]))
    target, chosen = Path(sys.argv[1]), sys.argv[2:]
    listed = pd.read_csv(Path(__file__).resolve().parents[1] / "training_images.csv.gz")
    listed = listed[listed["source"] != "project"]
    for source in chosen or listed["source"].unique():
        wanted = listed[listed["source"] == source]
        names = dict(zip(wanted["file"].str.split(".").str[0], wanted["file"]))
        folder = target / source
        folder.mkdir(parents=True, exist_ok=True)
        missing = {key for key, name in names.items() if not (folder / name).exists()}
        if missing:
            for payload in payloads(source, wanted[wanted["file"].str.split(".").str[0].isin(missing)]):
                key = identity(payload)
                if key in missing:
                    (folder / names[key]).write_bytes(payload)
                    missing.remove(key)
                if not missing:
                    break
        wanted[["file", "label", "model"]].to_csv(folder / "index.csv", index=False)
        print(f"{source}: {len(names) - len(missing)} of {len(names)} images", flush=True)
        if missing:
            raise SystemExit(f"{len(missing)} images were not found in {source}")


if __name__ == "__main__":
    main()
