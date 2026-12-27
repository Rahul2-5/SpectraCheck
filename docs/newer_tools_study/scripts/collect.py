"""Download the study's training images again and check every one against its recorded hash.

    python collect.py FOLDER [SOURCE...]

The sources are those in ``training_images.csv.gz``; without a SOURCE, all are downloaded, more
than 60 GB. Each source gets its own folder with an ``index.csv``, ready for ``recipe.py``. A second run
only downloads what is missing, for example after the server asked for a pause.

    python collect.py --project DATA_ROOT FOLDER

lists the project's own training images from its data folder (``splits.csv`` and
``audit/active_manifest.csv``). It never reads the rows of the other splits.
"""

from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
import hashlib
from pathlib import Path
import random
import sys
import tarfile
from tempfile import TemporaryDirectory
import urllib.request
import zipfile

from huggingface_hub import HfApi, HfFileSystem, hf_hub_download
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

PHOTO_TABLES = {  # sources without addresses: dataset, revision, rows taken per file, seed
    "openimages": ("finedet/openimages", "d492ad4d6c43af64c27bad62a1cdd6a39c6efaa7", 60, 7),
    "sun397": ("1aurent/SUN397", "07ddcfe3001fcab521ad88230f2064dc335237e7", 40, 8),
}
PHONE_PHOTOS = "chaofengc/IQA-PyTorch-Datasets@f97c4f5dbdbdea7039bc9b80db808313347b1bef/spaq.tgz"
ROWS_AT_ONCE = 25


def identity(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()[:20]


def opened(address: str):
    """A file of a public dataset ("dataset@revision/path"), or of another public address."""
    if address.startswith("https://"):
        return urllib.request.urlopen(address, timeout=60)
    return HfFileSystem(token=False).open(f"datasets/{address}", block_size=2**23)


def from_table(address: str, groups: set[int]) -> Iterator[bytes]:
    """All pictures in some row groups of a table, whatever their columns are called."""

    def holds_pictures(kind: pa.DataType) -> bool:
        if pa.types.is_list(kind) or pa.types.is_large_list(kind):
            return holds_pictures(kind.value_type)
        return pa.types.is_binary(kind) or (pa.types.is_struct(kind) and kind.get_field_index("bytes") >= 0)

    with opened(address) as stream:
        table = pq.ParquetFile(stream)
        columns = [field.name for field in table.schema_arrow if holds_pictures(field.type)]
        for rows in table.iter_batches(ROWS_AT_ONCE, row_groups=sorted(groups), columns=columns):
            for value in (value for column in rows.columns for value in column.to_pylist()):
                for picture in value if isinstance(value, list) else [value]:
                    payload = picture["bytes"] if isinstance(picture, dict) else picture
                    if payload:
                        yield payload


def from_archive(address: str, members: set[str] | None = None) -> Iterator[bytes]:
    """The named members of an archive, or all its photos in their order."""
    with opened(address) as stream:
        if address.endswith(".zip"):
            with zipfile.ZipFile(stream) as archive:
                yield from (archive.read(member) for member in sorted(members))
            return
        with tarfile.open(fileobj=stream, mode="r|gz") as archive:
            for member in archive:
                photo = member.isfile() and member.name.lower().endswith((".jpg", ".jpeg"))
                if photo if members is None else member.name in members:
                    yield archive.extractfile(member).read()
                    if members is not None:
                        members = members - {member.name}
                if members is not None and not members:
                    return


def from_repository(address: str, folder: str) -> Path:
    """A whole file of a public dataset, for the many small files."""
    dataset, _, place = address.partition("@")
    revision, _, name = place.partition("/")
    return Path(hf_hub_download(dataset, name, repo_type="dataset", revision=revision, token=False, local_dir=folder))


def from_file(address: str) -> bytes:
    if address.startswith("https://"):
        with opened(address) as stream:
            return stream.read()
    with TemporaryDirectory() as folder:
        return from_repository(address, folder).read_bytes()


def listed(wanted: pd.DataFrame) -> Iterator[bytes]:
    """The list names the place of every image: "dataset@revision/file", followed by "#" and the row
    group for tables, and by "#" and the member for archives."""
    places, single = wanted["part"].str.partition("#"), []
    for address, members in places.groupby(0)[2]:
        if address.endswith(".parquet"):
            yield from from_table(address, {int(member.split("/")[0]) for member in members})
        elif address.endswith((".tar.gz", ".tgz", ".zip")):
            yield from from_archive(address, set(members))
        else:
            single.append(address)
    with ThreadPoolExecutor(8) as pool:
        yield from pool.map(from_file, single)


def video_stills(wanted: pd.DataFrame) -> Iterator[tuple[str, bytes]]:
    """The listed stills ("dataset@revision/video#number") under their listed names.

    About half of them come from a copy of the video. The encoder never makes exactly the same copy
    again, so these stills show the same moment, but their hash is another one.
    """
    from stills import take_still  # needs PyAV, which the project does not use elsewhere

    def of_one_video(address: str, stills: pd.DataFrame) -> list[tuple[str, bytes]]:
        name = address.split("@")[0] + "/" + address.split("@")[1].partition("/")[2]
        with TemporaryDirectory() as folder:
            path = from_repository(address, folder)
            return [(key, take_still(path, name, number)[0]) for key, number in zip(stills["key"], stills["number"])]

    places = wanted["part"].str.partition("#")
    table = pd.DataFrame({"video": places[0], "number": places[2].astype(int), "key": wanted["file"].str.split(".").str[0]})
    with ThreadPoolExecutor(4) as pool:
        for taken in pool.map(of_one_video, *zip(*table.groupby("video"))):
            yield from taken


def photo_table(repository: str, revision: str, per_file: int, seed: int) -> Iterator[bytes]:
    """The same random files and rows as in the study."""
    listing = HfApi(token=False).dataset_info(repository, revision=revision).siblings
    names = sorted(item.rfilename for item in listing if "train" in item.rfilename and item.rfilename.endswith(".parquet"))
    rng = random.Random(seed)
    for name in rng.sample(names, len(names)):
        with opened(f"{repository}@{revision}/{name}") as stream:
            table = pq.ParquetFile(stream)
            rows = table.read_row_group(rng.randrange(table.num_row_groups), columns=["image"]).to_pylist()
        rng.shuffle(rows)
        yield from (row["image"]["bytes"] for row in rows[:per_file])


def payloads(source: str, wanted: pd.DataFrame) -> Iterator[tuple[str, bytes]]:
    """Images of a source and their names in the list; also some that are not in the list."""
    if source == "videos":
        return video_stills(wanted)
    if source in PHOTO_TABLES:
        images = photo_table(*PHOTO_TABLES[source])
    else:
        images = from_archive(PHONE_PHOTOS) if source == "spaq" else listed(wanted)
    return ((identity(payload), payload) for payload in images)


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
    images = pd.read_csv(Path(__file__).resolve().parents[1] / "training_images.csv.gz")
    images = images[images["source"] != "project"]
    for source in chosen or images["source"].unique():
        wanted = images[images["source"] == source]
        names = dict(zip(wanted["file"].str.split(".").str[0], wanted["file"]))
        folder = target / source
        folder.mkdir(parents=True, exist_ok=True)
        missing = {key for key, name in names.items() if not (folder / name).exists()}
        if missing:
            for key, payload in payloads(source, wanted[wanted["file"].str.split(".").str[0].isin(missing)]):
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
