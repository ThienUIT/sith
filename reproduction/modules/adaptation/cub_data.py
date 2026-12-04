"""CUB-200-2011 asset checks and validation split shared by Colab and local."""

import hashlib
import json
import tarfile
from pathlib import PurePosixPath


CUB_DATASET = "CUB_200_2011"
CUB_URL = "https://data.caltech.edu/records/65de6-vp158/files/CUB_200_2011.tgz?download=1"
CUB_MD5 = "97eceeb196236b17998738112f37df78"
CUB_SIZES = (4794, 1200, 5794, 200)
CUB_METADATA = ("classes.txt", "images.txt", "image_class_labels.txt", "train_test_split.txt")


def cub_file_hash(path, algorithm="sha256"):
    with path.open("rb") as file:
        return hashlib.file_digest(file, algorithm).hexdigest()


def cub_ready(root):
    dataset = root / CUB_DATASET
    if not all((dataset / name).is_file() for name in CUB_METADATA):
        return False
    paths = [(dataset / "images" / line.split(maxsplit=1)[1])
             for line in (dataset / "images.txt").read_text(encoding="utf-8").splitlines()]
    return len(paths) == len(set(paths)) == sum(CUB_SIZES[:3]) and all(p.is_file() for p in paths)


def extract_cub(archive_path, root):
    if cub_file_hash(archive_path, "md5") != CUB_MD5:
        raise ValueError("CUB-200-2011 archive MD5 does not match Caltech's record.")
    with tarfile.open(archive_path, "r|gz") as archive:
        for member in archive:
            path = PurePosixPath(member.name)
            if not member.isfile() or not path.parts or path.parts[0] != CUB_DATASET:
                continue
            metadata = len(path.parts) == 2 and path.name in CUB_METADATA
            image = len(path.parts) == 4 and path.parts[1] == "images" and path.suffix.lower() == ".jpg"
            if metadata or image:
                archive.extract(member, root, filter="data")
    if not cub_ready(root):
        raise ValueError("The extracted CUB dataset is missing official metadata or images.")


def cub_train_val_split(labels, seed):
    groups = {}
    for index, label in enumerate(labels):
        groups.setdefault(label, []).append(index)
    if len(groups) != CUB_SIZES[3] or any(len(group) <= 6 for group in groups.values()):
        raise ValueError("Unexpected class counts in the official CUB training split.")

    # Index ordering follows the repository's CUB200Dataset loader.
    validation = set()
    for label, group in groups.items():
        ordered = sorted(group, key=lambda i: hashlib.sha256(f"{seed}:{label}:{i}".encode()).digest())
        validation.update(ordered[:6])
    train = [index for index in range(len(labels)) if index not in validation]
    if (len(train), len(validation)) != CUB_SIZES[:2]:
        raise ValueError("Unexpected CUB training or validation split length.")
    return train, sorted(validation)


def cub_input_hashes(root, train_indices, validation_indices):
    files = {name: cub_file_hash(root / CUB_DATASET / name) for name in CUB_METADATA}
    split = {"official": files["train_test_split.txt"], "train": train_indices, "val": validation_indices}
    split_sha256 = hashlib.sha256(json.dumps(split, sort_keys=True).encode()).hexdigest()
    metadata_sha256 = hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()
    return split_sha256, metadata_sha256
