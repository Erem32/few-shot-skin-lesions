"""Prepare the published HAM10000 images, corrected groups and few-shot draws."""

import hashlib
import io
import json
import shutil
import tempfile
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, __version__ as pillow_version


DATAVERSE = "https://dataverse.harvard.edu/api/access/datafile/"
AUDIT_REV = "df006b58421f9f2bb3265c2ca644d2e5d1a91b24"
AUDIT_URL = (
    "https://raw.githubusercontent.com/kakumarabhishek/Corrected-Skin-Image-Datasets/"
    f"{AUDIT_REV}/DermaMNIST/HAM10000_DuplicateConfirmation/AnalysesOutputFiles/"
    "newly_discovered_duplicates.csv"
)
SOURCES = {
    "HAM10000_metadata.csv": (DATAVERSE + "4338392?format=original", "8f85fb1aa29d80a2797247e434deb79d"),
    "HAM10000_images_part_1.zip": (DATAVERSE + "3172585", "4639bfa73ab251610530a97c898e6e46"),
    "HAM10000_images_part_2.zip": (DATAVERSE + "3172584", "da43d6cc50f6613013be07e8986b384b"),
    "duplicate_pairs.csv": (AUDIT_URL, "e1a862aead8450869fa2e1c55278ac9d"),
}
LABELS = ("akiec", "bcc", "bkl", "df", "mel", "nv", "vasc")


def digest(path, algorithm="sha256"):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, algorithm).hexdigest()


def _sources(raw):
    raw.mkdir(parents=True, exist_ok=True)
    for name, (url, expected) in SOURCES.items():
        path = raw / name
        if path.is_file() and digest(path, "md5") == expected:
            continue
        request = urllib.request.Request(url, headers={"User-Agent": "HAM10000-Research-App/1.0"})
        with tempfile.TemporaryDirectory(dir=raw) as tmp:
            staged = Path(tmp) / name
            with urllib.request.urlopen(request, timeout=120) as source, staged.open("wb") as target:
                shutil.copyfileobj(source, target, 1024 * 1024)
            if digest(staged, "md5") != expected:
                raise ValueError(f"Checksum mismatch for {name}")
            staged.replace(path)


def _make_manifest(metadata, pairs):
    image_lesions = metadata.set_index("image_id")["lesion_id"]
    if not image_lesions.index.is_unique:
        raise ValueError("Duplicate image identifier in metadata")
    parents = {lesion: lesion for lesion in image_lesions.unique()}

    def representative(lesion):
        while lesion != parents[lesion]:
            lesion = parents[lesion]
        return lesion

    for a, b in pairs[["from_img", "to_img"]].itertuples(index=False, name=None):
        left, right = (representative(image_lesions[Path(img).stem]) for img in (a, b))
        parents[max(left, right)] = min(left, right)

    columns = ["image_id", "lesion_id", "dx", "age", "sex", "localization"]
    frame = metadata[columns].copy()
    frame["lesion_id"] = frame["lesion_id"].map(representative)
    if frame.groupby("lesion_id").dx.nunique().ne(1).any():
        raise ValueError("A corrected lesion group contains conflicting diagnoses")
    frame = frame.sort_values("image_id").drop_duplicates("lesion_id").reset_index(drop=True)
    frame["split"] = "pool"
    frame["image_path"] = "images/" + frame.image_id + ".jpg"
    split_rng = np.random.default_rng(2026)
    draw_rngs = [np.random.default_rng(seed) for seed in range(5)]
    for seed in range(5):
        frame[f"rank_{seed}"] = pd.Series(pd.NA, index=frame.index, dtype="Int64")
    for _, group in frame.groupby("dx", sort=True):
        shuffled = split_rng.permutation(group.index)
        val_size, test_size = len(group) // 10, len(group) // 5
        frame.loc[shuffled[:val_size], "split"] = "val"
        frame.loc[shuffled[val_size : val_size + test_size], "split"] = "test"
        pool = shuffled[val_size + test_size :]
        for seed, rng in enumerate(draw_rngs):
            frame.loc[rng.permutation(pool), f"rank_{seed}"] = np.arange(1, len(pool) + 1)
    return frame


def _validate(frame):
    if not frame.lesion_id.is_unique or not frame.image_id.is_unique:
        raise ValueError("Repeated lesion or image in the manifest")
    splits = frame.split.value_counts().to_dict()
    if splits != {"pool": 5223, "val": 742, "test": 1487}:
        raise ValueError(f"Unexpected split sizes: {splits}")
    if tuple(sorted(frame.dx.unique())) != LABELS or pd.crosstab(frame.dx, frame.split).eq(0).any().any():
        raise ValueError("A class is missing from a partition")
    pool = frame.split.eq("pool")
    for seed in range(5):
        ranks = frame[f"rank_{seed}"]
        if not ranks.notna().equals(pool):
            raise ValueError(f"Repeat {seed} ranks disagree with the partition")
        for _, cls in frame[pool].groupby("dx"):
            values = np.sort(ranks.loc[cls.index].to_numpy(dtype=int))
            if len(values) < 50 or not np.array_equal(values, np.arange(1, len(values) + 1)):
                raise ValueError(f"Invalid few-shot ranks in repeat {seed}")


def _images(root, frame, metadata, destination):
    image_dir = root / "images"
    image_dir.mkdir(exist_ok=True)
    row_for_id = dict(zip(frame.image_id, range(len(frame))))
    seen = set()
    cache = np.empty((len(frame), 82, 82, 3), dtype=np.uint8)
    for archive_name in ("HAM10000_images_part_1.zip", "HAM10000_images_part_2.zip"):
        with zipfile.ZipFile(root / "raw" / archive_name) as archive:
            for entry in archive.infolist():
                filename = Path(entry.filename)
                if filename.suffix.lower() != ".jpg" or not filename.stem.startswith("ISIC_"):
                    continue
                image_id = filename.stem
                if image_id in seen:
                    raise ValueError(f"Duplicate image in archives: {image_id}")
                seen.add(image_id)
                if image_id in row_for_id:
                    content = archive.read(entry)
                    with Image.open(io.BytesIO(content)) as image:
                        cache[row_for_id[image_id]] = image.convert("RGB").resize((82, 82), Image.Resampling.BILINEAR)
                    (image_dir / f"{image_id}.jpg").write_bytes(content)
    if seen != set(metadata.image_id):
        raise ValueError("Image archive IDs do not match HAM10000 metadata")
    np.save(destination, cache)


def prepare(root: Path = Path("data")) -> pd.DataFrame:
    """Verify source files, freeze all splits and prepare an aligned RGB image cache."""
    root = Path(root)
    raw = root / "raw"
    _sources(raw)
    metadata = pd.read_csv(raw / "HAM10000_metadata.csv")
    pairs = pd.read_csv(raw / "duplicate_pairs.csv")
    if (len(metadata), metadata.lesion_id.nunique(), len(pairs)) != (10015, 7470, 18):
        raise ValueError("Unexpected HAM10000 v4 or duplicate-audit inventory")
    frame = _make_manifest(metadata, pairs)
    _validate(frame)
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        temp = Path(tmp)
        manifest = temp / "manifest.csv"
        frame.to_csv(manifest, index=False, lineterminator="\n", float_format="%g")
        manifest_hash = digest(manifest)
        provenance = root / "provenance.json"
        previous = json.loads(provenance.read_text(encoding="utf-8")) if provenance.exists() else {}
        cache = root / "images82.npy"
        if (previous.get("manifest_sha256") == manifest_hash
                and previous.get("pillow") == pillow_version and cache.is_file()
                and previous.get("images82_sha256") == digest(cache)
                and all((root / p).is_file() for p in frame.image_path)):
            image_hash = previous["images82_sha256"]
        else:
            _images(root, frame, metadata, temp / cache.name)
            image_hash = digest(temp / cache.name)
            (temp / cache.name).replace(cache)
        manifest.replace(root / manifest.name)
        record = {"dataset": "doi:10.7910/DVN/DBW86T", "version": "4.0", "duplicate_revision": AUDIT_REV,
                  "source_md5": {n: v[1] for n, v in SOURCES.items()}, "pillow": pillow_version,
                  "manifest_sha256": manifest_hash, "images82_sha256": image_hash}
        (temp / provenance.name).write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
        (temp / provenance.name).replace(provenance)
    return frame


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("data"))
    args = parser.parse_args()
    manifest = prepare(args.root)
    print(pd.crosstab(manifest.dx, manifest.split, margins=True))
    print("Manifest SHA-256:", digest(args.root / "manifest.csv"))
