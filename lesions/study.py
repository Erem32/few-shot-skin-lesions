"""Candidate-level restart, validation selection and sealed test evaluation."""

import hashlib
import json
import shutil
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from filelock import FileLock
from PIL import Image

from . import models


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RUNS = ROOT / "runs" / "study"
RESULTS = ROOT / "results"
# The follow-up adds conditions. Existing conditions retain their training behavior.
ORIGINAL_TRAINER = "397881976b5d71c333e5f365e0ee67c54d05380db1bb99a5424e1615ccf06443"
ORIGINAL_CONDITIONS = ("base", "no_decay", "no_flips", "extended")


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def save_json(path, value):
    temp = path.with_suffix(".json.part")
    temp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(path)


def read_json(path):
    return path.read_text(encoding="utf-8")


def save_csv(frame, path):
    temp = path.with_suffix(".csv.part")
    frame.to_csv(temp, index=False, lineterminator="\n")
    temp.replace(path)


def rgb_image(source):
    with Image.open(source) as image:
        return np.asarray(image.convert("RGB").resize((82, 82), Image.Resampling.BILINEAR))


@dataclass(frozen=True)
class Candidate:
    model: str
    shots: int
    repeat: int
    setting: float
    condition: str = "base"
    epochs: int = 50

    @property
    def key(self):
        return f"{self.model}-{self.shots:02d}-r{self.repeat}-{self.setting:g}-{self.condition}-e{self.epochs}"


def candidates(phase="all"):
    for repeat in range(5):
        if phase in ("all", "core"):
            for shots in (5, 10, 50):
                for model in ("metadata", "pretrained", "scratch"):
                    settings = (0.01, 0.1, 1.0) if model == "metadata" else (0.0001, 0.001, 0.01)
                    for setting in settings:
                        yield Candidate(model, shots, repeat, setting)
        if phase in ("all", "focused"):
            for shots in (5, 50):
                for condition in ("no_flips", "extended", "no_decay"):
                    yield Candidate("pretrained", shots, repeat, 0.001, condition)


class Dataset:
    def __init__(self, path=DATA):
        self.path = Path(path)
        manifest = self.path / "manifest.csv"
        if not manifest.exists():
            raise FileNotFoundError("Prepare HAM10000 first with python -m lesions prepare")
        self.manifest_hash = digest(manifest)
        provenance = json.loads(read_json(self.path / "provenance.json"))
        cache = self.path / "images82.npy"
        self.images_hash = digest(cache)
        if (self.manifest_hash, self.images_hash) != (provenance["manifest_sha256"], provenance["images82_sha256"]):
            raise ValueError("Prepared data failed the provenance check. Run prepare again.")
        self.data = pd.read_csv(manifest)
        self.images = np.load(cache, mmap_mode="r")
        if self.images.shape != (len(self.data), 82, 82, 3) or self.images.dtype != np.uint8:
            raise ValueError("The resized image cache does not match the manifest.")
        self.trainer_hash = digest(Path(models.__file__))


def record_for(dataset, candidate, directory):
    folder = directory / candidate.key
    info_path = folder / "fit.json"
    if not info_path.exists():
        return None
    record = json.loads(read_json(info_path))
    allowed_trainers = {dataset.trainer_hash}
    if candidate.condition in ORIGINAL_CONDITIONS:
        allowed_trainers.add(ORIGINAL_TRAINER)
    expected = (dataset.manifest_hash, dataset.images_hash, asdict(candidate))
    if ((record["manifest_sha256"], record["images_sha256"], record["config"]) != expected
            or record["trainer_sha256"] not in allowed_trainers):
        raise ValueError(f"{candidate.key}: different data or trainer. Use a separate run directory.")
    checkpoint = folder / "model.pt"
    if not checkpoint.is_file() or checkpoint.stat().st_size != record["bytes"]:
        raise ValueError(f"Incomplete or damaged checkpoint in {folder}")
    return record


def run_one(dataset, candidate, directory=RUNS):
    """Commit a complete candidate. Interrupted fits have no completion record."""
    directory = Path(directory)
    folder = directory / candidate.key
    folder.mkdir(parents=True, exist_ok=True)
    with FileLock(str(folder / ".lock")):
        record = record_for(dataset, candidate, directory)
        if record:
            return record, False
        checkpoint = folder / "model.pt"
        partial = folder / "model.part.pt"
        started = time.perf_counter()
        info = models.fit(**asdict(candidate), data=dataset.data, images=dataset.images, output=partial)
        partial.replace(checkpoint)
        record = dict(info, key=candidate.key, config=asdict(candidate),
                      seconds=time.perf_counter() - started, manifest_sha256=dataset.manifest_hash,
                      images_sha256=dataset.images_hash, trainer_sha256=dataset.trainer_hash, bytes=checkpoint.stat().st_size,
                      checkpoint_sha256=digest(checkpoint))
        save_json(folder / "fit.json", record)
        return record, True


def freeze(dataset, directory=RUNS, results=RESULTS):
    """Freeze test roles from validation records only."""
    results.mkdir(parents=True, exist_ok=True)
    with FileLock(str(directory / ".freeze.lock")):
        records = []
        histories = []
        trainers = set()
        for candidate in candidates():
            fit = record_for(dataset, candidate, directory)
            if fit is None:
                raise ValueError(f"Unfinished candidate: {candidate.key}")
            row = {**asdict(candidate), **{k: fit[k] for k in (
                "key", "best_epoch", "val_balanced_accuracy", "seconds", "checkpoint_sha256")}}
            records.append(row)
            trainers.add(fit["trainer_sha256"])
            histories.extend(dict(point, key=candidate.key) for point in fit["history"])
        frame = pd.DataFrame(records)
        core = frame[frame.condition == "base"]
        ordered = core.sort_values(["val_balanced_accuracy", "best_epoch", "setting"],
                                   ascending=[False, True, True])
        winners = ordered.drop_duplicates(["model", "shots", "repeat"])
        controls = core[(core.model == "pretrained") & core.shots.isin([5, 50]) & (core.setting == 0.001)]
        focused = frame[frame.condition != "base"]
        if (len(winners), len(controls), len(focused)) != (45, 10, 30):
            raise ValueError("Unexpected study inventory.")
        demo = winners[(winners.model == "pretrained") & (winners.shots == 50) & (winners.repeat == 0)]
        roles = {"core": sorted(winners.key), "controls": sorted(controls.key), "focused": sorted(focused.key)}
        selected = set().union(*roles.values())
        trainer = ORIGINAL_TRAINER if trainers == {ORIGINAL_TRAINER} else dataset.trainer_hash
        frozen = dict(manifest_sha256=dataset.manifest_hash, images_sha256=dataset.images_hash, trainer_sha256=trainer,
                      classes=list(models.CLASSES), demo=demo.iloc[0].key, roles=roles,
                      checkpoints={r["key"]: r["checkpoint_sha256"] for r in records if r["key"] in selected})
        path = results / "selection.json"
        if path.exists() and json.loads(read_json(path)) != frozen:
            raise ValueError("A different evaluation is already frozen in this results directory.")
        save_csv(frame, results / "candidates.csv")
        save_csv(pd.DataFrame(histories), results / "validation.csv")
        shutil.copyfile(dataset.path / "manifest.csv", results / "manifest.csv")
        shutil.copyfile(dataset.path / "provenance.json", results / "provenance.json")
        save_json(path, frozen)
        return frozen


def evaluate(dataset, directory=RUNS, results=RESULTS):
    path = results / "selection.json"
    selection = json.loads(read_json(path))
    if ((selection["manifest_sha256"], selection["images_sha256"], selection["classes"])
            != (dataset.manifest_hash, dataset.images_hash, list(models.CLASSES))
            or selection["trainer_sha256"] not in {dataset.trainer_hash, ORIGINAL_TRAINER}):
        raise ValueError("The data, trainer or class order differs from the frozen selection.")
    test = dataset.data[dataset.data.split == "test"]
    if len(test) != 1487 or not test.lesion_id.is_unique:
        raise ValueError("The fixed evaluation set failed its size or uniqueness check.")
    images = dataset.images[test.index]
    target = results / "predictions"
    target.mkdir(exist_ok=True)
    evaluated = 0
    with FileLock(str(directory / ".evaluate.lock")):
        for key, sha in selection["checkpoints"].items():
            output = target / f"{key}.csv"
            if output.exists():
                existing = pd.read_csv(output)
                if list(existing.lesion_id) != list(test.lesion_id) or not (existing.dx.to_numpy() == test.dx.to_numpy()).all():
                    raise ValueError(f"Prediction record failed validation: {key}")
                continue
            checkpoint = directory / key / "model.pt"
            if digest(checkpoint) != sha:
                raise ValueError(f"Checkpoint changed: {key}")
            scores = models.predict_batch(checkpoint, images, test)
            if scores.shape != (len(test), 7) or not np.isfinite(scores).all():
                raise ValueError(f"Invalid scores: {key}")
            rows = test[["lesion_id", "dx"]].reset_index(drop=True)
            rows["predicted"] = np.asarray(models.CLASSES)[scores.argmax(1)]
            for i, label in enumerate(models.CLASSES):
                rows[label] = scores[:, i].round(7)
            save_csv(rows, output)
            evaluated += 1
    return evaluated
