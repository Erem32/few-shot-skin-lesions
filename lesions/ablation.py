"""Reproduce the training-settings follow-up with matched training runs."""

import argparse
import json
from itertools import product

import pandas as pd
from filelock import FileLock
from sklearn.metrics import balanced_accuracy_score, f1_score

from .models import ABLATION_AUGMENTATION, CLASSES
from .study import ROOT, Candidate, Dataset, evaluate, read_json, run_one, save_csv, save_json


RATES = (0.0001, 0.001, 0.01)
DEFAULT_RATE = 0.001
RUNS = ROOT / "runs" / "ablation"
RESULTS = ROOT / "results" / "ablation"
PLAIN = ("scratch", "none", False)


def group(recipe, rate, shots=5):
    model, augmentation, decay = recipe
    condition = f"ablation-{augmentation}-{'decay' if decay else 'no_decay'}"
    return [Candidate(model, shots, seed, rate, condition) for seed in range(5)]


def train(dataset, shots, runs, results):
    records = {}

    def mean_validation(recipe, rate):
        scores = []
        for candidate in group(recipe, rate, shots):
            record, fitted = run_one(dataset, candidate, runs)
            records[candidate.key] = record
            scores.append(record["val_balanced_accuracy"])
            if fitted:
                print(candidate.key, f"validation {scores[-1]:.3f}", flush=True)
        return sum(scores) / len(scores)

    # Evaluate this fixed rate grid on the plain setup, using validation only.
    common_rate = max(RATES, key=lambda rate: mean_validation(PLAIN, rate))
    # Cross the other settings at one common rate to expose interactions.
    recipes = product(("scratch", "pretrained"), ABLATION_AUGMENTATION, (False, True))
    recipe = max(recipes, key=lambda setting: mean_validation(setting, common_rate))
    # Retune the learning rate for the chosen combination on validation only.
    final_rate = max(RATES, key=lambda rate: mean_validation(recipe, rate))
    frozen = dict(manifest_sha256=dataset.manifest_hash, images_sha256=dataset.images_hash,
                  trainer_sha256=dataset.trainer_hash, classes=list(CLASSES),
                  common_rate=common_rate, final_rate=final_rate, recipe=list(recipe),
                  checkpoints={key: row["checkpoint_sha256"] for key, row in records.items()})
    for path in (results / "selection.json", runs / "test" / "selection.json"):
        if path.exists() and json.loads(read_json(path)) != frozen:
            raise ValueError(f"Different selection already saved at {path}")
        save_json(path, frozen)
    return records, frozen


def report(records, frozen, shots, runs, results):
    rate = frozen["common_rate"]
    recipe = tuple(frozen["recipe"])
    final_rate = frozen["final_rate"]
    base = (PLAIN, rate)
    flips = (("scratch", "flips", False), rate)
    rotation = (("scratch", "rotation", False), rate)
    both = (("scratch", "flips_rotation", False), rate)
    lighting = (("scratch", "extended", False), rate)
    decay = (("scratch", "none", True), rate)
    pretrained = (("pretrained", "none", False), rate)
    stages = [
        ("Plain baseline", (PLAIN, DEFAULT_RATE), None),
        ("Change only learning rate", base, (PLAIN, DEFAULT_RATE)),
        ("Add flips only", flips, base),
        ("Add quarter-turns only", rotation, base),
        ("Add quarter-turns to flips", both, flips),
        ("Add lighting changes", lighting, both),
        ("Add weight decay only", decay, base),
        ("Change only starting weights to ImageNet", pretrained, base),
        ("Turn on every change at the common rate", (("pretrained", "extended", True), rate), base),
        ("Add decay to pretrained with extended augmentation",
         (("pretrained", "extended", True), rate), (("pretrained", "extended", False), rate)),
        ("Selected combination at common rate", (recipe, rate), base),
        ("Selected combination after rate sweep", (recipe, final_rate), (PLAIN, DEFAULT_RATE)),
    ]
    rows = []
    for key, record in records.items():
        predictions = pd.read_csv(runs / "test" / "predictions" / f"{key}.csv")
        rows.append(dict(**record["config"], key=key, best_epoch=record["best_epoch"],
                         validation=record["val_balanced_accuracy"],
                         test=balanced_accuracy_score(predictions.dx, predictions.predicted),
                         macro_f1=f1_score(predictions.dx, predictions.predicted, average="macro"),
                         seconds=record["seconds"]))
    frame = pd.DataFrame(rows).set_index("key")

    def scores(configuration):
        keys = [candidate.key for candidate in group(*configuration, shots)]
        return frame.loc[keys].reset_index()

    def percentage(scores, digits=1):
        return f"{100 * scores.mean():.{digits}f}% ± {100 * scores.std():.{digits}f}"

    table = []
    for name, configuration, reference in stages:
        values = scores(configuration)
        delta = "—"
        if reference:
            paired = values.test - scores(reference).test
            delta = f"{100 * paired.mean():+.1f} ± {100 * paired.std():.1f}"
        table.append(f"| {name} | {percentage(values.validation)} | {percentage(values.test)} | {delta} |")
    sweep = []
    for label, setting in (("Plain setup", PLAIN), ("Selected combination", recipe)):
        for step in RATES:
            values = scores((setting, step))
            sweep.append(f"| {label} | {step:g} | {percentage(values.validation, 2)} | {percentage(values.test)} |")
    full_grid = (frame.reset_index().groupby(["model", "condition", "setting"])
                 .agg(validation_mean=("validation", "mean"), validation_sd=("validation", "std"),
                      test_mean=("test", "mean"), test_sd=("test", "std"), repeats=("key", "size"))
                 .reset_index())
    save_csv(frame.reset_index(), results / "runs.csv")
    save_csv(full_grid, results / "grid.csv")
    model, augmentation, decay_on = recipe
    title = "Five-shot" if shots == 5 else f"{shots}-shot"
    text = f"""# {title} training settings

Every model used the same {shots} labelled lesions per diagnosis within each of five repeats.
The plain model starts from random weights and uses no augmentation or weight decay.
All runs used ResNet-18, the original training and evaluation splits, and a 50-epoch budget.
Each checkpoint was chosen on validation. The plain rate sweep chose the common rate
of **{rate:g}** by mean validation balanced accuracy. At that rate we crossed both
starting points, both weight-decay settings, and five augmentation recipes. We then
retuned the validation-winning recipe across the same three learning rates.

The selected recipe was **{model}**, augmentation **{augmentation}**, weight decay
**{'0.0001' if decay_on else 'off'}**, and learning rate **{final_rate:g}**.
This is the best configuration selected by this validation procedure among the
recipes and rates it compared. The original test split had already been used for
the main study, so these test results are exploratory.

## What changed at each step

Scores show mean ± sample standard deviation over five repeats. Test differences
are in percentage points, paired by repeat. Augmentation, decay, and ImageNet
rows each use the plain setup at the common rate as their reference unless the
row adds a setting to another recipe, in which case that recipe without the
addition is the reference. The last row compares the final recipe
with the original plain baseline. The penultimate row compares with the plain
setup at the common rate.

| Change | Validation balanced accuracy | Test balanced accuracy | Test difference |
|---|---:|---:|---:|
{chr(10).join(table)}

## Learning-rate sweep

The final rate is selected using the validation column. Test scores are shown
to assess that choice. A higher test score for a different rate does not change
the selection.

| Recipe | Learning rate | Validation balanced accuracy | Test balanced accuracy |
|---|---:|---:|---:|
{chr(10).join(sweep)}

The [full grid](grid.csv) includes comparisons such as decay on versus off at
every augmentation setting and both starting points at the common rate.
The [per-run records](runs.csv) include the validation-selected epoch,
balanced accuracy, macro F1 and timing. [Selection](selection.json)
records which checkpoints were frozen before scoring.
"""
    (results / "README.md").write_text(text, encoding="utf-8", newline="\n")
    print(results / "README.md")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shots", type=int, choices=(5, 10, 50), default=5)
    shots = parser.parse_args().shots
    runs = RUNS if shots == 5 else RUNS / f"{shots}-shot"
    results = RESULTS if shots == 5 else RESULTS / f"{shots}-shot"
    dataset = Dataset()
    runs.mkdir(parents=True, exist_ok=True)
    results.mkdir(parents=True, exist_ok=True)
    (runs / "test").mkdir(exist_ok=True)
    with FileLock(str(runs / ".follow-up.lock")):
        records, frozen = train(dataset, shots, runs, results)
        print(f"Froze {len(records)} runs before test scoring.", flush=True)
        print(f"Scored {evaluate(dataset, runs, runs / 'test')} new checkpoints.", flush=True)
        report(records, frozen, shots, runs, results)


if __name__ == "__main__":
    main()
