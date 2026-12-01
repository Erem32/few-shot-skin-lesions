"""Reproduce the study's tables and figures from frozen prediction records."""

import hashlib
import json
from itertools import product
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter


MODELS = {"metadata": "Metadata", "scratch": "Scratch", "pretrained": "Pretrained"}
BUDGETS = (5, 10, 50)
REPEATS = range(5)
CONTRASTS = {
    "pretraining": "Pretrained minus scratch",
    "flips": "Flip gain",
    "extended": "Extended augmentation gain",
    "weight_decay": "Weight decay gain",
    "flips_5_minus_50": "Flip gain, 5 minus 50",
    "weight_decay_5_minus_50": "Decay gain, 5 minus 50",
}


def _read_study(results):
    frozen = json.loads((results / "selection.json").read_text(encoding="utf-8"))
    manifest_path = results / "manifest.csv"
    if hashlib.sha256(manifest_path.read_bytes()).hexdigest() != frozen["manifest_sha256"]:
        raise ValueError("Frozen manifest checksum mismatch")
    manifest = pd.read_csv(manifest_path)
    test = manifest.loc[manifest.split == "test", ["lesion_id", "dx"]].reset_index(drop=True)
    classes = frozen["classes"]
    if len(test) != 1487 or not test.lesion_id.is_unique or len(classes) != 7 or set(classes) != set(test.dx):
        raise ValueError("Unexpected frozen test population or class order")

    fits = pd.read_csv(results / "candidates.csv").set_index("key")
    expected = {(m, k, r, s, "base") for m, k, r in product(MODELS, BUDGETS, REPEATS)
                for s in ((0.01, 0.1, 1) if m == "metadata" else (0.0001, 0.001, 0.01))}
    expected |= {("pretrained", k, r, 0.001, c) for k, r, c in
                 product((5, 50), REPEATS, ("no_flips", "extended", "no_decay"))}
    actual = fits[["model", "shots", "repeat", "setting", "condition"]].itertuples(index=False, name=None)
    if len(fits) != len(expected) or not fits.index.is_unique or set(actual) != expected:
        raise ValueError("Candidate inventory differs from the registered 165 fits")
    if not fits.val_balanced_accuracy.between(0, 1).all() or not (fits.seconds >= 0).all():
        raise ValueError("Invalid validation score or duration")
    core = fits[fits.condition == "base"]
    winners = core.sort_values(["val_balanced_accuracy", "best_epoch", "setting"],
                               ascending=[False, True, True]).drop_duplicates(["model", "shots", "repeat"])
    controls = core[(core.model == "pretrained") & core.shots.isin([5, 50]) & core.setting.eq(0.001)]
    roles = {"core": winners.index, "controls": controls.index, "focused": fits.index[fits.condition != "base"]}
    selected = set(frozen["checkpoints"])
    if selected != set().union(*roles.values()):
        raise ValueError("Frozen checkpoints differ from the expected evaluation set")
    for role, keys in roles.items():
        if sorted(keys) != sorted(frozen["roles"][role]):
            raise ValueError(f"Incorrect frozen {role} selection")
        fits[role] = fits.index.isin(keys)
    for key in selected:
        if fits.at[key, "checkpoint_sha256"] != frozen["checkpoints"][key]:
            raise ValueError(f"Frozen checkpoint fingerprint differs from fit inventory: {key}")
    return test, classes, fits, sorted(selected)


def _confusion(path, test, classes):
    records = pd.read_csv(path)
    if not records[["lesion_id", "dx"]].equals(test):
        raise ValueError(f"Unmatched test lesions or row order: {path.name}")
    probabilities = records[classes].to_numpy(dtype=float)
    predicted = pd.Categorical(records.predicted, categories=classes).codes.astype(int)
    actual = pd.Categorical(records.dx, categories=classes).codes.astype(int)
    if (predicted < 0).any() or not np.isfinite(probabilities).all() or (probabilities < 0).any():
        raise ValueError(f"Invalid prediction or class scores: {path.name}")
    # Stored probabilities are rounded to seven decimals. Tied rounded maxima are valid.
    chosen = probabilities[np.arange(len(test)), predicted]
    if (not np.allclose(probabilities.sum(1), 1, atol=1e-6, rtol=0)
            or np.any(probabilities.max(1) - chosen > 1e-7)):
        raise ValueError(f"Class scores do not support the recorded predictions: {path.name}")
    n = len(classes)
    return np.bincount(n * actual + predicted, minlength=n * n).reshape(n, n)


def _paired(scores):
    core = scores[scores.core].pivot(index=["shots", "repeat"], columns="model", values="balanced_accuracy")
    focus = scores[scores.controls | scores.focused].pivot(
        index=["shots", "repeat"], columns="condition", values="balanced_accuracy")
    contrasts = {"pretraining": core.pretrained - core.scratch,
                 "flips": focus.base - focus.no_flips, "extended": focus.extended - focus.base,
                 "weight_decay": focus.base - focus.no_decay}
    for contrast in ("flips", "weight_decay"):
        wide = contrasts[contrast].unstack("shots")
        diff = (wide[5] - wide[50]).to_frame("delta").assign(shots=5).set_index("shots", append=True)
        contrasts[f"{contrast}_5_minus_50"] = diff.delta.reorder_levels(["shots", "repeat"])
    pairs = pd.concat(contrasts, names=["contrast"]).rename("delta").reset_index()
    summary = pairs.groupby(["contrast", "shots"], sort=False).delta.agg(["mean", "std", "count"])
    if not summary["count"].eq(5).all():
        raise ValueError("Unmatched repeats in paired comparisons")
    return pairs, summary.rename(columns={"std": "sd"}).reset_index()


def _tabular(path, headings, rows):
    with path.open("w", encoding="utf-8", newline="\n") as out:
        print(r"\begin{tabular}{l" + "r" * (len(headings) - 1) + r"}\toprule", file=out)
        print(" & ".join(headings) + r" \\\midrule", file=out)
        for row in rows:
            print(" & ".join(map(str, row)) + r" \\", file=out)
        print(r"\bottomrule\end{tabular}", file=out)


def _pm(mean, sd):
    return rf"{100 * mean:.1f} $\pm$ {100 * sd:.1f}"


def _tables(out, summary, paired, recalls, classes):
    rows = [(MODELS[r.model], r.shots, _pm(r.balanced_accuracy_mean, r.balanced_accuracy_sd),
             _pm(r.macro_f1_mean, r.macro_f1_sd)) for r in summary.itertuples()]
    _tabular(out / "core.tex", ["Model", "Shots", r"Balanced accuracy (\%)", r"Macro F1 (\%)"], rows)
    rows = []
    for name in CONTRASTS:
        subset = paired[paired.contrast == name].set_index("shots")
        if name.endswith("_5_minus_50"):
            continue
        rows.append([CONTRASTS[name]] + [_pm(subset.loc[k, "mean"], subset.loc[k, "sd"]) if k in subset.index
                                         else r"\textemdash" for k in BUDGETS])
    _tabular(out / "paired.tex", ["Contrast (points)", "5 shots", "10 shots", "50 shots"], rows)
    recall50 = recalls[recalls.shots == 50].pivot(index="dx", columns="model", values="recall_mean")
    counts = recalls.groupby("dx").support.first()
    rows = [(label, counts[label], *(f"{100 * recall50.at[label, m]:.1f}" for m in MODELS)) for label in classes]
    _tabular(out / "recall.tex", ["Class", "Lesions", *MODELS.values()], rows)


def _figures(out, summary, counts, classes):
    colors = {"metadata": "#626c76", "scratch": "#bf601f", "pretrained": "#24698a"}
    fig, axis = plt.subplots(figsize=(6.1, 2.85), layout="constrained")
    for i, (model, label) in enumerate(MODELS.items()):
        group = summary[summary.model == model].set_index("shots").loc[list(BUDGETS)]
        axis.errorbar(np.arange(3) + 0.035 * (i - 1), group.balanced_accuracy_mean,
                      yerr=group.balanced_accuracy_sd, label=label, color=colors[model],
                      marker=["s", "^", "o"][i], capsize=3)
    axis.set_xticks(range(3), labels=BUDGETS)
    axis.set(xlabel="Labelled training lesions per class", ylabel="Balanced accuracy", ylim=(0, 1))
    axis.yaxis.set_major_formatter(PercentFormatter(xmax=1))
    axis.grid(axis="y", alpha=0.2)
    axis.legend(frameon=False, loc="upper left", ncols=3, fontsize=8)
    fig.savefig(out / "curve.pdf", metadata={"CreationDate": None})
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(7.1, 2.55), layout="constrained", sharey=True)
    for axis, (model, label) in zip(axes, MODELS.items()):
        group = counts[(counts.model == model) & counts.core & (counts.shots == 50)]
        matrix = group.groupby(["dx", "predicted"]).n.sum().unstack().loc[classes, classes].to_numpy()
        matrix = 100 * matrix / matrix.sum(1, keepdims=True)
        axis.imshow(matrix, vmin=0, vmax=100, cmap="Blues")
        for i, j in np.ndindex(matrix.shape):
            axis.text(j, i, f"{matrix[i, j]:.0f}", ha="center", va="center", fontsize=6,
                      color="white" if matrix[i, j] >= 55 else "#14354f")
        axis.set_xticks(range(7), labels=classes, rotation=45, ha="right", fontsize=7)
        axis.set_yticks(range(7), labels=classes, fontsize=7)
        axis.set_title(label, fontsize=10)
        axis.set_xlabel("Predicted class", fontsize=8)
    axes[0].set_ylabel("True class", fontsize=8)
    fig.savefig(out / "confusion.pdf", metadata={"CreationDate": None})
    plt.close(fig)


def generate(results=Path("results"), generated=Path("results/figures")):
    """Audit the evaluation records and regenerate all summaries without fitting or scoring models."""
    results, generated = Path(results), Path(generated)
    test, classes, fits, selected = _read_study(results)
    records, cells = [], []
    for key in selected:
        matrix = _confusion(results / "predictions" / f"{key}.csv", test, classes)
        hits = matrix.diagonal()
        recall = hits / matrix.sum(1)
        macro_f1 = (2 * hits / (matrix.sum(1) + matrix.sum(0))).mean()
        records.append(dict(key=key, balanced_accuracy=recall.mean(), macro_f1=macro_f1))
        cells.extend((key, dx, predicted, matrix[i, j]) for i, dx in enumerate(classes)
                     for j, predicted in enumerate(classes))
    scores = fits.join(pd.DataFrame(records).set_index("key"), how="inner").reset_index()
    core = scores[scores.core]
    summary = core.groupby(["model", "shots"]).agg(
        balanced_accuracy_mean=("balanced_accuracy", "mean"), balanced_accuracy_sd=("balanced_accuracy", "std"),
        macro_f1_mean=("macro_f1", "mean"), macro_f1_sd=("macro_f1", "std"), repeats=("key", "size")).reset_index()
    raw_pairs, paired = _paired(scores)
    counts = pd.DataFrame(cells, columns=["key", "dx", "predicted", "n"]).join(
        fits[["model", "shots", "repeat", "core"]], on="key")
    diagonal = counts[counts.core & counts.dx.eq(counts.predicted)].copy()
    diagonal["support"] = diagonal.dx.map(test.dx.value_counts())
    diagonal["recall"] = diagonal.n / diagonal.support
    recalls = diagonal.groupby(["model", "shots", "dx"]).agg(
        support=("support", "first"), recall_mean=("recall", "mean"), recall_sd=("recall", "std")).reset_index()
    wide = core.pivot(index=["model", "repeat"], columns="shots", values="balanced_accuracy")
    changes = pd.concat([wide[b].sub(wide[a]).rename("delta").reset_index().assign(from_shots=a, to_shots=b)
                         for a, b in ((5, 10), (10, 50), (5, 50))], ignore_index=True)
    timing = fits.groupby(["model", "condition", "shots"]).seconds.agg(
        fits="size", total_seconds="sum", mean_seconds="mean", sd_seconds="std").reset_index()
    cnn = fits[(fits.condition == "base") & (fits.model != "metadata")]
    rates = cnn.groupby(["model", "shots", "setting"]).agg(
        validation_mean=("val_balanced_accuracy", "mean"), validation_sd=("val_balanced_accuracy", "std"),
        selected_count=("core", "sum")).reset_index()
    rate_pairs = cnn[cnn.core].pivot(index=["shots", "repeat"], columns="model", values="setting").reset_index()
    rate_pairs["pretrained_rate"] = np.select(
        [rate_pairs.pretrained < rate_pairs.scratch, rate_pairs.pretrained > rate_pairs.scratch],
        ["lower", "higher"], default="equal")
    generated.mkdir(parents=True, exist_ok=True)
    outputs = {"scores": scores, "summary": summary, "paired": paired, "paired_repeats": raw_pairs,
               "recalls": recalls, "confusion": counts, "budget_changes": changes, "training_times": timing,
               "learning_rates": rates, "learning_rate_pairs": rate_pairs}
    for name, table in outputs.items():
        table.to_csv(results / f"{name}.csv", index=False, lineterminator="\n")
    _tables(generated, summary, paired, recalls, classes)
    _figures(generated, summary, counts, classes)
    return summary
