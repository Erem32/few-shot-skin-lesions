"""Build training-settings charts from saved scores."""

import json

import matplotlib
import pandas as pd

from .ablation import DEFAULT_RATE, PLAIN, RATES, RESULTS, group
from .study import save_csv

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter


BUDGETS = (5, 10, 50)
GENERATED = RESULTS / "figures"
ISOLATED = (
    ("flips", "Flips only", ("scratch", "flips", False), PLAIN),
    ("rotation", "Quarter-turns only", ("scratch", "rotation", False), PLAIN),
    ("decay", "Weight decay only", ("scratch", "none", True), PLAIN),
    ("pretraining", "ImageNet weights only", ("pretrained", "none", False), PLAIN),
    ("lighting", "Lighting added to flips and turns", ("scratch", "extended", False),
     ("scratch", "flips_rotation", False)),
)


def load(shots):
    source = RESULTS if shots == 5 else RESULTS / f"{shots}-shot"
    selection = json.loads((source / "selection.json").read_text(encoding="utf-8"))
    scores = pd.read_csv(source / "runs.csv").set_index("key")
    if not scores.index.is_unique or set(scores.index) != set(selection["checkpoints"]):
        raise ValueError(f"Run inventory does not match the frozen {shots}-shot checkpoints.")
    if not scores.shots.eq(shots).all():
        raise ValueError(f"Wrong budget in {source}")
    return selection, scores


def compare(frame, recipe, rate, control, control_rate, shots):
    keys = [c.key for c in group(recipe, rate, shots)]
    control_keys = [c.key for c in group(control, control_rate, shots)]
    test = frame.loc[keys, "test"].to_numpy()
    baseline = frame.loc[control_keys, "test"].to_numpy()
    paired = test - baseline
    return dict(shots=shots, validation_mean=frame.loc[keys, "validation"].mean(),
                test_mean=test.mean(), test_sd=test.std(ddof=1),
                control_mean=baseline.mean(), control_sd=baseline.std(ddof=1),
                difference_mean=paired.mean(), difference_sd=paired.std(ddof=1))


def _draw(axis, rows, control_label, change_label):
    for kind, label, colour, marker, offset in (
            ("control", control_label, "#687483", "s", -.04),
            ("test", change_label, "#1c6864", "o", .04)):
        axis.errorbar([i + offset for i in range(len(rows))], rows[f"{kind}_mean"],
                      yerr=rows[f"{kind}_sd"], label=label, color=colour,
                      marker=marker, capsize=3)
    axis.set_xticks(range(len(BUDGETS)), labels=BUDGETS)
    axis.yaxis.set_major_formatter(PercentFormatter(xmax=1))
    axis.grid(axis="y", alpha=.22)
    axis.set_xlabel("Training photos per diagnosis", fontsize=8)
    axis.legend(fontsize=7, loc="upper left", frameon=False)


def generate():
    rows = []
    rates = []
    for shots in BUDGETS:
        selection, frame = load(shots)
        rate = selection["common_rate"]
        recipe = tuple(selection["recipe"])
        final_rate = selection["final_rate"]
        for key, _, altered, control in ISOLATED:
            rows.append(dict(change=key, **compare(frame, altered, rate, control, rate, shots)))
        for key, altered, altered_rate in (
                ("plain_tuned", PLAIN, rate),
                ("all_on", ("pretrained", "extended", True), rate),
                ("selected", recipe, final_rate)):
            rows.append(dict(change=key, **compare(frame, altered, altered_rate, PLAIN, DEFAULT_RATE, shots)))
        for name, config in (("Plain", PLAIN), ("Selected recipe", recipe)):
            for candidate_rate in RATES:
                row = compare(frame, config, candidate_rate, PLAIN, DEFAULT_RATE, shots)
                rates.append(dict(recipe=name, rate=candidate_rate, **row))
    summary = pd.DataFrame(rows)
    sweep = pd.DataFrame(rates)
    save_csv(summary, RESULTS / "comparison_summary.csv")
    save_csv(sweep, RESULTS / "rate_sweep.csv")

    GENERATED.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(7.1, 2.45), sharey=True, layout="constrained")
    for axis, (key, title, _, _) in zip(axes, ISOLATED[:3]):
        _draw(axis, summary[summary.change == key], "Plain setup", "One change")
        axis.set_title(title, fontsize=9)
        axis.set_ylim(.15, .75)
    axes[0].set_ylabel("Test balanced accuracy", fontsize=8)
    fig.savefig(GENERATED / "ablation-isolated.png", dpi=180)
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(7.1, 2.45), sharey=True, layout="constrained")
    for axis, key, title, control in zip(axes, ("pretraining", "lighting"),
                                       ("ImageNet weights only", "Lighting added"),
                                       ("Plain setup", "Flips + turns")):
        _draw(axis, summary[summary.change == key], control, "One change")
        axis.set_title(title, fontsize=9)
        axis.set_ylim(.15, .75)
    axes[0].set_ylabel("Test balanced accuracy", fontsize=8)
    axis = axes[-1]
    for shots, colour, marker in zip(BUDGETS, ("#687483", "#b8642a", "#1c6864"), ("s", "^", "o")):
        subset = sweep[(sweep.shots == shots) & (sweep.recipe == "Plain")]
        axis.errorbar(range(3), subset.test_mean, yerr=subset.test_sd, color=colour,
                      marker=marker, capsize=3, label=f"{shots} per class")
    axis.set_xticks(range(3), labels=[f"{rate:g}" for rate in RATES])
    axis.set_xlabel("Learning rate", fontsize=8)
    axis.set_title("Plain setup: learning rate", fontsize=9)
    axis.grid(axis="y", alpha=.22)
    axis.legend(fontsize=7, loc="upper left", frameon=False)
    fig.savefig(GENERATED / "ablation-other.png", dpi=180)
    plt.close(fig)

    fig, axis = plt.subplots(figsize=(6, 2.55), layout="constrained")
    configurations = (
        ("plain_tuned", "Plain, default rate", "control", "#687483", "s"),
        ("plain_tuned", "Plain, selected rate", "test", "#627dba", "^"),
        ("all_on", "All changes on, common rate", "test", "#b8642a", "D"),
        ("selected", "Final combination chosen on validation", "test", "#1c6864", "o"),
    )
    for i, (key, label, kind, colour, marker) in enumerate(configurations):
        subset = summary[summary.change == key]
        axis.errorbar([j + .04 * (i - 1.5) for j in range(3)], subset[f"{kind}_mean"],
                      yerr=subset[f"{kind}_sd"], color=colour, marker=marker, capsize=3, label=label)
    axis.set_xticks(range(3), labels=BUDGETS)
    axis.set_ylim(.15, .83)
    axis.yaxis.set_major_formatter(PercentFormatter(xmax=1))
    axis.set(xlabel="Training photos per diagnosis", ylabel="Test balanced accuracy")
    axis.grid(axis="y", alpha=.22)
    axis.legend(loc="upper left", fontsize=7, frameon=False, ncol=2)
    fig.savefig(GENERATED / "ablation-combined.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    generate()
