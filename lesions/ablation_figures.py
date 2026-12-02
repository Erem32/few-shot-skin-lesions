"""Build the study's training-settings figures from saved scores."""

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
    GENERATED.mkdir(parents=True, exist_ok=True)
    rows = []
    rates = []
    labels = {"none": "None", "flips": "Flips", "rotation": "Turns",
              "flips_rotation": "Flips + turns", "extended": "Flips + turns + lighting"}
    table = []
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
        combined = rows[-1]
        start, augmentation, decay = recipe
        table.append([str(shots), "ImageNet" if start == "pretrained" else "Random",
                      labels[augmentation], "On" if decay else "Off", f"{final_rate:g}",
                      f"{100 * combined['validation_mean']:.2f}", f"{100 * combined['test_mean']:.1f}"])

    summary = pd.DataFrame(rows)
    sweep = pd.DataFrame(rates)
    decay_runs = pd.read_csv(RESULTS / "decay_check.csv")
    decay_pairs = decay_runs.pivot(index=["shots", "repeat"], columns="decay", values="test")
    decay_delta = (decay_pairs[True] - decay_pairs[False]).groupby("shots").mean()
    if len(decay_pairs) != 15 or decay_pairs.isna().any().any():
        raise ValueError("Weight decay check needs five matched runs per budget.")
    save_csv(summary, RESULTS / "comparison_summary.csv")
    save_csv(sweep, RESULTS / "rate_sweep.csv")

    with (GENERATED / "ablation-effects.tex").open("w", encoding="utf-8", newline="\n") as out:
        out.write(r"\begin{tabular}{lrrr}\toprule" + "\n")
        out.write(r"Change & 5 photos/class & 10 photos/class & 50 photos/class \\\midrule" + "\n")
        for key, title, _, _ in ISOLATED:
            values = summary[summary.change == key].difference_mean
            row = [title, *(f"{100 * value:+.1f}" for value in values)]
            out.write(" & ".join(row) + r" \\" + "\n")
        row = ["Weight decay at rate 0.001", *(f"{100 * decay_delta.loc[shots]:+.1f}" for shots in BUDGETS)]
        out.write(" & ".join(row) + r" \\" + "\n")
        out.write(r"\bottomrule\end{tabular}" + "\n")

    final = summary[summary.change == "selected"]
    plain = ", ".join(f"{100 * value:.1f}\\%" for value in final.control_mean)
    selected = ", ".join(f"{100 * value:.1f}\\%" for value in final.test_mean)
    differences = ", ".join(f"{100 * value:+.1f}" for value in final.difference_mean)
    numbers = (
        f"At 5, 10 and 50 photos per diagnosis, the plain setup scored {plain}. "
        f"The final recipes scored {selected}, respectively. "
        f"The paired differences from the plain setup were {differences} percentage points.\n"
    )
    (GENERATED / "ablation-numbers.tex").write_text(numbers, encoding="utf-8", newline="\n")

    fig, axes = plt.subplots(1, 3, figsize=(7.1, 2.45), sharey=True, layout="constrained")
    for axis, (key, title, _, _) in zip(axes, ISOLATED[:3]):
        _draw(axis, summary[summary.change == key], "Plain setup", "One change")
        axis.set_title(title, fontsize=9)
        axis.set_ylim(.15, .75)
    axes[0].set_ylabel("Test balanced accuracy", fontsize=8)
    fig.savefig(GENERATED / "ablation-isolated.pdf", metadata={"CreationDate": None})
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
    fig.savefig(GENERATED / "ablation-other.pdf", metadata={"CreationDate": None})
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
    fig.savefig(GENERATED / "ablation-combined.pdf", metadata={"CreationDate": None})
    plt.close(fig)

    with (GENERATED / "ablation-recipes.tex").open("w", encoding="utf-8", newline="\n") as out:
        out.write(r"\begin{tabular}{rlllrrr}\toprule" + "\n")
        out.write(r"Photos/class & Start & Augmentation & Decay & Rate & Validation (\%) & Test (\%) \\\midrule" + "\n")
        for row in table:
            out.write(" & ".join(row) + r" \\" + "\n")
        out.write(r"\bottomrule\end{tabular}" + "\n")


if __name__ == "__main__":
    generate()
