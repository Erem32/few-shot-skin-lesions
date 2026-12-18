"""Local training, evaluation and prediction interface."""

import json

import pandas as pd
import streamlit as st

from lesions.models import CLASSES, checkpoint_model, predict_batch
from lesions.study import DATA, RESULTS, ROOT, RUNS, Candidate, Dataset, rgb_image, run_one


MODEL_NAMES = {"pretrained": "ImageNet ResNet-18", "scratch": "ResNet-18 from scratch",
               "metadata": "Metadata logistic regression"}
LABELS = dict(zip(CLASSES, ("Actinic keratoses / intraepithelial carcinoma", "Basal cell carcinoma",
                           "Benign keratosis-like lesions", "Dermatofibroma", "Melanoma",
                           "Melanocytic nevi", "Vascular lesions")))
MANUAL = ROOT / "runs" / "manual"


def train():
    if not (DATA / "manifest.csv").is_file():
        st.info("Prepare the training data from the project directory.")
        st.code("python -m lesions prepare")
        return
    with st.form("training"):
        model = st.selectbox("Model", MODEL_NAMES, format_func=MODEL_NAMES.get)
        shots = st.selectbox("Labelled lesions per class", (5, 10, 50))
        repeat = st.selectbox("Repeat seed", range(5))
        epochs = st.number_input("CNN epochs", 1, 50, 5)
        submitted = st.form_submit_button("Train model", type="primary")
    if submitted:
        candidate = Candidate(model, shots, repeat, 0.1 if model == "metadata" else 0.001,
                              epochs=1 if model == "metadata" else epochs)
        try:
            with st.spinner("Training or loading the saved run…"):
                record, fitted = run_one(Dataset(), candidate, MANUAL)
            st.session_state["training_result"] = (record, fitted)
        except (ValueError, OSError, RuntimeError) as error:
            st.error(str(error))
    if "training_result" in st.session_state:
        record, fitted = st.session_state["training_result"]
        st.metric("Validation balanced accuracy", f"{record['val_balanced_accuracy']:.1%}")
        st.success(f"{'Trained' if fitted else 'Reused'} {record['key']}. Available under Predict.")
        if len(record["history"]) > 1:
            st.line_chart(pd.DataFrame(record["history"]), x="epoch", y="val_balanced_accuracy")


def result_table(frame, columns, percents=(), points=()):
    values = frame[list(columns)].rename(columns=columns)
    config = {}
    for fields, fmt in ((percents, "%.1f%%"), (points, "%+.1f")):
        for field in fields:
            label = columns[field]
            values[label] *= 100
            config[label] = st.column_config.NumberColumn(format=fmt)
    st.dataframe(values, hide_index=True, column_config=config)


def original_results():
    scores = pd.read_csv(RESULTS / "summary.csv")
    scores.model = scores.model.map(MODEL_NAMES)
    st.caption("Same training photos for the two image models at each budget. The metadata model uses age, sex and lesion location.")
    chart = scores.assign(test_percent=scores.balanced_accuracy_mean * 100)
    st.line_chart(chart, x="shots", y="test_percent", color="model",
                  x_label="Training photos per diagnosis", y_label="Test balanced accuracy (%)")
    result_table(scores, {"model": "Model", "shots": "Photos per diagnosis",
                          "balanced_accuracy_mean": "Balanced accuracy", "macro_f1_mean": "Macro F1"},
                 percents=("balanced_accuracy_mean", "macro_f1_mean"))
    st.caption("Macro F1 also weights each diagnosis equally and accounts for both missed cases and incorrect predictions.")
    pairs_path = RESULTS / "paired.csv"
    if pairs_path.is_file():
        with st.expander("Original paired comparisons"):
            pairs = pd.read_csv(pairs_path)
            names = {"pretraining": "ImageNet vs. scratch", "flips": "Flips vs. no flips",
                     "extended": "Add turns and lighting to flips", "weight_decay": "Decay vs. no decay",
                     "flips_5_minus_50": "Flip gain at 5 vs. 50", "weight_decay_5_minus_50": "Decay gain at 5 vs. 50"}
            pairs["budget"] = pairs.shots.astype(str).where(~pairs.contrast.str.endswith("_5_minus_50"), "5 vs. 50")
            pairs["contrast"] = pairs.contrast.map(names)
            result_table(pairs, {"contrast": "Comparison", "budget": "Photos per diagnosis",
                                 "mean": "Mean change (points)", "sd": "Spread across runs (points)"},
                         points=("mean", "sd"))


def follow_up_results(path):
    results = pd.read_csv(path)
    chosen = results[results.change == "selected"]
    st.caption("Each row averages five runs on the test set. The combined settings were chosen using validation scores.")
    result_table(chosen, {"shots": "Photos per diagnosis", "control_mean": "Plain setup",
                          "test_mean": "Chosen combination", "difference_mean": "Change (percentage points)"},
                 percents=("control_mean", "test_mean"), points=("difference_mean",))
    st.subheader("What changed one at a time")
    shots = st.selectbox("Photos per diagnosis", (5, 10, 50), index=2)
    names = {"flips": "Flips only", "rotation": "Quarter-turns only", "decay": "Weight decay only",
             "pretraining": "ImageNet weights only", "lighting": "Lighting added to flips and turns"}
    changes = results[results.shots.eq(shots) & results.change.isin(names)].copy()
    changes["change"] = changes.change.map(names)
    result_table(changes, {"change": "Setting changed", "control_mean": "Matched reference",
                           "test_mean": "With change", "difference_mean": "Change (percentage points)"},
                 percents=("control_mean", "test_mean"), points=("difference_mean",))
    st.caption("Each change has its own matched reference at the same learning rate. These gains can overlap.")


def results():
    original = RESULTS / "summary.csv"
    follow_up = RESULTS / "ablation" / "comparison_summary.csv"
    if not original.is_file():
        st.info("Test results appear here after the study finishes.")
        return
    with st.expander("How to read these results"):
        st.markdown(
            "**Balanced accuracy** is the average of the seven diagnosis-specific success rates. "
            "Each diagnosis counts equally. Uniform random guessing averages about **14.3%**. "
            "This screen shows average scores on separate test lesions. The Train view shows "
            "the validation score for one run."
        )
    if follow_up.is_file():
        changes_tab, original_tab = st.tabs(["Training changes", "Original model comparison"])
        with changes_tab:
            follow_up_results(follow_up)
        with original_tab:
            original_results()
    else:
        original_results()


def checkpoints():
    paths = {}
    release = ROOT / "models" / "demo.pt"
    local_selection = RESULTS / "selection.json"
    if release.is_file():
        paths["50-shot pretrained demo"] = release
    elif local_selection.is_file():
        key = json.loads(local_selection.read_text(encoding="utf-8"))["demo"]
        path = RUNS / key / "model.pt"
        if path.is_file():
            paths["50-shot pretrained demo"] = path
    paths.update({p.parent.name: p for p in sorted(MANUAL.glob("*/model.pt"))})
    return paths


def predict():
    paths = checkpoints()
    if not paths:
        st.info("Train a model or place the demo release checkpoint at models/demo.pt.")
        return
    name = st.selectbox("Checkpoint", paths)
    path = paths[name]
    try:
        kind = checkpoint_model(path)
        image, metadata = None, None
        if kind == "metadata":
            age = st.number_input("Age in years", min_value=0, max_value=120, value=None)
            sex = st.selectbox("Sex", ("unknown", "female", "male"))
            location = st.text_input("Anatomical location", "unknown")
            metadata = pd.DataFrame([dict(age=age, sex=sex, localization=location.strip().lower())])
        else:
            use_sample = False
            if (DATA / "manifest.csv").is_file():
                use_sample = st.checkbox("Use a HAM10000 validation example")
            source = None
            if use_sample:
                manifest = pd.read_csv(DATA / "manifest.csv")
                row = manifest.loc[manifest.split == "val"].iloc[0]
                source = DATA / row.image_path
            else:
                source = st.file_uploader("Dermoscopic image", type=["jpg", "jpeg", "png"])
            if source is not None:
                image = rgb_image(source)[None]
                st.image(image[0], width=164)
        if st.button("Run prediction", type="primary", disabled=kind != "metadata" and image is None):
            scores = predict_batch(path, image, metadata)[0]
            st.dataframe(pd.DataFrame({"Class": [LABELS[c] for c in CLASSES], "Score": scores})
                         .sort_values("Score", ascending=False), hide_index=True,
                         column_config={"Score": st.column_config.ProgressColumn(min_value=0, max_value=1,
                                                                                 format="percent")})
    except (ValueError, OSError, RuntimeError) as error:
        st.error(str(error))


def main():
    st.set_page_config(page_title="Few-shot dermoscopy", page_icon="🔬", layout="wide")
    st.title("Few-shot dermoscopy")
    st.caption("HAM10000 research study · seven lesion classes · 5, 10 or 50 labels per class")
    views = {"Train": train, "Study results": results, "Predict": predict}
    view = st.segmented_control("View", views, default="Train", label_visibility="collapsed")
    if view:
        views[view]()
    st.caption("For research use. Not a diagnostic tool.")


if __name__ == "__main__":
    main()
