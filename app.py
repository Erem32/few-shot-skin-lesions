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


def results():
    path = RESULTS / "summary.csv"
    pairs_path = RESULTS / "paired.csv"
    if not path.is_file() or not pairs_path.is_file():
        st.info("Held-out results appear here after the full study and evaluation finish.")
        return
    scores = pd.read_csv(path)
    scores.model = scores.model.map(MODEL_NAMES)
    with st.expander("How to read these results"):
        st.markdown(
            "The study compares two ResNet-18 models, one fine-tuned from ImageNet weights "
            "and one trained from scratch, plus a model using age, sex and lesion location. "
            "Each model was tested at 5, 10 and 50 labelled lesions per class across five repeats. "
            "These charts show the held-out study results. The Train tab reports validation scores "
            "for individual runs."
        )
        st.markdown(
            "**Balanced accuracy** averages the percentage of correctly identified cases within "
            "each of the seven diagnoses, giving each diagnosis equal weight. Uniform random "
            "guessing averages about **14.3%**. The most direct comparison uses models trained "
            "on the same examples at the same label budget."
        )
    st.line_chart(scores, x="shots", y="balanced_accuracy_mean", color="model",
                  x_label="Labelled lesions per class", y_label="Test balanced accuracy")
    st.dataframe(scores, hide_index=True)
    st.subheader("Paired changes in balanced accuracy")
    pairs = pd.read_csv(pairs_path)
    pairs[["mean", "sd"]] *= 100
    st.caption("Means and sample standard deviations across five repeats, in percentage points.")
    st.dataframe(pairs, hide_index=True)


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
