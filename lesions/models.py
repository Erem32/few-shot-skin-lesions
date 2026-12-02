"""Fit the three study models and score their portable checkpoints."""

import os
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from torch import nn
from torchvision.models import ResNet18_Weights, resnet18

from .data import LABELS as CLASSES

_MEAN = (0.485, 0.456, 0.406)
_STD = (0.229, 0.224, 0.225)
_CATEGORICAL = ("sex", "localization")
ABLATION_AUGMENTATION = ("none", "flips", "rotation", "flips_rotation", "extended")
_ABLATION_CONDITIONS = {
    f"ablation-{augmentation}-{decay}": (augmentation, 1e-4 if decay == "decay" else 0)
    for augmentation in ABLATION_AUGMENTATION for decay in ("decay", "no_decay")
}


def _device():
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    if torch.cuda.is_available():
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        return torch.device("cuda")
    return torch.device("cpu")


def _pixels(images, device):
    images = np.asarray(images)
    if images.dtype != np.uint8 or images.ndim != 4 or images.shape[1:] != (82, 82, 3):
        raise ValueError("Expected uint8 RGB images of shape (N, 82, 82, 3).")
    # Copy read-only mmap slices before passing them to torch.
    return torch.from_numpy(images.copy()).to(device).permute(0, 3, 1, 2).float().div_(255)


def _normalize(pixels):
    mean = pixels.new_tensor(_MEAN).view(1, 3, 1, 1)
    std = pixels.new_tensor(_STD).view(1, 3, 1, 1)
    return (pixels - mean) / std


def _augment(pixels, condition, flip_rng, extra_rng, lighting_rng=None):
    if condition == "no_flips":
        return pixels
    n = len(pixels)
    if condition != "rotation":
        changes = torch.as_tensor(flip_rng.random((2, n)) < 0.5, device=pixels.device)
        horizontal, vertical = changes.view(2, n, 1, 1, 1)
        pixels = torch.where(horizontal, pixels.flip((-1,)), pixels)
        pixels = torch.where(vertical, pixels.flip((-2,)), pixels)
    if condition in ("rotation", "flips_rotation", "extended"):
        turns = torch.as_tensor(extra_rng.integers(4, size=n), device=pixels.device).view(-1, 1, 1, 1)
        rotated = pixels
        for k in (1, 2, 3):
            rotated = torch.where(turns == k, pixels.rot90(k, (-2, -1)), rotated)
        if condition != "extended":
            return rotated
        lighting_rng = extra_rng if lighting_rng is None else lighting_rng
        factors = torch.as_tensor(lighting_rng.uniform(0.9, 1.1, size=(2, n)),
                                  device=pixels.device, dtype=pixels.dtype).view(2, n, 1, 1, 1)
        brightness, contrast = factors
        bright = (rotated * brightness).clamp_(0, 1)
        # Contrast around the image's mean luminance, preserving the RGB channels.
        luma = (bright.mean((-2, -1), keepdim=True)
                * bright.new_tensor((0.299, 0.587, 0.114)).view(1, 3, 1, 1)).sum(1, keepdim=True)
        pixels = (luma + contrast * (bright - luma)).clamp_(0, 1)
    return pixels


def _network(pretrained):
    weights = ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
    net = resnet18(weights=weights)
    net.fc = nn.Linear(net.fc.in_features, len(CLASSES))
    return net


def _amp(device):
    # BF16 preserves FP32's exponent range without a loss scaler on supported GPUs.
    enabled = device.type == "cuda" and torch.cuda.is_bf16_supported()
    return torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=enabled)


@torch.inference_mode()
def _cnn_logits(net, inputs):
    net.eval()
    with _amp(inputs.device):
        return torch.cat([net(batch).float() for batch in inputs.split(128)])


def _balanced_accuracy(y, predicted):
    counts = np.bincount(y, minlength=len(CLASSES))
    if (counts == 0).any():
        raise ValueError("Validation must include all seven classes.")
    correct = np.bincount(y[y == predicted], minlength=len(CLASSES))
    return float((correct / counts).mean())


def _categories(frame, column):
    return frame[column].astype("string").fillna("__missing__").to_numpy(dtype=str)


def _metadata_features(frame, preprocessing):
    age = pd.to_numeric(frame["age"]).fillna(preprocessing["median"]).to_numpy(dtype=float)
    columns = [(age - preprocessing["mean"]) / preprocessing["scale"]]
    for column in _CATEGORICAL:
        values = _categories(frame, column)
        columns.extend(values == level for level in preprocessing[column])
    return np.column_stack(columns)


def _metadata_probabilities(checkpoint, frame):
    features = _metadata_features(frame, checkpoint["preprocessing"])
    logits = features @ checkpoint["coef"].numpy().T + checkpoint["intercept"].numpy()
    exp = np.exp(logits - logits.max(axis=1, keepdims=True))
    return exp / exp.sum(axis=1, keepdims=True)


def _fit_metadata(train, val, y, val_y, setting):
    observed = pd.to_numeric(train["age"]).dropna()
    median = float(observed.median()) if len(observed) else 0.0
    ages = pd.to_numeric(train["age"]).fillna(median)
    preprocessing = {"median": median, "mean": float(ages.mean()), "scale": float(ages.std(ddof=0)) or 1.0}
    for column in _CATEGORICAL:
        preprocessing[column] = sorted(set(_categories(train, column).tolist()))
    clf = LogisticRegression(C=setting, solver="lbfgs", max_iter=2000)
    clf.fit(_metadata_features(train, preprocessing), y)
    checkpoint = {"preprocessing": preprocessing, "coef": torch.from_numpy(clf.coef_),
                  "intercept": torch.from_numpy(clf.intercept_)}
    probs = _metadata_probabilities(checkpoint, val)
    score = _balanced_accuracy(val_y, probs.argmax(axis=1))
    return checkpoint, [{"epoch": 0, "val_balanced_accuracy": score}]


def _fit_cnn(model, images, train_idx, val_idx, y, val_y, repeat, setting, condition, epochs):
    device = _device()
    torch.manual_seed(repeat)
    net = _network(pretrained=model == "pretrained").to(device, memory_format=torch.channels_last)
    augmentation, decay = _ABLATION_CONDITIONS.get(condition, (condition, 0 if condition == "no_decay" else 1e-4))
    if augmentation == "none":
        augmentation = "no_flips"
    optimizer = torch.optim.AdamW(net.parameters(), lr=setting, weight_decay=decay,
                                  fused=device.type == "cuda")
    # Partition RNG streams so model construction and added transforms cannot perturb batch order or shared flips.
    order_rng, flip_rng, extra_rng, lighting_rng = map(np.random.default_rng, np.random.SeedSequence(repeat).spawn(4))
    if condition not in _ABLATION_CONDITIONS:
        lighting_rng = None  # Preserve the original extended recipe's random sequence.
    train = _pixels(images[train_idx], device)
    if augmentation != "extended":
        train = _normalize(train)  # Normalization commutes with flips.
    val = _normalize(_pixels(images[val_idx], device))
    targets = torch.as_tensor(y, device=device)
    history, best_state, best_score = [], None, -1.0
    for epoch in range(1, epochs + 1):
        net.train()
        order = torch.as_tensor(order_rng.permutation(len(train)), device=device)
        epoch_images = _augment(train, augmentation, flip_rng, extra_rng, lighting_rng)
        if augmentation == "extended":
            epoch_images = _normalize(epoch_images)
        epoch_images = epoch_images[order].contiguous(memory_format=torch.channels_last)
        epoch_targets = targets[order]
        for batch, target in zip(epoch_images.split(16), epoch_targets.split(16)):
            optimizer.zero_grad(set_to_none=True)
            with _amp(device):
                loss = nn.functional.cross_entropy(net(batch), target)
            loss.backward()
            optimizer.step()
        if epoch % 5 == 0 or epoch == epochs:
            predicted = _cnn_logits(net, val).argmax(1).cpu().numpy()
            score = _balanced_accuracy(val_y, predicted)
            history.append({"epoch": epoch, "val_balanced_accuracy": score})
            if score > best_score:
                best_score = score
                best_state = {key: value.detach().to("cpu", copy=True) for key, value in net.state_dict().items()}
    return {"state": best_state}, history


def fit(model: str, data: pd.DataFrame, images: np.ndarray | None, shots: int, repeat: int,
        setting: float, condition: str, epochs: int, output: Path) -> dict:
    """Train one candidate, store its best validation checkpoint, and return its validation history."""
    if (model not in {"metadata", "pretrained", "scratch"}
            or condition not in {"base", "no_flips", "extended", "no_decay", *_ABLATION_CONDITIONS}):
        raise ValueError("Unrecognised model or condition.")
    if setting <= 0 or epochs < 1 or shots < 1 or repeat not in range(5):
        raise ValueError("Require a positive setting, epoch count and shot count, and a repeat in 0..4.")
    if model == "metadata" and condition != "base":
        raise ValueError("Image-training conditions do not apply to metadata.")
    start = time.perf_counter()
    train_idx = np.flatnonzero(data["split"].eq("pool") & data[f"rank_{repeat}"].between(1, shots))
    val_idx = np.flatnonzero(data["split"].eq("val"))
    train, val = data.iloc[train_idx], data.iloc[val_idx]
    y = pd.Categorical(train["dx"], categories=CLASSES).codes.astype(np.int64)
    val_y = pd.Categorical(val["dx"], categories=CLASSES).codes.astype(np.int64)
    if (y < 0).any() or (val_y < 0).any() or not (np.bincount(y, minlength=len(CLASSES)) == shots).all():
        raise ValueError("Manifest must contain the seven known classes and exactly K training lesions per class.")
    if model == "metadata":
        checkpoint, history = _fit_metadata(train, val, y, val_y, setting)
    else:
        if images is None or len(images) != len(data):
            raise ValueError("Image cache and manifest lengths must match.")
        checkpoint, history = _fit_cnn(model, images, train_idx, val_idx, y, val_y, repeat, setting, condition, epochs)
    best = max(history, key=lambda row: row["val_balanced_accuracy"])
    checkpoint.update(model=model, classes=list(CLASSES), setting=float(setting), condition=condition,
                      shots=int(shots), repeat=int(repeat), best_epoch=best["epoch"])
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=output.parent, delete=False, suffix=".partial") as handle:
        temp = Path(handle.name)
    try:
        torch.save(checkpoint, temp)
        os.replace(temp, output)
    finally:
        temp.unlink(missing_ok=True)
    return {"best_epoch": best["epoch"], "val_balanced_accuracy": best["val_balanced_accuracy"],
            "history": history, "seconds": time.perf_counter() - start}


def _load(checkpoint):
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True, mmap=True)
    if tuple(saved["classes"]) != CLASSES:
        raise ValueError("Checkpoint uses an incompatible class order.")
    return saved


def checkpoint_model(checkpoint: Path) -> str:
    return _load(checkpoint)["model"]


def predict_batch(checkpoint: Path, images: np.ndarray | None, metadata: pd.DataFrame | None) -> np.ndarray:
    """Return one probability per class in CLASSES order for each image or metadata row."""
    saved = _load(checkpoint)
    if saved["model"] == "metadata":
        if metadata is None or len(metadata) == 0:
            raise ValueError("Supply at least one metadata row.")
        return _metadata_probabilities(saved, metadata)
    if images is None or len(images) == 0:
        raise ValueError("Supply at least one RGB image.")
    device = _device()
    net = _network(False)
    net.load_state_dict(saved["state"])
    net.to(device, memory_format=torch.channels_last)
    # Bound GPU memory on large, externally supplied image batches.
    predictions = []
    for start in range(0, len(images), 128):
        batch = _normalize(_pixels(images[start:start + 128], device))
        predictions.append(_cnn_logits(net, batch).softmax(1).cpu().numpy())
    return np.concatenate(predictions)
