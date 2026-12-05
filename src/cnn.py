"""Train a small two-layer CNN on the saved splits. Run from the project root.

Uses the same training sample as the baseline (all malignant images plus up to
5,000 benign images, seed 42), tracks training and validation loss, picks the
decision threshold on validation data only, and saves the model to models/cnn.pt.
"""

import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

# Use a local cache and a non-interactive backend when running without a display.
os.environ.setdefault("MPLCONFIGDIR", str(Path("results/.matplotlib").resolve()))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch import nn
from PIL import Image, ImageOps
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, confusion_matrix,
                             recall_score, roc_auc_score, roc_curve)


IMAGE_DIR = Path("data/ISIC_2024_Training_Input")
CACHE_DIR = Path("data/cnn_cache")
MODEL_PATH = Path("models/cnn.pt")
RESULTS_DIR = Path("results")
IMAGE_SIZE = 64
MAX_BENIGN = 5000
SEED = 42
EPOCHS = 25
PATIENCE = 5          # stop if validation AUC has not improved for this many epochs
BATCH_SIZE = 64
EVAL_BATCH_SIZE = 512
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-4


class SmallCNN(nn.Module):
    """Two convolutional layers followed by a small classifier with one output (logit)."""

    def __init__(self, image_size=IMAGE_SIZE):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, padding=1), nn.BatchNorm2d(16), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(16, 32, kernel_size=3, padding=1), nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d(2),
        )
        flat = 32 * (image_size // 4) ** 2
        self.classifier = nn.Sequential(
            nn.Flatten(), nn.Dropout(0.3), nn.Linear(flat, 64), nn.ReLU(), nn.Dropout(0.3), nn.Linear(64, 1),
        )

    def forward(self, x):
        return self.classifier(self.features(x)).squeeze(1)


def _load_one(isic_id, image_size):
    with Image.open(IMAGE_DIR / f"{isic_id}.jpg") as image:
        image = ImageOps.pad(image.convert("RGB"), (image_size, image_size),
                             method=Image.Resampling.BICUBIC, color=(0, 0, 0))
        return np.asarray(image, dtype=np.uint8)


def load_images(frame, image_size=IMAGE_SIZE):
    """Same resize as the baseline (RGB, bicubic, black padding), kept as uint8 (N, H, W, 3)."""
    ids = frame["isic_id"].tolist()
    with ThreadPoolExecutor(max_workers=8) as pool:
        images = list(pool.map(lambda i: _load_one(i, image_size), ids, chunksize=64))
    return np.stack(images) if images else np.empty((0, image_size, image_size, 3), np.uint8)


def load_cached(frame, name, image_size=IMAGE_SIZE):
    """Load resized images, reusing a local cache when it holds exactly the same image IDs."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    pixels_path = CACHE_DIR / f"{name}_{image_size}.npy"
    ids_path = CACHE_DIR / f"{name}_{image_size}_ids.csv"
    ids = frame["isic_id"].astype(str).tolist()
    if pixels_path.exists() and ids_path.exists():
        if pd.read_csv(ids_path)["isic_id"].astype(str).tolist() == ids:
            return np.load(pixels_path)
    print(f"Loading {len(ids)} {name} images (cached after the first run)...", flush=True)
    pixels = load_images(frame, image_size)
    np.save(pixels_path, pixels)
    pd.DataFrame({"isic_id": ids}).to_csv(ids_path, index=False)
    return pixels


def to_tensor(pixels, mean, std, brightness=1.0):
    """uint8 (N, H, W, 3) -> normalized float tensor (N, 3, H, W).

    Brightness multiplies pixels in [0, 1] before normalization, the same way the
    baseline evaluation darkens images (brightness=0.8 is the 20% darker test).
    """
    x = torch.from_numpy(pixels).permute(0, 3, 1, 2).float() / 255.0
    x = x * brightness
    return (x - mean.view(1, 3, 1, 1)) / std.view(1, 3, 1, 1)


def augment(x):
    """Random flips and 90-degree rotations; lesions have no fixed orientation."""
    if torch.rand(1).item() < 0.5:
        x = x.flip(3)
    if torch.rand(1).item() < 0.5:
        x = x.flip(2)
    return torch.rot90(x, int(torch.randint(0, 4, (1,)).item()), dims=(2, 3))


@torch.no_grad()
def predict_pixels(model, pixels, mean, std, device, brightness=1.0, criterion=None, labels=None):
    """Return malignant probabilities (and mean loss if labels are given) in batches."""
    model.eval()
    probabilities, total_loss = [], 0.0
    for start in range(0, len(pixels), EVAL_BATCH_SIZE):
        x = to_tensor(pixels[start:start + EVAL_BATCH_SIZE], mean, std, brightness).to(device)
        logits = model(x)
        if criterion is not None:
            y = torch.from_numpy(labels[start:start + EVAL_BATCH_SIZE]).float().to(device)
            total_loss += criterion(logits, y).item() * len(x)
        probabilities.append(torch.sigmoid(logits).cpu().numpy())
    probabilities = np.concatenate(probabilities) if probabilities else np.empty(0)
    return probabilities, (total_loss / len(pixels) if criterion is not None else None)


def load_cnn(path=MODEL_PATH, device="cpu"):
    """Load the saved CNN bundle for evaluation or the demo notebook."""
    bundle = torch.load(path, map_location=device, weights_only=False)
    model = SmallCNN(bundle["image_size"]).to(device)
    model.load_state_dict(bundle["state_dict"])
    model.eval()
    bundle["model"] = model
    bundle["mean"] = torch.tensor(bundle["mean"])
    bundle["std"] = torch.tensor(bundle["std"])
    return bundle


def predict_probabilities(bundle, frame, brightness=1.0, device="cpu"):
    """Malignant probability for each row of a split frame (needs an isic_id column)."""
    pixels = load_images(frame, bundle["image_size"])
    probabilities, _ = predict_pixels(bundle["model"], pixels, bundle["mean"], bundle["std"],
                                      device, brightness)
    return probabilities


def choose_threshold(labels, probabilities):
    """Threshold that maximizes validation balanced accuracy.

    Ties go to the lower threshold, which keeps sensitivity at least as high. Any value
    between the chosen score and the next lower validation score gives the same
    validation result, so the midpoint is used to leave a margin on both sides.
    """
    fpr, tpr, thresholds = roc_curve(labels, probabilities)
    balanced = (tpr + 1 - fpr) / 2
    candidates = np.clip(thresholds, 0.0, 1.0)
    best = np.flatnonzero(balanced == balanced.max())
    threshold = float(candidates[best[np.argmin(candidates[best])]])
    lower = probabilities[probabilities < threshold]
    if len(lower):
        threshold = (threshold + float(lower.max())) / 2
    return threshold


def score(labels, probabilities, threshold):
    predictions = (probabilities >= threshold).astype(int)
    return {
        "threshold": threshold,
        "accuracy": float(accuracy_score(labels, predictions)),
        "balanced_accuracy": float(balanced_accuracy_score(labels, predictions)),
        "sensitivity": float(recall_score(labels, predictions, zero_division=0)),
        "confusion_matrix": confusion_matrix(labels, predictions, labels=[0, 1]).tolist(),
    }


def check_splits(train, val):
    for name, frame in [("train", train), ("val", val)]:
        if frame.empty or set(frame["label"].unique()) != {0, 1}:
            raise ValueError(f"{name} must contain both benign (0) and malignant (1) images")
        if frame["isic_id"].duplicated().any() or frame["patient_id"].isna().any():
            raise ValueError(f"{name} contains duplicate images or missing patient IDs")
    if set(train["patient_id"]) & set(val["patient_id"]):
        raise ValueError("Train and validation contain overlapping patients")
    if set(train["isic_id"]) & set(val["isic_id"]):
        raise ValueError("Train and validation contain overlapping images")


def save_loss_curve(history, best_epoch):
    fig, (ax_loss, ax_auc) = plt.subplots(1, 2, figsize=(10, 4), constrained_layout=True)
    ax_loss.plot(history["epoch"], history["train_loss"], marker="o", label="Training")
    ax_loss.plot(history["epoch"], history["val_loss"], marker="o", label="Validation")
    ax_loss.set(xlabel="Epoch", ylabel="Weighted BCE loss", title="CNN loss")
    ax_auc.plot(history["epoch"], history["val_auc"], marker="o", color="tab:green")
    ax_auc.set(xlabel="Epoch", ylabel="ROC AUC", title="CNN validation AUC")
    for ax in (ax_loss, ax_auc):
        ax.axvline(best_epoch, color="gray", linestyle="--", label=f"Saved epoch ({best_epoch})")
        ax.legend()
    fig.savefig(RESULTS_DIR / "cnn_loss_curve.png", dpi=150)
    plt.close(fig)


def main():
    if not Path("splits/train.csv").exists() or not Path("splits/val.csv").exists():
        raise SystemExit("Create the splits first: python src/main.py")

    torch.manual_seed(SEED)
    np.random.seed(SEED)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}", flush=True)

    train = pd.read_csv("splits/train.csv")
    val = pd.read_csv("splits/val.csv")
    check_splits(train, val)

    # Identical sampling to the baseline, so both models see the same training images.
    # Only training data is sampled; the validation distribution is left unchanged.
    benign = train[train["label"] == 0]
    malignant = train[train["label"] == 1]
    benign = benign.sample(n=min(MAX_BENIGN, len(benign)), random_state=SEED)
    train = pd.concat([benign, malignant]).sample(frac=1, random_state=SEED).reset_index(drop=True)
    print(f"Training: {len(benign)} benign, {len(malignant)} malignant", flush=True)
    print(f"Validation: {len(val)} images ({int(val['label'].sum())} malignant)", flush=True)

    x_train = load_cached(train, "train")
    x_val = load_cached(val, "val")
    y_train = train["label"].to_numpy()
    y_val = val["label"].to_numpy()

    # Normalize with training-sample statistics only.
    as_float = torch.from_numpy(x_train).float() / 255.0
    mean = as_float.mean(dim=(0, 1, 2))
    std = as_float.std(dim=(0, 1, 2)).clamp_min(1e-6)
    del as_float

    # Class imbalance: weight malignant errors by the benign/malignant ratio in training.
    pos_weight = torch.tensor(len(benign) / len(malignant), dtype=torch.float32, device=device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    model = SmallCNN().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    generator = torch.Generator().manual_seed(SEED)

    history, best_auc, best_epoch, best_state, stale = [], -1.0, 0, None, 0
    for epoch in range(1, EPOCHS + 1):
        model.train()
        order = torch.randperm(len(x_train), generator=generator).numpy()
        running = 0.0
        for start in range(0, len(order), BATCH_SIZE):
            batch = order[start:start + BATCH_SIZE]
            x = augment(to_tensor(x_train[batch], mean, std)).to(device)
            y = torch.from_numpy(y_train[batch]).float().to(device)
            optimizer.zero_grad()
            loss = criterion(model(x), y)
            loss.backward()
            optimizer.step()
            running += loss.item() * len(batch)
        train_loss = running / len(order)

        val_prob, val_loss = predict_pixels(model, x_val, mean, std, device,
                                            criterion=criterion, labels=y_val)
        val_auc = float(roc_auc_score(y_val, val_prob))
        history.append({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss, "val_auc": val_auc})
        print(f"Epoch {epoch:2d}: train loss {train_loss:.4f}, val loss {val_loss:.4f}, val AUC {val_auc:.4f}",
              flush=True)

        # Keep the epoch with the best validation AUC (threshold-free, suits heavy imbalance).
        if val_auc > best_auc:
            best_auc, best_epoch, stale = val_auc, epoch, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            stale += 1
            if stale >= PATIENCE:
                print(f"Stopping early: no AUC improvement for {PATIENCE} epochs.", flush=True)
                break

    model.load_state_dict(best_state)
    val_prob, _ = predict_pixels(model, x_val, mean, std, device)
    threshold = choose_threshold(y_val, val_prob)

    RESULTS_DIR.mkdir(exist_ok=True)
    MODEL_PATH.parent.mkdir(exist_ok=True)
    history = pd.DataFrame(history)
    history.to_csv(RESULTS_DIR / "cnn_history.csv", index=False)
    save_loss_curve(history, best_epoch)

    metrics = {
        "validation_auc": best_auc,
        "chosen_threshold": score(y_val, val_prob, threshold),
        "threshold_0.5_for_reference": score(y_val, val_prob, 0.5),
        "confusion_matrix_order": "rows=true, columns=predicted; classes=[benign, malignant]",
        "threshold_rule": "maximize validation balanced accuracy; ties use the lower threshold",
        "best_epoch": best_epoch,
        "epochs_run": int(history["epoch"].max()),
        "train_images": len(train),
        "train_benign": len(benign),
        "train_malignant": len(malignant),
        "validation_images": len(val),
        "validation_malignant": int(y_val.sum()),
        "image_size": IMAGE_SIZE,
        "pos_weight": float(pos_weight),
        "batch_size": BATCH_SIZE,
        "learning_rate": LEARNING_RATE,
        "weight_decay": WEIGHT_DECAY,
        "random_seed": SEED,
        "device": device,
    }

    torch.save({
        "state_dict": best_state, "image_size": IMAGE_SIZE, "threshold": threshold,
        "mean": mean.tolist(), "std": std.tolist(), "best_epoch": best_epoch, "random_seed": SEED,
        "preprocessing": "RGB, bicubic resize with black padding to 64x64, divide by 255, "
                         "normalize with training mean/std",
    }, MODEL_PATH)
    train[["isic_id", "patient_id", "label"]].to_csv(RESULTS_DIR / "cnn_train_samples.csv", index=False)
    output = val[["isic_id", "patient_id", "label"]].copy()
    output["malignant_probability"] = val_prob
    output["prediction"] = (val_prob >= threshold).astype(int)
    output.to_csv(RESULTS_DIR / "cnn_val_predictions.csv", index=False)
    (RESULTS_DIR / "cnn_metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(json.dumps(metrics, indent=2))
    print(f"Saved model to {MODEL_PATH} and training results to {RESULTS_DIR}/")


if __name__ == "__main__":
    main()
