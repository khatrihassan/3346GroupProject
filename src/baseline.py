"""Simple pixel-based logistic regression baseline. Run from the project root."""

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from PIL import Image, ImageOps
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, recall_score


IMAGE_DIR = Path("data/ISIC_2024_Training_Input")
IMAGE_SIZE = 32
MAX_BENIGN = 5000
SEED = 42


def load_images(frame, image_size=IMAGE_SIZE):
    """Resize, scale pixels to [0, 1], and flatten each RGB image."""
    pixels = np.empty((len(frame), image_size * image_size * 3), dtype=np.float32)
    for i, isic_id in enumerate(frame["isic_id"]):
        with Image.open(IMAGE_DIR / f"{isic_id}.jpg") as image:
            image = ImageOps.pad(
                image.convert("RGB"), (image_size, image_size),
                method=Image.Resampling.BICUBIC, color=(0, 0, 0),
            )
            pixels[i] = np.asarray(image, dtype=np.float32).ravel() / 255.0
    return pixels


def main():
    if not Path("splits/train.csv").exists() or not Path("splits/val.csv").exists():
        raise SystemExit("Create the splits first: python src/main.py")

    train = pd.read_csv("splits/train.csv")
    val = pd.read_csv("splits/val.csv")
    for name, frame in [("train", train), ("val", val)]:
        if frame.empty or set(frame["label"].unique()) != {0, 1}:
            raise ValueError(f"{name} must contain both benign (0) and malignant (1) images")
        if frame["isic_id"].duplicated().any() or frame["patient_id"].isna().any():
            raise ValueError(f"{name} contains duplicate images or missing patient IDs")
    if set(train["patient_id"]) & set(val["patient_id"]):
        raise ValueError("Train and validation contain overlapping patients")
    if set(train["isic_id"]) & set(val["isic_id"]):
        raise ValueError("Train and validation contain overlapping images")

    # Sample only training data; leave the validation distribution unchanged.
    benign = train[train["label"] == 0]
    malignant = train[train["label"] == 1]
    benign = benign.sample(n=min(MAX_BENIGN, len(benign)), random_state=SEED)
    train = pd.concat([benign, malignant]).sample(frac=1, random_state=SEED).reset_index(drop=True)
    print(f"Training: {len(benign)} benign, {len(malignant)} malignant", flush=True)
    print(f"Validation: {len(val)} images", flush=True)

    x_train = load_images(train)
    # Balanced weights help avoid always predicting the majority (benign) class.
    model = LogisticRegression(class_weight="balanced", solver="lbfgs", max_iter=1000)
    model.fit(x_train, train["label"].to_numpy())
    del x_train

    # Predict in batches so the entire validation image array need not fit in RAM.
    probabilities = []
    for start in range(0, len(val), 512):
        batch = load_images(val.iloc[start:start + 512])
        probabilities.append(model.predict_proba(batch)[:, 1])
    probabilities = np.concatenate(probabilities)
    predictions = (probabilities >= 0.5).astype(int)
    labels = val["label"].to_numpy()
    metrics = {
        "accuracy": float(accuracy_score(labels, predictions)),
        "balanced_accuracy": float(balanced_accuracy_score(labels, predictions)),
        "sensitivity": float(recall_score(labels, predictions, zero_division=0)),
        "confusion_matrix": confusion_matrix(labels, predictions, labels=[0, 1]).tolist(),
        "confusion_matrix_order": "rows=true, columns=predicted; classes=[benign, malignant]",
        "train_images": len(train),
        "train_benign": len(benign),
        "train_malignant": len(malignant),
        "validation_images": len(val),
        "image_size": IMAGE_SIZE,
        "threshold": 0.5,
        "random_seed": SEED,
        "iterations": int(model.n_iter_[0]),
        "converged": bool(model.n_iter_[0] < model.max_iter),
    }

    Path("models").mkdir(exist_ok=True)
    Path("results").mkdir(exist_ok=True)
    joblib.dump({
        "model": model, "image_size": IMAGE_SIZE, "threshold": 0.5,
        "preprocessing": "RGB, bicubic resize with black padding, flatten, divide by 255",
    }, "models/baseline.joblib")
    train[["isic_id", "patient_id", "label"]].to_csv("results/baseline_train_samples.csv", index=False)
    output = val[["isic_id", "patient_id", "label"]].copy()
    output["malignant_probability"] = probabilities
    output["prediction"] = predictions
    output.to_csv("results/baseline_val_predictions.csv", index=False)
    Path("results/baseline_metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(json.dumps(metrics, indent=2))
    print("Saved model to models/ and validation results to results/")


if __name__ == "__main__":
    main()
