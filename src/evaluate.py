"""Compare the saved baseline and CNN on original and 20% darker test images."""

import os
from pathlib import Path

# Use a local cache and a non-interactive backend when running without a display.
os.environ.setdefault("MPLCONFIGDIR", str(Path("results/.matplotlib").resolve()))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import joblib
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, recall_score

from baseline import IMAGE_DIR, load_images
import cnn


OUT_DIR = Path("results/evaluation")
BATCH_SIZE = 512


def read_test_split():
    """Check the full saved splits before evaluating; do not resample the test set."""
    parts = {name: pd.read_csv(f"splits/{name}.csv") for name in ["train", "val", "test"]}
    for name, frame in parts.items():
        if frame.empty or not frame["label"].isin([0, 1]).all():
            raise ValueError(f"Invalid labels or empty {name} split")
        if frame["isic_id"].isna().any() or frame["isic_id"].duplicated().any():
            raise ValueError(f"Missing or duplicate image IDs in {name}")
        if frame["patient_id"].isna().any():
            raise ValueError(f"Missing patient IDs in {name}")
    if set(parts["test"]["label"]) != {0, 1}:
        raise ValueError("The test split must contain both classes")
    for name in ["train", "val"]:
        for column in ["isic_id", "patient_id"]:
            if set(parts["test"][column]) & set(parts[name][column]):
                raise ValueError(f"Test/{name} overlap in {column}")
    return parts["test"].reset_index(drop=True)


def score_predictions(labels, predictions):
    tn, fp, fn, tp = confusion_matrix(labels, predictions, labels=[0, 1]).ravel()
    return {
        "accuracy": accuracy_score(labels, predictions),
        "balanced_accuracy": balanced_accuracy_score(labels, predictions),
        "sensitivity": recall_score(labels, predictions, zero_division=0),
        "true_negative": int(tn), "false_positive": int(fp),
        "false_negative": int(fn), "true_positive": int(tp),
    }


def save_confusion_matrices(metrics, name):
    fig, axes = plt.subplots(1, 2, figsize=(9, 4), constrained_layout=True)
    largest = metrics[["true_negative", "false_positive", "false_negative", "true_positive"]].to_numpy().max()
    for ax, (_, row) in zip(axes, metrics.iterrows()):
        matrix = np.array([[row.true_negative, row.false_positive],
                           [row.false_negative, row.true_positive]], dtype=int)
        ax.imshow(matrix, cmap="Blues", vmin=0, vmax=largest)
        for (y, x), count in np.ndenumerate(matrix):
            ax.text(x, y, str(count), ha="center", va="center",
                    color="white" if count > largest / 2 else "black")
        ax.set(xticks=[0, 1], yticks=[0, 1],
               xticklabels=["Benign", "Malignant"], yticklabels=["Benign", "Malignant"],
               xlabel="Predicted label", ylabel="True label", title=f"{name}: {row.condition}")
    fig.savefig(OUT_DIR / f"{name}_confusion_matrices.png", dpi=150)
    plt.close(fig)


def save_error_examples(predictions, condition, brightness, name):
    """Show up to four false negatives and four false positives, in split order."""
    fig, axes = plt.subplots(2, 4, figsize=(12, 6), constrained_layout=True)
    for row, true_label in enumerate([1, 0]):
        examples = predictions[(predictions.label == true_label) &
                               (predictions.prediction != true_label)].head(4)
        for ax in axes[row]:
            ax.axis("off")
        for ax, example in zip(axes[row], examples.itertuples()):
            with Image.open(IMAGE_DIR / f"{example.isic_id}.jpg") as image:
                pixels = np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0
            ax.imshow(pixels * brightness)
            error_type = "False negative" if true_label == 1 else "False positive"
            ax.set_title(f"{error_type}: {example.isic_id}\nP(malignant)={example.malignant_probability:.3f}", fontsize=9)
    fig.suptitle(f"{name} mistakes — {condition} (first four of each type)")
    fig.savefig(OUT_DIR / f"{name}_errors_{condition}.png", dpi=150)
    plt.close(fig)


def main():
    if not Path("models/baseline.joblib").exists():
        raise SystemExit("Train the baseline first: python src/baseline.py")
    if not cnn.MODEL_PATH.exists():
        raise SystemExit("Train the CNN first: python src/cnn.py")
    if not all(Path(f"splits/{name}.csv").exists() for name in ["train", "val", "test"]):
        raise SystemExit("Missing splits. Restore the splits used to train the model.")
    test = read_test_split()
    saved = joblib.load("models/baseline.joblib")
    model = saved["model"]
    threshold = saved["threshold"]
    if list(model.classes_) != [0, 1] or not 0 <= threshold <= 1:
        raise ValueError("Expected benign=0, malignant=1 and a threshold in [0, 1]")
    cnn_bundle = cnn.load_cnn()
    thresholds = {"baseline": threshold, "cnn": cnn_bundle["threshold"]}

    print(f"Testing {len(test)} images ({int(test.label.sum())} malignant).", flush=True)
    probabilities = {(name, condition): [] for name in thresholds
                     for condition in ["original", "darker_20_percent"]}
    for start in range(0, len(test), BATCH_SIZE):
        pixels = load_images(test.iloc[start:start + BATCH_SIZE], saved["image_size"])
        cnn_pixels = cnn.load_images(test.iloc[start:start + BATCH_SIZE], cnn_bundle["image_size"])
        for condition, brightness in [("original", 1.0), ("darker_20_percent", 0.8)]:
            probabilities["baseline", condition].append(model.predict_proba(pixels * brightness)[:, 1])
            cnn_prob, _ = cnn.predict_pixels(cnn_bundle["model"], cnn_pixels,
                cnn_bundle["mean"], cnn_bundle["std"], "cpu", brightness)
            probabilities["cnn", condition].append(cnn_prob)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    scores, errors = [], []
    for (name, condition), batches in probabilities.items():
        threshold = thresholds[name]
        output = test[["isic_id", "patient_id", "label"]].copy()
        output["malignant_probability"] = np.concatenate(batches)
        if not np.isfinite(output.malignant_probability).all() or not output.malignant_probability.between(0, 1).all():
            raise ValueError("Model produced invalid probabilities")
        output["prediction"] = (output.malignant_probability >= threshold).astype(int)
        output["condition"] = condition
        output["model"] = name
        output.to_csv(OUT_DIR / f"{name}_predictions_{condition}.csv", index=False)
        scores.append({"model": name, "condition": condition, "threshold": threshold,
                       "test_images": len(test), **score_predictions(output.label, output.prediction)})
        errors.append(output[output.label != output.prediction])
        save_error_examples(output, condition, 1.0 if condition == "original" else 0.8, name)

    metrics = pd.DataFrame(scores)
    metrics.to_csv(OUT_DIR / "test_metrics.csv", index=False)
    errors = pd.concat(errors)
    for name in thresholds:
        errors[errors.model == name].to_csv(OUT_DIR / f"{name}_misclassified.csv", index=False)
        save_confusion_matrices(metrics[metrics.model == name], name)

    lines = [
        "BASELINE VS CNN TEST EVALUATION",
        f"Same {len(test)} test images in both conditions; {int(test.label.sum())} malignant.",
        f"Saved thresholds: {thresholds}. No training or threshold selection on the test set.",
    ]
    for row in scores:
        lines.append(f"{row['model']} {row['condition']}: accuracy={row['accuracy']:.2%}, "
                     f"balanced accuracy={row['balanced_accuracy']:.2%}, sensitivity={row['sensitivity']:.2%}; "
                     f"false negatives={row['false_negative']}, false positives={row['false_positive']}.")
    for name in thresholds:
        original, darker = [row for row in scores if row["model"] == name]
        lines.append(f"{name} brightness change (darker minus original, percentage points): " + ", ".join(
            f"{key}={(darker[key] - original[key]) * 100:+.2f}"
            for key in ["accuracy", "balanced_accuracy", "sensitivity"]))
    lines.extend([
        "",
        "ERROR REVIEW AND LIMITATIONS",
        "See *_misclassified.csv for every error, and *_errors_*.png for examples.",
        "Examples are the first four false negatives and false positives, not a representative sample.",
        "The baseline discards fine detail at 32x32; the CNN uses 64x64 and may still confuse similar-looking lesions.",
        "The test set is heavily imbalanced, so accuracy alone can hide missed malignant cases.",
        "Brightness scaling is one artificial robustness check, not evidence of real-world reliability.",
        "Scores use the fixed saved threshold; do not choose a new threshold using these test results.",
        "This school project is not suitable for clinical diagnosis.",
        "The CNN threshold was chosen on validation data; the baseline uses 0.5. These are their saved operating points.",
    ])
    (OUT_DIR / "evaluation_summary.txt").write_text("\n".join(lines) + "\n")
    print(metrics.to_string(index=False))
    print(f"Saved metrics, predictions, figures and summary to {OUT_DIR}/")


if __name__ == "__main__":
    main()
