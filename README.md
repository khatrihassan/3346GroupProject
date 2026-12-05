# 3346GroupProject

## 1. Dataset and Preprocessing - Katya

- [ ] Download the ISIC 2024 dataset and check image labels
- [ ] Check the number of benign and malignant images
- [ ] Create a 60/16/20 patient-separated train, validation and test split
- [ ] Use all malignant training images and up to 5,000 benign training images
- [ ] Resize and normalize images

The preprocessing code is in the repo, but the data is too large to upload.
To run it locally:

1. Download the two files under **Training Data** for the full SLICE-3D dataset from the [ISIC 2024 dataset page](https://challenge.isic-archive.com/data/#2024).
2. Unzip the large folder into `data/ISIC_2024_Training_Input/`, copy its `metadata.csv` into `data/`, and place `ISIC_2024_Training_Supplement.csv` in `data/` too.

## 2. Baseline Model - Annas

- [x] Flatten images into pixel arrays
- [x] Implement and train logistic regression
- [x] Evaluate the model on validation data
- [x] Save baseline results for comparison

## 3. CNN Model - Nathan

- [x] Implement a CNN with two convolutional layers using PyTorch
- [x] Handle class imbalance (weighted loss plus flip/rotation augmentation)
- [x] Train the model and track training and validation loss
- [x] Choose a classification threshold using validation data
- [x] Save the trained model

### CNN Results (validation set)

Run: `python src/cnn.py` (CPU, seed 42). Full numbers are in `results/cnn_metrics.json`
and the loss/AUC plot is `results/cnn_loss_curve.png`. The trained model is `models/cnn.pt`;
load it with `load_cnn()` from `src/cnn.py` (no retraining needed).

| Metric | Value |
|---|---|
| Validation images | 63,368 (58 malignant) |
| Training images | 5,253 (5,000 benign + all 253 malignant, same sample as the baseline) |
| Validation ROC AUC | 0.842 |
| Chosen threshold | 0.41 (maximizes validation balanced accuracy) |
| Sensitivity (malignant caught) | 82.8% (48 of 58) |
| Balanced accuracy | 77.9% |
| Accuracy | 73.1% |
| Confusion matrix (rows true, cols predicted) | benign: 46,264 / 17,046; malignant: 10 / 48 |
| Best epoch | 5 of 10 (early stopping, patience 5) |

Notes for the report:
- **False alarms:** the model flags about 27% of benign lesions (17,046 of 63,310) as malignant.
  This is the trade-off for catching about 83% of malignant lesions; the output is a screening
  score, not a diagnosis.
- **Validation loss is below training loss** because malignant errors are weighted about 20x.
  Training data is about 5% malignant but validation is only 0.09%, so the weighted errors make
  up a much larger share of the training loss. This is expected, not a bug.
- **Small malignant count:** with only 58 malignant validation images, each one moves
  sensitivity by about 1.7 percentage points, so treat these numbers as approximate.
- These are **validation** results. The final baseline vs CNN comparison, including the 20%
  darker test, should be run once on the test set (Section 4).

## 4. Testing and Evaluation - Annas

- [ ] Evaluate both models on the same test set (baseline ready; CNN pending)
- [x] Calculate baseline accuracy, balanced accuracy and sensitivity
- [ ] Create confusion matrices and compare model performance (baseline matrices ready; CNN pending)
- [x] Repeat baseline testing with a 20% reduction in image brightness
- [x] Review baseline mistakes and model limitations

## 5. Final Notebook

- [ ] Put the models and results into a Jupyter notebook
- [ ] Allow an image to be passed into the trained model
- [ ] Display the prediction and model score with a medical disclaimer
- [ ] Create README.md and requirements.txt
- [ ] Make sure everything runs without errors

## 6. Final Report - Hassan

- [ ] Write the problem, motivation and background
- [ ] Explain the dataset, baseline and CNN approach
- [ ] Include results, graphs and model comparisons
- [ ] Discuss limitations and future improvements
- [ ] Complete the reproducibility appendix and group contributions

## 7. Submission - Hassan

- [ ] Record the demonstration video
- [ ] Review the report as a group
- [ ] Make sure all code is pushed to GitHub
- [ ] Submit all required files on Brightspace

## How to Run

Use Python 3.9–3.12. From the project folder, run:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python src/main.py
python src/baseline.py
python src/evaluate.py
python src/cnn.py
```

This creates the splits, trains the baseline, and saves the model in `models/`
and validation results in `results/`. Test metrics, confusion matrices, and mistake
examples are saved in `results/evaluation/`. `src/cnn.py` trains the CNN on the
same training sample as the baseline, picks its threshold on validation data, and
saves `models/cnn.pt` plus the loss curve, history, metrics and validation
predictions in `results/`. CNN test evaluation is pending.

## Target Dates

- Nov 26: Dataset ready
- Nov 27: Baseline completed
- Nov 29: CNN completed
- Dec 1: Testing completed
- Dec 3: Notebook completed
- Dec 5: Report completed
- Dec 7: Final submission
