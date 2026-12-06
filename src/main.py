import pandas as pd
import numpy as np
import os
from pathlib import Path
from sklearn.model_selection import StratifiedGroupKFold

labels = pd.read_csv("data/ISIC_2024_Training_Supplement.csv", usecols=["isic_id", "iddx_1", "lesion_id"])
metadata_path = Path("data/metadata.csv")
if not metadata_path.exists():
    metadata_path = Path("data/ISIC_2024_Training_Input/metadata.csv")
meta = pd.read_csv(metadata_path)

#joining the two files so that all the metadata is on one dataframe
df = meta.merge(labels, on="isic_id", how="left", validate="one_to_one")
print(len(meta), len(labels), len(df))

print(df["iddx_1"].value_counts(dropna=False)) #checking for unmatched rows
print(df["patient_id"].nunique(), "patients")

#removes cases labelled Indeterminate to reduce noise
df = df[df["iddx_1"].isin(["Benign", "Malignant"])].copy()
df["label"] = (df["iddx_1"] == "Malignant").astype(int)
print(df["label"].sum(), "malignant of", len(df))

#instead of traditional train/validation/test split, do stratification so that each fold has roughly the same amount of malignant scans
#since there are so few malignant cases
#outer split
outer = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
trainval_idx, test_idx = next(outer.split(
    np.zeros(len(df)), df["label"].to_numpy(), df["patient_id"].to_numpy()
))
trainval = df.iloc[trainval_idx].reset_index(drop=True)
test = df.iloc[test_idx].reset_index(drop=True)

#inner split
inner = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
train_idx, val_idx = next(inner.split(
    np.zeros(len(trainval)), trainval["label"].to_numpy(), trainval["patient_id"].to_numpy()
))
train = trainval.iloc[train_idx].reset_index(drop=True)
val = trainval.iloc[val_idx].reset_index(drop=True)

for name, part in [("train", train), ("val", val), ("test", test)]:
    print(name, len(part), "images,",
          part["label"].sum(), "malignant,",
          part["patient_id"].nunique(), "patients,",
          part.loc[part["label"] == 1, "patient_id"].nunique(), "patients with a malignant image")

#keeping records of the exact splits within the files
os.makedirs("splits", exist_ok=True)
for name, part in [("train", train), ("val", val), ("test", test)]:
    part[["isic_id", "patient_id", "label"]].to_csv(f"splits/{name}.csv", index=False)
