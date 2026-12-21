# src/prepare_data.py
import os
import glob
import random
import scipy.io as sio
import pandas as pd
from PIL import Image

RAW_DIR = "data/raw"
IMG_DIR = "data/images"
SEED = 42


os.makedirs(IMG_DIR, exist_ok=True)
mat_files = sorted(glob.glob(os.path.join(RAW_DIR, "**", "*.mat"), recursive=True))

records = []

for mat_file in mat_files:

    stem = os.path.splitext(os.path.basename(mat_file))[0]  # e.g., "001_1"
    subject_id, sample_id = stem.split("_")
    img_path = os.path.join(IMG_DIR, f"{stem}.png")

    if not os.path.isfile(img_path):
        mat_file = sio.loadmat(mat_file)
        img_array = mat_file["A"] 
        Image.fromarray(img_array).save(img_path)
        
    records.append({"filepath": img_path, "subject_id": int(subject_id), "sample_id": int(sample_id)})


df = pd.DataFrame(records).sort_values(["subject_id", "sample_id"]).reset_index(drop=True)

#Open-Set Split (Subject-Disjoint)

rng = random.Random(SEED)
subjects = df["subject_id"].unique().tolist()
rng.shuffle(subjects)

train_subjects = set(subjects[:154])
val_subjects = set(subjects[154:187])
test_subjects = set(subjects[187:])

def assign_open_split(subject_id):
    if subject_id in train_subjects:
        return "train"
    elif subject_id in val_subjects:
        return "val"
    return "test"

df_open = df.copy()
df_open["split"] = df_open["subject_id"].apply(assign_open_split)
df_open.to_csv("data/splits_open_set.csv", index=False)

# Closed-Set Split (Random, but every subject has samples in train, val, and test)

df_closed = df.copy()
df_closed["split"] = ""

for subject_id, group in df_closed.groupby("subject_id"):
    indices = group.index.tolist()
    rng.shuffle(indices)
    df_closed.loc[indices[:4], "split"] = "train"
    df_closed.loc[indices[4:5], "split"] = "val"
    df_closed.loc[indices[5:], "split"] = "test"

df_closed.to_csv("data/splits_closed_set.csv", index=False)


# sanity check
assert len(df) == 1320
assert df["subject_id"].nunique() == 220

train_s = set(df_open[df_open["split"] == "train"]["subject_id"])
val_s = set(df_open[df_open["split"] == "val"]["subject_id"])
test_s = set(df_open[df_open["split"] == "test"]["subject_id"])

assert len(train_s & val_s) == 0
assert len(train_s & test_s) == 0
assert len(val_s & test_s) == 0

print("Open-set split:\n", df_open["split"].value_counts())
print("\nClosed-set split:\n", df_closed["split"].value_counts())


# --- 5-Fold Subject-Disjoint Cross-Validation Splits ---
FOLD_DIR = "data/splits_5fold"
os.makedirs(FOLD_DIR, exist_ok=True)

fold_size = len(subjects) // 5  # 220 // 5 = 44 subjects per fold
folds = [subjects[i * fold_size:(i + 1) * fold_size] for i in range(5)]

for k in range(5):
    test_s_k = set(folds[k])
    remaining = [s for i, f in enumerate(folds) if i != k for s in f]

    # Deterministically pick 33 validation subjects (~15%) and 143 train subjects (~65%)
    fold_rng = random.Random(SEED + k)
    fold_rng.shuffle(remaining)
    val_s_k = set(remaining[:33])
    train_s_k = set(remaining[33:])

    assert len(train_s_k & val_s_k) == 0
    assert len(train_s_k & test_s_k) == 0
    assert len(val_s_k & test_s_k) == 0

    df_fold = df.copy()
    df_fold["split"] = df_fold["subject_id"].apply(
        lambda sid: "test" if sid in test_s_k else ("val" if sid in val_s_k else "train")
    )
    out_csv = os.path.join(FOLD_DIR, f"fold_{k}.csv")
    df_fold.to_csv(out_csv, index=False)

print(f"\nSaved 5 subject-disjoint folds to {FOLD_DIR}/")

