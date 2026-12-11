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
for path in mat_files:
    stem = os.path.splitext(os.path.basename(path))[0]  # e.g., "001_1"
    subject_id, sample_id = stem.split("_")
    
    mat = sio.loadmat(path)
    img_array = mat["A"]
    
    out_path = os.path.join(IMG_DIR, f"{stem}.png")
    Image.fromarray(img_array).save(out_path)
    
    records.append({
        "filepath": out_path,
        "subject_id": int(subject_id),
        "sample_id": int(sample_id),
    })

df = pd.DataFrame(records).sort_values(["subject_id", "sample_id"]).reset_index(drop=True)
print(f"Extracted {len(df)} images across {df['subject_id'].nunique()} subjects.")

# 1. Open-Set Split (Subject-disjoint: 70% / 15% / 15% -> 154 / 33 / 33 subjects)
rng = random.Random(SEED)
subjects = sorted(df["subject_id"].unique())
rng.shuffle(subjects)

train_subj = set(subjects[:154])
val_subj = set(subjects[154:187])
test_subj = set(subjects[187:])

def assign_open(s):
    if s in train_subj: return "train"
    if s in val_subj: return "val"
    return "test"

df_open = df.copy()
df_open["split"] = df_open["subject_id"].map(assign_open)
df_open.to_csv("data/splits_open_set.csv", index=False)

# 2. Closed-Set Split (Image-level: 4 train / 1 val / 1 test per subject)
df_closed = df.copy()
closed_splits = []
for subj_id, group in df_closed.groupby("subject_id"):
    idxs = list(group.index)
    rng.shuffle(idxs)
    for i, idx in enumerate(idxs):
        if i < 4:
            closed_splits.append((idx, "train"))
        elif i == 4:
            closed_splits.append((idx, "val"))
        else:
            closed_splits.append((idx, "test"))

split_map = dict(closed_splits)
df_closed["split"] = df_closed.index.map(split_map)
df_closed.to_csv("data/splits_closed_set.csv", index=False)

print("\nOpen-set counts:\n", df_open["split"].value_counts().to_dict())
print("Closed-set counts:\n", df_closed["split"].value_counts().to_dict())

