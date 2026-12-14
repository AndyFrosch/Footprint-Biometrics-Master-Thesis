# src/dataset.py
import random
import pandas as pd
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms


def get_transforms(is_train: bool = True):
    """Preprocessing matching FootprintNet: 160x160, [0, 1] scaling, online augmentations."""
    if is_train:
        return transforms.Compose([
            transforms.Resize((160, 160)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomVerticalFlip(p=0.5),
            transforms.RandomAffine(degrees=10, translate=(0.05, 0.05)),
            transforms.ToTensor(),  # Scales uint8 [0, 255] -> float [0.0, 1.0]
        ])
    return transforms.Compose([
        transforms.Resize((160, 160)),
        transforms.ToTensor(),
    ])


class FootprintTripletDataset(Dataset):
    """Returns (anchor, positive, negative) image tensors for Triplet Loss training."""

    def __init__(self, csv_path: str, split: str = "train", transform=None):
        df = pd.read_csv(csv_path)
        self.df = df[df["split"] == split].reset_index(drop=True)
        self.transform = transform or get_transforms(is_train=(split == "train"))

        # Group indices by subject_id for fast positive/negative sampling
        self.subject_to_indices = (
            self.df.groupby("subject_id").indices
        )
        self.subjects = list(self.subject_to_indices.keys())

    def __len__(self):
        return len(self.df)

    def _load_image(self, path: str):
        # Convert grayscale to 3-channel RGB for pre-trained CNN backbones
        img = Image.open(path).convert("RGB")
        return self.transform(img)

    def __getitem__(self, idx):
        anchor_row = self.df.iloc[idx]
        anchor_subj = anchor_row["subject_id"]

        # Positive: different image from the same subject
        pos_candidates = [i for i in self.subject_to_indices[anchor_subj] if i != idx]
        pos_idx = random.choice(pos_candidates)

        # Negative: random image from a different subject
        neg_subj = random.choice([s for s in self.subjects if s != anchor_subj])
        neg_idx = random.choice(self.subject_to_indices[neg_subj])

        anchor = self._load_image(anchor_row["filepath"])
        positive = self._load_image(self.df.iloc[pos_idx]["filepath"])
        negative = self._load_image(self.df.iloc[neg_idx]["filepath"])

        return anchor, positive, negative


class FootprintEvalDataset(Dataset):
    """Returns (image, subject_id) for extracting embeddings during validation/testing."""

    def __init__(self, csv_path: str, split: str = "val", transform=None):
        df = pd.read_csv(csv_path)
        self.df = df[df["split"] == split].reset_index(drop=True)
        self.transform = transform or get_transforms(is_train=False)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img = Image.open(row["filepath"]).convert("RGB")
        return self.transform(img), int(row["subject_id"])

if __name__ == "__main__":
    ds = FootprintTripletDataset("data/splits_open_set.csv", split="train")
    a, p, n = ds[0]
    print("Triplet shapes:", a.shape, p.shape, n.shape)
    print("Pixel range:", a.min().item(), "to", a.max().item())
