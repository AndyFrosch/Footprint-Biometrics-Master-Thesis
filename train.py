import os
import argparse
import random
import numpy as np
import torch
from torch.utils.data import DataLoader

from src.dataset import FootprintTripletDataset, FootprintEvalDataset
from src.model import FootprintNet, SquaredTripletLoss
from src.evaluate import extract_embeddings, compute_metrics


def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def train_one_epoch(model, dataloader, criterion, optimizer, device):
    model.train()
    running_loss = 0.0

    for anchor, positive, negative in dataloader:
        anchor = anchor.to(device)
        positive = positive.to(device)
        negative = negative.to(device)

        optimizer.zero_grad()
        emb_a, emb_p, emb_n = model(anchor, positive, negative)
        loss = criterion(emb_a, emb_p, emb_n)
        loss.backward()
        optimizer.step()

        running_loss += loss.item()

    return running_loss / len(dataloader)


def main(
    backbone_name: str = "efficientnet_b0",
    csv_path: str = "data/splits_open_set.csv",
    batch_size: int = 16,      # 16 triplets = 48 images per batch (paper: 16x3)
    epochs: int = 50,
    lr: float = 1e-3,          # Paper: initial LR 1e-3
    margin: float = 0.2,
    patience: int = 10,        # Early stopping patience on val EER
    seed: int = 42,
    ckpt_name: str = None,
):
    set_seed(seed)

    device = torch.device(
        "mps" if torch.backends.mps.is_available()
        else "cuda" if torch.cuda.is_available()
        else "cpu"
    )
    print(f"Training {backbone_name} on {device} | CSV: {csv_path}")

    # 1. Datasets & DataLoaders
    train_ds = FootprintTripletDataset(csv_path, split="train")
    val_ds = FootprintEvalDataset(csv_path, split="val")
    test_ds = FootprintEvalDataset(csv_path, split="test")

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=32, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=32, shuffle=False)

    # 2. Model, Loss, Optimizer, Cosine LR Scheduler
    model = FootprintNet(backbone_name=backbone_name).to(device)
    criterion = SquaredTripletLoss(margin=margin)
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=lr,
        betas=(0.9, 0.999),
        weight_decay=0.0,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    # 3. Training & Validation Loop with Early Stopping
    os.makedirs("checkpoints", exist_ok=True)
    ckpt_path = f"checkpoints/{ckpt_name or backbone_name}_best.pth"
    best_eer = float("inf")
    best_val_threshold = 0.0
    epochs_no_improve = 0

    for epoch in range(1, epochs + 1):
        train_loss = train_one_epoch(model, train_loader, criterion, optimizer, device)
        scheduler.step()

        val_embs, val_labels = extract_embeddings(model, val_loader, device)
        val_metrics = compute_metrics(val_embs, val_labels)
        val_eer = val_metrics["eer"]
        val_auc = val_metrics["auc"]
        current_lr = scheduler.get_last_lr()[0]

        print(
            f"Epoch {epoch:02d}/{epochs} | "
            f"Loss: {train_loss:.4f} | "
            f"Val EER: {val_eer * 100:.2f}% | "
            f"Val AUC: {val_auc:.4f} | "
            f"LR: {current_lr:.6f}"
        )

        if val_eer < best_eer:
            best_eer = val_eer
            best_val_threshold = val_metrics["eer_threshold"]
            epochs_no_improve = 0
            torch.save(model.state_dict(), ckpt_path)
            print(f"  -> Saved new best model ({best_eer * 100:.2f}% EER, Th={best_val_threshold:.4f})")
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= patience:
                print(f"Early stopping triggered at epoch {epoch}.")
                break

    # 4. Final Evaluation on Unseen Test Split
    print("\nEvaluating best checkpoint on test split...")
    model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True))
    test_embs, test_labels = extract_embeddings(model, test_loader, device)
    test_metrics = compute_metrics(
        test_embs,
        test_labels,
        fixed_threshold=best_val_threshold,
        compute_ci=True,
        seed=seed,
    )
    model_size_mb = os.path.getsize(ckpt_path) / (1024 ** 2)
    test_metrics["model_size_mb"] = float(model_size_mb)
    test_metrics["best_val_eer"] = float(best_eer)

    print(f"Model Size: {model_size_mb:.2f} MB")
    print(f"Test EER: {test_metrics['eer'] * 100:.2f}% (Test Th: {test_metrics['eer_threshold']:.4f})")
    print(
        f"Test AUC: {test_metrics['auc']:.4f} "
        f"(95% CI: {test_metrics['auc_ci_low']:.4f}-{test_metrics['auc_ci_high']:.4f})"
    )
    print(f"Test AP:  {test_metrics['ap']:.4f}")
    print(f"Test FAR/FRR @ Test EER Th: {test_metrics['far_at_eer']*100:.2f}% / {test_metrics['frr_at_eer']*100:.2f}%")
    print(
        f"Test FAR/FRR @ Val Th ({best_val_threshold:.4f}): "
        f"{test_metrics['far_at_val_th']*100:.2f}% / {test_metrics['frr_at_val_th']*100:.2f}%"
    )

    return test_metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--backbone", type=str, default="efficientnet_b0")
    parser.add_argument("--csv", type=str, default="data/splits_open_set.csv")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--margin", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--ckpt-name", type=str, default=None)
    args = parser.parse_args()

    main(
        backbone_name=args.backbone,
        csv_path=args.csv,
        epochs=args.epochs,
        margin=args.margin,
        seed=args.seed,
        ckpt_name=args.ckpt_name,
    )
