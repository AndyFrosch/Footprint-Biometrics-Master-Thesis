# train_closed_set.py
import os
import argparse
import random
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from sklearn.metrics import roc_curve, auc, average_precision_score, roc_auc_score

from src.dataset import FootprintTripletDataset, FootprintEvalDataset
from src.model import FootprintNet, SquaredTripletLoss
from src.evaluate import extract_embeddings

ALL_BACKBONES = ["efficientnet_b0", "mobilenet_v1", "shufflenet_v2"]


def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _l2_normalize(x: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    return x / np.clip(norms, 1e-12, None)


def bootstrap_auc_ci(y_true, scores, n_bootstraps: int = 1000, seed: int = 42):
    pos_scores = scores[y_true == 1]
    neg_scores = scores[y_true == 0]
    n_pos, n_neg = len(pos_scores), len(neg_scores)
    y_boot = np.concatenate([np.ones(n_pos, dtype=int), np.zeros(n_neg, dtype=int)])

    rng = np.random.default_rng(seed)
    boot_aucs = np.empty(n_bootstraps, dtype=np.float64)
    for i in range(n_bootstraps):
        p = rng.choice(pos_scores, size=n_pos, replace=True)
        n = rng.choice(neg_scores, size=n_neg, replace=True)
        boot_aucs[i] = roc_auc_score(y_boot, np.concatenate([p, n]))

    ci_low, ci_high = np.percentile(boot_aucs, [2.5, 97.5])
    return float(ci_low), float(ci_high)


def compute_gallery_probe_metrics(
    gallery_embs: np.ndarray,
    gallery_labels: np.ndarray,
    probe_embs: np.ndarray,
    probe_labels: np.ndarray,
    fixed_threshold: float = None,
    compute_ci: bool = False,
    seed: int = 42,
):
    """
    Closed-set evaluation (gallery = enrolled train images, probe = val or test images).
    Computes 1:1 verification metrics (EER, AUC, AP, FAR/FRR) across all probe-vs-gallery pairs
    and 1:N Rank-1 identification accuracy.
    """
    g_norm = _l2_normalize(gallery_embs)
    p_norm = _l2_normalize(probe_embs)

    sim_matrix = p_norm @ g_norm.T  # shape: (N_probe, N_gallery)
    label_matrix = (probe_labels[:, None] == gallery_labels[None, :]).astype(int)

    # 1:N Rank-1 identification (nearest enrolled template)
    nn_idx = np.argmax(sim_matrix, axis=1)
    rank1_acc = float(np.mean(gallery_labels[nn_idx] == probe_labels))

    # 1:1 Verification across all probe-gallery pairs
    scores = sim_matrix.ravel()
    y_true = label_matrix.ravel()

    far, tar, thresholds = roc_curve(y_true, scores)
    roc_auc = auc(far, tar)
    ap = average_precision_score(y_true, scores)
    frr = 1.0 - tar

    eer_idx = np.nanargmin(np.abs(frr - far))
    eer = (far[eer_idx] + frr[eer_idx]) / 2.0

    results = {
        "eer": float(eer),
        "auc": float(roc_auc),
        "ap": float(ap),
        "rank1_acc": rank1_acc,
        "eer_threshold": float(thresholds[eer_idx]),
        "far_at_eer": float(far[eer_idx]),
        "frr_at_eer": float(frr[eer_idx]),
    }

    if fixed_threshold is not None:
        results["val_threshold"] = float(fixed_threshold)
        results["far_at_val_th"] = float(np.mean(scores[y_true == 0] >= fixed_threshold))
        results["frr_at_val_th"] = float(np.mean(scores[y_true == 1] < fixed_threshold))

    if compute_ci:
        ci_low, ci_high = bootstrap_auc_ci(y_true, scores, seed=seed)
        results["auc_ci_low"] = ci_low
        results["auc_ci_high"] = ci_high

    return results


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


def train_closed_set(
    backbone_name: str = "efficientnet_b0",
    csv_path: str = "data/splits_closed_set.csv",
    batch_size: int = 16,
    epochs: int = 50,
    lr: float = 1e-3,
    margin: float = 0.2,
    patience: int = 10,
    seed: int = 42,
):
    set_seed(seed)

    device = torch.device(
        "mps" if torch.backends.mps.is_available()
        else "cuda" if torch.cuda.is_available()
        else "cpu"
    )
    print(f"\n{'=' * 60}")
    print(f"Closed-Set Training: {backbone_name} on {device} | CSV: {csv_path}")
    print(f"{'=' * 60}")

    # Datasets: train (triplets), gallery (clean unaugmented train images), val & test probes
    train_ds = FootprintTripletDataset(csv_path, split="train")
    gallery_ds = FootprintEvalDataset(csv_path, split="train")
    val_ds = FootprintEvalDataset(csv_path, split="val")
    test_ds = FootprintEvalDataset(csv_path, split="test")

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    gallery_loader = DataLoader(gallery_ds, batch_size=32, shuffle=False)
    val_loader = DataLoader(val_ds, batch_size=32, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=32, shuffle=False)

    model = FootprintNet(backbone_name=backbone_name).to(device)
    criterion = SquaredTripletLoss(margin=margin)
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=lr,
        betas=(0.9, 0.999),
        weight_decay=0.0,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    os.makedirs("checkpoints", exist_ok=True)
    ckpt_path = f"checkpoints/{backbone_name}_closed_set_best.pth"
    best_eer = float("inf")
    best_val_threshold = 0.0
    epochs_no_improve = 0

    for epoch in range(1, epochs + 1):
        train_loss = train_one_epoch(model, train_loader, criterion, optimizer, device)
        scheduler.step()

        gal_embs, gal_labels = extract_embeddings(model, gallery_loader, device)
        val_embs, val_labels = extract_embeddings(model, val_loader, device)
        val_metrics = compute_gallery_probe_metrics(gal_embs, gal_labels, val_embs, val_labels)

        val_eer = val_metrics["eer"]
        val_auc = val_metrics["auc"]
        val_r1 = val_metrics["rank1_acc"]
        current_lr = scheduler.get_last_lr()[0]

        print(
            f"Epoch {epoch:02d}/{epochs} | "
            f"Loss: {train_loss:.4f} | "
            f"Val EER: {val_eer * 100:.2f}% | "
            f"Val AUC: {val_auc:.4f} | "
            f"Val Rank-1: {val_r1 * 100:.2f}% | "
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

    # Final evaluation: test probes matched against enrolled train gallery
    print("\nEvaluating best closed-set checkpoint (Test Probes vs. Train Gallery)...")
    model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True))
    gal_embs, gal_labels = extract_embeddings(model, gallery_loader, device)
    test_embs, test_labels = extract_embeddings(model, test_loader, device)

    test_metrics = compute_gallery_probe_metrics(
        gal_embs,
        gal_labels,
        test_embs,
        test_labels,
        fixed_threshold=best_val_threshold,
        compute_ci=True,
        seed=seed,
    )
    model_size_mb = os.path.getsize(ckpt_path) / (1024 ** 2)
    test_metrics["backbone"] = backbone_name
    test_metrics["model_size_mb"] = float(model_size_mb)
    test_metrics["best_val_eer"] = float(best_eer)

    print(f"Model Size: {model_size_mb:.2f} MB")
    print(f"Test Rank-1 Acc: {test_metrics['rank1_acc'] * 100:.2f}%")
    print(f"Test EER: {test_metrics['eer'] * 100:.2f}% (Test Th: {test_metrics['eer_threshold']:.4f})")
    print(
        f"Test AUC: {test_metrics['auc']:.4f} "
        f"(95% CI: {test_metrics['auc_ci_low']:.4f}-{test_metrics['auc_ci_high']:.4f})"
    )
    print(f"Test AP:  {test_metrics['ap']:.4f}")
    print(
        f"Test FAR/FRR @ Val Th ({best_val_threshold:.4f}): "
        f"{test_metrics['far_at_val_th'] * 100:.2f}% / {test_metrics['frr_at_val_th'] * 100:.2f}%"
    )

    return test_metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--backbone",
        type=str,
        default="all",
        choices=ALL_BACKBONES + ["all"],
        help="Backbone to train, or 'all' to run all three backbones.",
    )
    parser.add_argument("--csv", type=str, default="data/splits_closed_set.csv")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--margin", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    backbones = ALL_BACKBONES if args.backbone == "all" else [args.backbone]
    rows = []

    for b in backbones:
        m = train_closed_set(
            backbone_name=b,
            csv_path=args.csv,
            epochs=args.epochs,
            margin=args.margin,
            seed=args.seed,
        )
        rows.append({
            "backbone": b,
            "test_rank1_pct": m["rank1_acc"] * 100,
            "test_eer_pct": m["eer"] * 100,
            "test_auc": m["auc"],
            "test_auc_ci_low": m["auc_ci_low"],
            "test_auc_ci_high": m["auc_ci_high"],
            "test_ap": m["ap"],
            "test_eer_th": m["eer_threshold"],
            "val_th": m["val_threshold"],
            "test_far_at_val_th_pct": m["far_at_val_th"] * 100,
            "test_frr_at_val_th_pct": m["frr_at_val_th"] * 100,
            "model_size_mb": m["model_size_mb"],
        })

    df_out = pd.DataFrame(rows)
    df_out.to_csv("results_closed_set.csv", index=False)

    print("\n" + "=" * 60)
    print("CLOSED-SET SUMMARY (Test Probes vs. Enrolled Train Gallery)")
    print("=" * 60)
    for _, r in df_out.iterrows():
        print(
            f"{r['backbone']:16s} | "
            f"Rank-1: {r['test_rank1_pct']:.2f}% | "
            f"EER: {r['test_eer_pct']:.2f}% | "
            f"AUC: {r['test_auc']:.4f} | "
            f"AP: {r['test_ap']:.4f} | "
            f"Val-Th FAR/FRR: {r['test_far_at_val_th_pct']:.2f}% / {r['test_frr_at_val_th_pct']:.2f}%"
        )
