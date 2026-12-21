# src/evaluate.py
import torch
import numpy as np
from sklearn.metrics import roc_curve, auc, average_precision_score, roc_auc_score


def extract_embeddings(model, dataloader, device):
    model.eval()
    all_embeddings = []
    all_labels = []
    with torch.no_grad():
        for images, labels in dataloader:
            images = images.to(device)
            embeddings = model.forward_one(images)
            all_embeddings.append(embeddings.cpu())
            all_labels.append(labels)
    all_embeddings = torch.cat(all_embeddings, dim=0).numpy()
    all_labels = torch.cat(all_labels, dim=0).numpy()
    return all_embeddings, all_labels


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


def compute_metrics(
    embeddings,
    labels,
    fixed_threshold: float = None,
    compute_ci: bool = False,
    seed: int = 42,
):
    # Ensure unit-length vectors for cosine similarity even if model omits L2 norm
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    emb_norm = embeddings / np.clip(norms, 1e-12, None)

    sim_matrix = emb_norm @ emb_norm.T
    label_matrix = (labels[:, None] == labels[None, :]).astype(int)

    triu_idx = np.triu_indices(len(labels), k=1)
    scores = sim_matrix[triu_idx]
    y_true = label_matrix[triu_idx]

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
        "eer_threshold": float(thresholds[eer_idx]),
        "far_at_eer": float(far[eer_idx]),
        "frr_at_eer": float(frr[eer_idx]),
        "far": far,
        "frr": frr,
        "thresholds": thresholds,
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


if __name__ == "__main__":
    from torch.utils.data import DataLoader
    from src.dataset import FootprintEvalDataset
    from src.model import FootprintNet

    device = torch.device(
        "mps" if torch.backends.mps.is_available()
        else "cuda" if torch.cuda.is_available()
        else "cpu"
    )

    test_ds = FootprintEvalDataset("data/splits_open_set.csv", split="test")
    test_loader = DataLoader(test_ds, batch_size=32, shuffle=False)

    print("=== Zero-Shot (Untrained ImageNet Backbone) Baseline on Open-Set Test ===")
    for name in ["efficientnet_b0", "mobilenet_v1", "shufflenet_v2"]:
        torch.manual_seed(42)
        model = FootprintNet(backbone_name=name).to(device)
        embeddings, labels = extract_embeddings(model, test_loader, device)
        res = compute_metrics(embeddings, labels, compute_ci=True)
        print(
            f"{name:16s} | "
            f"EER: {res['eer']*100:.2f}% | "
            f"AUC: {res['auc']:.4f} (95% CI: {res['auc_ci_low']:.4f}-{res['auc_ci_high']:.4f}) | "
            f"AP: {res['ap']:.4f} | "
            f"Th: {res['eer_threshold']:.4f}"
        )
