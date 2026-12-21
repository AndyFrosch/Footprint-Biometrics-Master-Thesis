# plot_results.py
import os
import numpy as np
import torch
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, auc, precision_recall_curve, average_precision_score

from src.dataset import FootprintEvalDataset
from src.model import FootprintNet
from src.evaluate import extract_embeddings

BACKBONES = {
    "efficientnet_b0": ("FootprintNet-EfficientNet-B0", "#1f77b4"),
    "mobilenet_v1": ("FootprintNet-MobileNetV1", "#ff7f0e"),
    "shufflenet_v2": ("FootprintNet-ShuffleNetV2", "#2ca02c"),
}
N_FOLDS = 5
OUT_DIR = "figures"


def get_device():
    return torch.device(
        "mps" if torch.backends.mps.is_available()
        else "cuda" if torch.cuda.is_available()
        else "cpu"
    )


def collect_5fold_scores(backbone_name: str, device):
    """Extract unseen test embeddings per fold and pool within-fold pairwise scores."""
    all_scores, all_labels = [], []
    fold_eers = []
    fold0_embs, fold0_labels = None, None

    for fold in range(N_FOLDS):
        csv_path = f"data/splits_5fold/fold_{fold}.csv"
        ckpt_path = f"checkpoints/{backbone_name}_fold{fold}_best.pth"

        test_ds = FootprintEvalDataset(csv_path, split="test")
        test_loader = DataLoader(test_ds, batch_size=32, shuffle=False)

        model = FootprintNet(backbone_name=backbone_name).to(device)
        model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True))

        embs, labels = extract_embeddings(model, test_loader, device)
        norms = np.linalg.norm(embs, axis=1, keepdims=True)
        embs = embs / np.clip(norms, 1e-12, None)

        if fold == 0:
            fold0_embs, fold0_labels = embs, labels

        sim_matrix = embs @ embs.T
        label_matrix = (labels[:, None] == labels[None, :]).astype(int)
        triu_idx = np.triu_indices(len(labels), k=1)

        scores = sim_matrix[triu_idx]
        y_true = label_matrix[triu_idx]

        # Per-fold EER for reporting mean ± std in legends
        far, tar, _ = roc_curve(y_true, scores)
        frr = 1.0 - tar
        eer_idx = np.nanargmin(np.abs(frr - far))
        fold_eers.append((far[eer_idx] + frr[eer_idx]) / 2.0)

        all_scores.append(scores)
        all_labels.append(y_true)

    return {
        "scores": np.concatenate(all_scores),
        "y_true": np.concatenate(all_labels),
        "mean_eer": float(np.mean(fold_eers)),
        "std_eer": float(np.std(fold_eers, ddof=1)),
        "fold0_embs": fold0_embs,
        "fold0_labels": fold0_labels,
    }


def plot_roc(data_by_model):
    fig, ax = plt.subplots(figsize=(7, 5.5))
    for key, (label, color) in BACKBONES.items():
        y_true = data_by_model[key]["y_true"]
        scores = data_by_model[key]["scores"]
        fpr, tpr, _ = roc_curve(y_true, scores)
        roc_auc = auc(fpr, tpr)
        mean_eer = data_by_model[key]["mean_eer"] * 100
        ax.plot(
            fpr, tpr, color=color, lw=2,
            label=f"{label} (AUC={roc_auc:.4f}, EER={mean_eer:.2f}%)"
        )

    ax.plot([0, 1], [0, 1], "k--", lw=1, alpha=0.6, label="Random Classifier")
    ax.set_xlim(-0.01, 1.0)
    ax.set_ylim(0.0, 1.02)
    ax.set_xlabel("False Positive Rate (FAR)")
    ax.set_ylabel("True Positive Rate (TAR)")
    ax.set_title("ROC Curves — 5-Fold Subject-Disjoint Unseen Test")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="lower right", fontsize=9)

    # Inset zoom into top-left corner so subtle differences between models are visible
    ax_ins = ax.inset_axes([0.38, 0.25, 0.52, 0.45])
    for key, (_, color) in BACKBONES.items():
        fpr, tpr, _ = roc_curve(data_by_model[key]["y_true"], data_by_model[key]["scores"])
        ax_ins.plot(fpr, tpr, color=color, lw=1.8)
    ax_ins.set_xlim(0.0, 0.08)
    ax_ins.set_ylim(0.92, 1.002)
    ax_ins.set_title("Zoomed (FAR ≤ 8%)", fontsize=8)
    ax_ins.grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "fig_roc_curves.png"), dpi=300)
    plt.close(fig)


def plot_pr(data_by_model):
    fig, ax = plt.subplots(figsize=(7, 5.5))
    for key, (label, color) in BACKBONES.items():
        y_true = data_by_model[key]["y_true"]
        scores = data_by_model[key]["scores"]
        precision, recall, _ = precision_recall_curve(y_true, scores)
        ap = average_precision_score(y_true, scores)
        ax.plot(recall, precision, color=color, lw=2, label=f"{label} (AP={ap:.4f})")

    ax.set_xlim(0.0, 1.01)
    ax.set_ylim(0.0, 1.02)
    ax.set_xlabel("Recall (TPR)")
    ax.set_ylabel("Precision")
    ax.set_title("Precision-Recall Curves — 5-Fold Subject-Disjoint Unseen Test")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="lower left", fontsize=9)

    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "fig_pr_curves.png"), dpi=300)
    plt.close(fig)


def plot_threshold_sweeps(data_by_model):
    thresholds = np.linspace(0.35, 1.00, 131)
    fig, axes = plt.subplots(2, 2, figsize=(11, 8.5), sharex=True)
    panels = [
        (axes[0, 0], "tnr", "True Negative Rate (TNR)"),
        (axes[0, 1], "tpr", "True Positive Rate (TPR)"),
        (axes[1, 0], "fpr", "False Positive Rate (FAR)"),
        (axes[1, 1], "fnr", "False Negative Rate (FRR)"),
    ]

    for key, (label, color) in BACKBONES.items():
        y_true = data_by_model[key]["y_true"]
        scores = data_by_model[key]["scores"]
        pos = scores[y_true == 1]
        neg = scores[y_true == 0]

        tpr = np.array([(pos >= th).mean() for th in thresholds])
        fnr = 1.0 - tpr
        fpr = np.array([(neg >= th).mean() for th in thresholds])
        tnr = 1.0 - fpr
        curves = {"tnr": tnr, "tpr": tpr, "fpr": fpr, "fnr": fnr}

        for ax, metric_key, _ in panels:
            ax.plot(thresholds, curves[metric_key], color=color, lw=2, label=label)

    for ax, _, title in panels:
        ax.axvline(0.65, color="crimson", linestyle="--", lw=1.2, alpha=0.8, label="Paper cutoff (0.65)")
        ax.axvspan(0.35, 0.65, color="gray", alpha=0.08)
        ax.set_title(title)
        ax.set_ylabel("Rate")
        ax.set_ylim(-0.02, 1.03)
        ax.grid(True, alpha=0.3)

    axes[1, 0].set_xlabel("Cosine Similarity Threshold")
    axes[1, 1].set_xlabel("Cosine Similarity Threshold")
    axes[0, 0].legend(loc="lower right", fontsize=8)

    fig.suptitle("Verification Rates Across Thresholds (Shaded = Paper's 0.35–0.65 Window)", fontsize=12)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "fig_threshold_sweeps.png"), dpi=300)
    plt.close(fig)


def plot_similarity_histograms(data_by_model):
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2), sharey=True)
    for ax, (key, (label, _)) in zip(axes, BACKBONES.items()):
        y_true = data_by_model[key]["y_true"]
        scores = data_by_model[key]["scores"]
        pos = scores[y_true == 1]
        neg = scores[y_true == 0]

        fpr, tpr, ths = roc_curve(y_true, scores)
        eer_idx = np.nanargmin(np.abs((1.0 - tpr) - fpr))
        eer_th = ths[eer_idx]

        ax.hist(neg, bins=60, density=True, alpha=0.55, color="#d62728", label="Impostor pairs")
        ax.hist(pos, bins=60, density=True, alpha=0.60, color="#1f77b4", label="Genuine pairs")
        ax.axvline(eer_th, color="black", linestyle="--", lw=1.5, label=f"EER Th = {eer_th:.3f}")
        ax.axvline(0.65, color="gray", linestyle=":", lw=1.2, label="Paper max Th (0.65)")
        ax.set_title(label, fontsize=10)
        ax.set_xlabel("Cosine Similarity")
        ax.set_xlim(-0.2, 1.02)
        ax.grid(True, alpha=0.25)
        ax.legend(loc="upper left", fontsize=8)

    axes[0].set_ylabel("Probability Density")
    fig.suptitle("Genuine vs. Impostor Cosine Similarity Distributions (5-Fold Pooled)", fontsize=12)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "fig_similarity_histograms.png"), dpi=300)
    plt.close(fig)


def plot_umap_3d(data_by_model):
    try:
        import umap
    except ImportError:
        print("\n[Skipped 3D UMAP] Install umap-learn first: pip install umap-learn")
        return

    # Select 10 unseen subjects deterministically from Fold 0
    ref_labels = data_by_model["efficientnet_b0"]["fold0_labels"]
    unique_subjs = np.unique(ref_labels)
    rng = np.random.default_rng(42)
    chosen_subjs = np.sort(rng.choice(unique_subjs, size=10, replace=False))
    cmap = plt.get_cmap("tab10")

    for key, (label, _) in BACKBONES.items():
        embs = data_by_model[key]["fold0_embs"]
        labels = data_by_model[key]["fold0_labels"]
        mask = np.isin(labels, chosen_subjs)
        sub_embs = embs[mask]
        sub_labels = labels[mask]

        reducer = umap.UMAP(
            n_components=3,
            metric="cosine",
            n_neighbors=10,
            min_dist=0.1,
            random_state=42,
        )
        proj = reducer.fit_transform(sub_embs)

        fig = plt.figure(figsize=(7.5, 6.5))
        ax = fig.add_subplot(111, projection="3d")
        for idx, subj in enumerate(chosen_subjs):
            pts = proj[sub_labels == subj]
            ax.scatter(
                pts[:, 0], pts[:, 1], pts[:, 2],
                color=cmap(idx), s=55, alpha=0.9, label=f"Subject {subj:03d}"
            )

        ax.set_title(f"3D UMAP Embedding Space — {label}\n(10 Unseen Test Subjects, Fold 0)")
        ax.set_xlabel("UMAP-1")
        ax.set_ylabel("UMAP-2")
        ax.set_zlabel("UMAP-3")
        ax.legend(bbox_to_anchor=(1.05, 1), loc="upper left", fontsize=8)
        fig.tight_layout()
        fig.savefig(os.path.join(OUT_DIR, f"fig_umap_3d_{key}.png"), dpi=300, bbox_inches="tight")
        plt.close(fig)


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    device = get_device()
    print(f"Generating evaluation plots on {device}...")

    data_by_model = {}
    for key in BACKBONES:
        print(f"  Collecting 5-fold unseen test scores for {key}...")
        data_by_model[key] = collect_5fold_scores(key, device)

    plot_roc(data_by_model)
    plot_pr(data_by_model)
    plot_threshold_sweeps(data_by_model)
    plot_similarity_histograms(data_by_model)
    plot_umap_3d(data_by_model)

    print(f"\nSaved all figures to {OUT_DIR}/")


if __name__ == "__main__":
    main()
