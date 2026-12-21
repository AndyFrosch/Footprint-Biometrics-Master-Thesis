# plot_closed_set.py
import os
import argparse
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


def get_device():
    return torch.device(
        "mps" if torch.backends.mps.is_available()
        else "cuda" if torch.cuda.is_available()
        else "cpu"
    )


def _l2_normalize(x: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    return x / np.clip(norms, 1e-12, None)


def collect_closed_set_scores(backbone_name: str, csv_path: str, device):
    """Extract enrolled train gallery and test probe embeddings and compute pairwise scores."""
    ckpt_path = f"checkpoints/{backbone_name}_closed_set_best.pth"
    if not os.path.isfile(ckpt_path):
        print(f"  [Warning] Checkpoint not found, skipping: {ckpt_path}")
        return None

    gallery_ds = FootprintEvalDataset(csv_path, split="train")
    test_ds = FootprintEvalDataset(csv_path, split="test")

    gallery_loader = DataLoader(gallery_ds, batch_size=32, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=32, shuffle=False)

    model = FootprintNet(backbone_name=backbone_name).to(device)
    model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True))

    gal_embs, gal_labels = extract_embeddings(model, gallery_loader, device)
    test_embs, test_labels = extract_embeddings(model, test_loader, device)

    gal_embs = _l2_normalize(gal_embs)
    test_embs = _l2_normalize(test_embs)

    sim_matrix = test_embs @ gal_embs.T  # (N_test, N_gallery)
    label_matrix = (test_labels[:, None] == gal_labels[None, :]).astype(int)

    nn_idx = np.argmax(sim_matrix, axis=1)
    rank1_acc = float(np.mean(gal_labels[nn_idx] == test_labels))

    scores = sim_matrix.ravel()
    y_true = label_matrix.ravel()

    far, tar, _ = roc_curve(y_true, scores)
    frr = 1.0 - tar
    eer_idx = np.nanargmin(np.abs(frr - far))
    eer = float((far[eer_idx] + frr[eer_idx]) / 2.0)

    return {
        "scores": scores,
        "y_true": y_true,
        "eer": eer,
        "rank1_acc": rank1_acc,
        "gal_embs": gal_embs,
        "gal_labels": gal_labels,
        "test_embs": test_embs,
        "test_labels": test_labels,
    }


def plot_roc(data_by_model, out_dir: str):
    fig, ax = plt.subplots(figsize=(7, 5.5))
    for key, d in data_by_model.items():
        label, color = BACKBONES[key]
        fpr, tpr, _ = roc_curve(d["y_true"], d["scores"])
        roc_auc = auc(fpr, tpr)
        ax.plot(
            fpr, tpr, color=color, lw=2,
            label=f"{label} (AUC={roc_auc:.4f}, EER={d['eer']*100:.2f}%, R1={d['rank1_acc']*100:.1f}%)"
        )

    ax.plot([0, 1], [0, 1], "k--", lw=1, alpha=0.6, label="Random Classifier")
    ax.set_xlim(-0.01, 1.0)
    ax.set_ylim(0.0, 1.02)
    ax.set_xlabel("False Positive Rate (FAR)")
    ax.set_ylabel("True Positive Rate (TAR)")
    ax.set_title("ROC Curves — Closed-Set (Test Probes vs. Enrolled Train Gallery)")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="lower right", fontsize=8.5)

    ax_ins = ax.inset_axes([0.38, 0.28, 0.52, 0.42])
    for key, d in data_by_model.items():
        _, color = BACKBONES[key]
        fpr, tpr, _ = roc_curve(d["y_true"], d["scores"])
        ax_ins.plot(fpr, tpr, color=color, lw=1.8)
    ax_ins.set_xlim(0.0, 0.05)
    ax_ins.set_ylim(0.95, 1.002)
    ax_ins.set_title("Zoomed (FAR <= 5%)", fontsize=8)
    ax_ins.grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "fig_closed_roc_curves.png"), dpi=300)
    plt.close(fig)


def plot_pr(data_by_model, out_dir: str):
    fig, ax = plt.subplots(figsize=(7, 5.5))
    for key, d in data_by_model.items():
        label, color = BACKBONES[key]
        precision, recall, _ = precision_recall_curve(d["y_true"], d["scores"])
        ap = average_precision_score(d["y_true"], d["scores"])
        ax.plot(recall, precision, color=color, lw=2, label=f"{label} (AP={ap:.4f})")

    ax.set_xlim(0.0, 1.01)
    ax.set_ylim(0.0, 1.02)
    ax.set_xlabel("Recall (TPR)")
    ax.set_ylabel("Precision")
    ax.set_title("Precision-Recall Curves — Closed-Set (Test Probes vs. Gallery)")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="lower left", fontsize=9)

    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "fig_closed_pr_curves.png"), dpi=300)
    plt.close(fig)


def plot_threshold_sweeps(data_by_model, out_dir: str):
    thresholds = np.linspace(0.35, 1.00, 131)
    fig, axes = plt.subplots(2, 2, figsize=(11, 8.5), sharex=True)
    panels = [
        (axes[0, 0], "tnr", "True Negative Rate (TNR)"),
        (axes[0, 1], "tpr", "True Positive Rate (TPR)"),
        (axes[1, 0], "fpr", "False Positive Rate (FAR)"),
        (axes[1, 1], "fnr", "False Negative Rate (FRR)"),
    ]

    for key, d in data_by_model.items():
        label, color = BACKBONES[key]
        pos = d["scores"][d["y_true"] == 1]
        neg = d["scores"][d["y_true"] == 0]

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

    fig.suptitle("Closed-Set Verification Rates Across Thresholds (Shaded = Paper's 0.35–0.65 Window)", fontsize=12)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "fig_closed_threshold_sweeps.png"), dpi=300)
    plt.close(fig)


def plot_similarity_histograms(data_by_model, out_dir: str):
    n_models = len(data_by_model)
    fig, axes = plt.subplots(1, n_models, figsize=(4.8 * n_models, 4.2), sharey=True)
    if n_models == 1:
        axes = [axes]

    for ax, (key, d) in zip(axes, data_by_model.items()):
        label, _ = BACKBONES[key]
        pos = d["scores"][d["y_true"] == 1]
        neg = d["scores"][d["y_true"] == 0]

        fpr, tpr, ths = roc_curve(d["y_true"], d["scores"])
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
    fig.suptitle("Closed-Set Genuine vs. Impostor Cosine Similarity (Test Probes vs. Gallery)", fontsize=12)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "fig_closed_similarity_histograms.png"), dpi=300)
    plt.close(fig)


def plot_umap_3d(data_by_model, out_dir: str):
    try:
        import umap
    except ImportError:
        print("\n[Skipped 3D UMAP] Install umap-learn first: pip install umap-learn")
        return

    first_key = next(iter(data_by_model))
    unique_subjs = np.unique(data_by_model[first_key]["test_labels"])
    rng = np.random.default_rng(42)
    chosen_subjs = np.sort(rng.choice(unique_subjs, size=10, replace=False))
    cmap = plt.get_cmap("tab10")

    for key, d in data_by_model.items():
        label, _ = BACKBONES[key]

        # Combine 4 enrolled train samples + 1 test probe per subject so clusters are visible
        gal_mask = np.isin(d["gal_labels"], chosen_subjs)
        test_mask = np.isin(d["test_labels"], chosen_subjs)

        comb_embs = np.vstack([d["gal_embs"][gal_mask], d["test_embs"][test_mask]])
        comb_labels = np.concatenate([d["gal_labels"][gal_mask], d["test_labels"][test_mask]])
        is_probe = np.concatenate([
            np.zeros(gal_mask.sum(), dtype=bool),
            np.ones(test_mask.sum(), dtype=bool),
        ])

        reducer = umap.UMAP(
            n_components=3,
            metric="cosine",
            n_neighbors=10,
            min_dist=0.1,
            random_state=42,
        )
        proj = reducer.fit_transform(comb_embs)

        fig = plt.figure(figsize=(7.8, 6.5))
        ax = fig.add_subplot(111, projection="3d")

        for idx, subj in enumerate(chosen_subjs):
            g_pts = proj[(comb_labels == subj) & (~is_probe)]
            p_pts = proj[(comb_labels == subj) & is_probe]

            ax.scatter(
                g_pts[:, 0], g_pts[:, 1], g_pts[:, 2],
                color=cmap(idx), marker="o", s=45, alpha=0.85,
                label=f"Subject {subj:03d}"
            )
            ax.scatter(
                p_pts[:, 0], p_pts[:, 1], p_pts[:, 2],
                color=cmap(idx), marker="*", s=160, edgecolors="black", linewidths=0.7, alpha=1.0
            )

        ax.set_title(
            f"Closed-Set 3D UMAP — {label}\n"
            f"(10 Subjects: Circles = Enrolled Train Gallery, Stars = Test Probes)"
        )
        ax.set_xlabel("UMAP-1")
        ax.set_ylabel("UMAP-2")
        ax.set_zlabel("UMAP-3")
        ax.legend(bbox_to_anchor=(1.05, 1), loc="upper left", fontsize=8)
        fig.tight_layout()
        fig.savefig(os.path.join(out_dir, f"fig_closed_umap_3d_{key}.png"), dpi=300, bbox_inches="tight")
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", type=str, default="data/splits_closed_set.csv")
    parser.add_argument("--out-dir", type=str, default="figures_closed_set")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    device = get_device()
    print(f"Generating closed-set plots on {device}...")

    data_by_model = {}
    for key in BACKBONES:
        print(f"  Evaluating closed-set checkpoint for {key}...")
        res = collect_closed_set_scores(key, args.csv, device)
        if res is not None:
            data_by_model[key] = res

    if not data_by_model:
        print("No closed-set checkpoints found. Run `python3 train_closed_set.py` first.")
        return

    plot_roc(data_by_model, args.out_dir)
    plot_pr(data_by_model, args.out_dir)
    plot_threshold_sweeps(data_by_model, args.out_dir)
    plot_similarity_histograms(data_by_model, args.out_dir)
    plot_umap_3d(data_by_model, args.out_dir)

    print(f"\nSaved all closed-set figures to {args.out_dir}/")


if __name__ == "__main__":
    main()
