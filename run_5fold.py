# run_5fold.py
import pandas as pd
import numpy as np
from train import main  # Use `from src.train import main` if train.py is in src/

BACKBONES = ["efficientnet_b0", "mobilenet_v1", "shufflenet_v2"]
N_FOLDS = 5
EPOCHS = 50
SEED = 42


def run_all():
    rows = []
    for backbone in BACKBONES:
        for fold in range(N_FOLDS):
            csv_path = f"data/splits_5fold/fold_{fold}.csv"
            ckpt_name = f"{backbone}_fold{fold}"
            print(f"\n{'='*60}\nRunning {backbone} | Fold {fold}\n{'='*60}")

            metrics = main(
                backbone_name=backbone,
                csv_path=csv_path,
                epochs=EPOCHS,
                seed=SEED + fold,
                ckpt_name=ckpt_name,
            )

            rows.append({
                "backbone": backbone,
                "fold": fold,
                "test_eer_pct": metrics["eer"] * 100,
                "test_auc": metrics["auc"],
                "test_ap": metrics["ap"],
                "test_eer_th": metrics["eer_threshold"],
                "val_th": metrics["val_threshold"],
                "test_far_at_val_th_pct": metrics["far_at_val_th"] * 100,
                "test_frr_at_val_th_pct": metrics["frr_at_val_th"] * 100,
                "model_size_mb": metrics["model_size_mb"],
            })

    df_res = pd.DataFrame(rows)
    df_res.to_csv("results_5fold.csv", index=False)

    print("\n" + "=" * 60)
    print("5-FOLD SUBJECT-DISJOINT SUMMARY (Mean ± Std)")
    print("=" * 60)
    for backbone, g in df_res.groupby("backbone", sort=False):
        print(
            f"{backbone:16s} | "
            f"EER: {g['test_eer_pct'].mean():.2f}% ± {g['test_eer_pct'].std():.2f}% | "
            f"AUC: {g['test_auc'].mean():.4f} ± {g['test_auc'].std():.4f} | "
            f"AP: {g['test_ap'].mean():.4f} ± {g['test_ap'].std():.4f} | "
            f"Val-Th FAR/FRR: {g['test_far_at_val_th_pct'].mean():.2f}% / {g['test_frr_at_val_th_pct'].mean():.2f}% | "
            f"Size: {g['model_size_mb'].mean():.1f} MB"
        )


if __name__ == "__main__":
    run_all()
