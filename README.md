# FootprintNet Replication & Thesis Project

PyTorch re-implementation of **FootprintNet** (*N. İbrahimoğlu, A. Osmani, A. Ghaffari, F. B. Günay, T. Çavdar, and F. Yıldız, "FootprintNet: a Siamese network method for biometric identification using footprints," The Journal of Supercomputing, vol. 81, no. 5, p. 714, 2025.*), a Siamese triplet network for biometric footprint verification using ImageNet-pretrained lightweight CNN backbones (`efficientnet_b0`, `mobilenet_v1`, `shufflenet_v2`) on the **Biometric 220×6 Human Footprint** (*K. Nagwanshi and S. Dubey, "Biometric 220x6 Human Footprint," IEEE DataPort, 2019.*) dataset.

## Setup

1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

2. Place the raw `.mat` files from the Biometric 220×6 Human Footprint dataset into `data/raw/`. Download here: https://doi.org/10.21227/7gmx-jq63

3. Extract PNG images and generate deterministic open-set, closed-set, and 5-fold subject-disjoint splits:
   ```bash
   python3 src/prepare_data.py
   ```

## Usage

No fine-tuning (backbone pretrained on ImageNet) baseline:
```bash
python3 -m src.evaluate
```

Single-split open-set training:
```bash
python3 train.py --backbone efficientnet_b0 --epochs 50
# Supported backbones: efficientnet_b0, mobilenet_v1, shufflenet_v2
```

5-fold subject-disjoint cross-validation (all backbones):
```bash
python3 run_5fold.py
python3 plot_results.py
```

Closed-set training & evaluation:
```bash
python3 train_closed_set.py
python3 plot_results_closed_set.py
```

## Project Structure

- `src/prepare_data.py` — Converts raw `.mat` files to PNG and creates verified zero-leakage split CSVs.
- `src/dataset.py` — Online triplet sampling, preprocessing (`160×160`, `[0, 1]` scaling), and training augmentations.
- `src/model.py` — `FootprintNet` (shared backbone, 512-D linear head, L2-normalization) and `SquaredTripletLoss`.
- `src/evaluate.py` — Embedding extraction, cosine similarity scoring, ROC/AUC, AP, EER, and validation-threshold transfer metrics.
- `train.py` / `run_5fold.py` / `train_closed_set.py` — Training and evaluation pipelines.
- `plot_results.py` / `plot_results_closed_set.py` — Generates ROC, PR, threshold sweep, similarity histogram, and 3D UMAP plots.
