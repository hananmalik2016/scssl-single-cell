# scSSL-Bench: A Partial Implementation and Evaluation

This project explores self-supervised learning (SSL) for single-cell RNA sequencing (scRNA-seq) data, inspired by *scSSL-Bench: Benchmarking Self-Supervised Learning for Single-Cell Data* (Ovcharenko et al., ICML 2025).

I implemented three approaches and compared the cell representations they produce on a multi-protocol human PBMC dataset:
- **PCA** — conventional linear dimensionality-reduction baseline.
- **SimCLR** — contrastive self-supervised learning.
- **VICReg** — self-supervised learning via variance, invariance, and covariance regularization.

The main goal is to test whether self-supervised representations preserve cell-type structure better than PCA, how well labels transfer across held-out sequencing batches, and whether strong cell-type separation translates into batch mixing.

> **Scope:** This is a focused implementation inspired by `scSSL-Bench`, not a reproduction of the full benchmark. It evaluates three methods on one PBMC dataset rather than reproducing all model families, datasets, and hyperparameter sweeps in the original paper.

---

## Overview

1. Preprocess single-cell gene-expression data (`prepare_pbmc.py`).
2. Fit a 64-component PCA baseline (`pca_baseline.py`).
3. Train SimCLR (`train_simclr.py`) and VICReg (`train_vicreg.py`) on unlabeled expression profiles to extract 64-dimensional cell embeddings.
4. Evaluate embeddings on in-distribution cell-type classification (`evaluate_embeddings.py`) and leave-one-batch-out label transfer (`cross_batch_eval.py`).
5. Measure biological conservation and batch mixing via Silhouette, LISI, and Graph Connectivity metrics (`evaluate_embeddings.py`, `advanced_metrics.py`).
6. Consolidate comparison tables and summary plots (`compare_models.py`) alongside UMAP visualizations.

---

## Dataset and Preprocessing

The experiments use the multi-protocol PBMC dataset from the Broad Institute Single Cell Portal (**SCP424**, Ding et al., 2020). From the original 30,495 cells, 46 cells labeled `Unassigned` are removed, leaving **30,449 cells**.

| Property | Value |
| :--- | :--- |
| Cells | 30,449 |
| Selected genes (HVGs) | 4,000 |
| Cell types | 9 |
| Original batch labels (`Method`) | 8 |
| Unified protocols (`protocol`) | 7 |
| Experiments / patients | 2 |

### Preprocessing (`prepare_pbmc.py`)
1. Load raw expression matrices and metadata from `data/raw/SCP424/`.
2. Remove cells labeled `Unassigned`.
3. Store raw integer UMI counts in `adata.layers["counts"]`.
4. Normalize each cell to a total count of 10,000 (`sc.pp.normalize_total`).
5. Apply a `log1p` transformation (`sc.pp.log1p`).
6. Select the top 4,000 highly variable genes using `Method` as the batch key.
7. Retain `CellType`, `batch`, and `protocol` annotations in `adata.obs` and save the processed AnnData object to `data/pbmc_processed.h5ad`.

Cell-type and batch labels are withheld during PCA fitting and SSL training and used only for downstream evaluation.

---

## Methods

All three methods produce 64-dimensional cell embeddings from the 4,000 selected genes.

### PCA (`pca_baseline.py`)
- **Input:** 4,000 normalized, `log1p`-transformed genes.
- **Configuration:** 64 principal components (`seed=42`), explaining approximately **30.50%** of the total variance.

### SimCLR (`train_simclr.py`)
SimCLR brings two augmented views of the same cell closer together while pushing apart representations of other cells in the minibatch.
- **Encoder:** `4000 -> 512 -> 256 -> 64` with `BatchNorm1d` and `ReLU` activations.
- **Projection head:** `64 -> 64 -> 32` (discarded after pretraining; the 64D encoder output is used for evaluation).

| Parameter | Value |
| :--- | :--- |
| Augmentation | Random gene masking |
| Masking probability | 0.2 |
| Loss | NT-Xent |
| Temperature | 0.5 |
| Optimizer | Adam |
| Learning rate | 0.0001 |
| Batch size | 64 |
| Epochs | 50 |
| Random seed | 42 |

### VICReg (`train_vicreg.py`)
VICReg replaces contrastive negative pairs with three regularization terms: **invariance** (aligning augmented views), **variance** (preventing dimensional collapse), and **covariance** (decorrelating embedding dimensions).

It uses the exact same encoder (`4000 -> 512 -> 256 -> 64`), projection head (`64 -> 64 -> 32`), random gene masking (`p=0.2`), and optimization settings (`Adam`, `lr=0.0001`, `batch_size=64`, `50` epochs, `seed=42`) as SimCLR so performance differences reflect the training objective alone.

| Loss Component | Weight |
| :--- | :--- |
| Invariance | 25.0 |
| Variance | 25.0 |
| Covariance | 1.0 |

---

## Evaluation

All three representations are evaluated under identical downstream procedures.

### In-Distribution Cell-Type Classification (`evaluate_embeddings.py`)
A K-Nearest Neighbors classifier (`k=11`) predicts cell types on an 80:20 stratified train-test split (`seed=42`), with `StandardScaler` fit on the training split only. Reports Accuracy, Macro F1, and Weighted F1.

### Cross-Batch Label Transfer (`cross_batch_eval.py`)
An eight-fold leave-one-batch-out evaluation:
1. Seven batches form the labeled reference set (`StandardScaler` fit on reference cells only).
2. The remaining batch serves as the query set; query cells belonging to cell types absent from the reference set are excluded.
3. A `k=11` KNN classifier trained on the reference set predicts cell types for the held-out batch.

Results are reported as `mean ± std` across the eight folds. Because the SSL models were pretrained on all 30,449 cells prior to splitting, held-out batches were excluded from supervised KNN training but not unseen during unsupervised representation learning. This experiment therefore evaluates cross-batch label transfer rather than strict unseen-batch generalization or batch correction.

### Silhouette Scores (`evaluate_embeddings.py`)
Euclidean silhouette scores are computed on the same random sample of 5,000 cells (`seed=42`) for `CellType` (higher indicates tighter cell-type separation) and `batch` (values closer to zero indicate weaker batch separation).

### LISI Metrics (`advanced_metrics.py`)
Local Inverse Simpson's Index (LISI) measures label diversity among each cell's `k=90` Euclidean neighbors (Gaussian kernel `perplexity=30`), rescaled to `[0, 1]` so higher values are better for both **iLISI** (local batch diversity) and **cLISI** (local cell-type purity). This uses a self-contained neighborhood implementation and is not claimed to be numerically identical to official `scIB`.

### Graph Connectivity (`advanced_metrics.py`)
Measures the mean fraction of cells within each `CellType` belonging to the largest connected component of the `k=15` nearest-neighbor graph (higher indicates better preservation of continuous cell-type structure).

### UMAP (`evaluate_embeddings.py`, `pca_baseline.py`)
2D UMAP projections colored by `CellType`, `batch`, and `protocol` are generated for qualitative inspection alongside the quantitative metrics.

---

## Results

### In-Distribution Cell-Type Classification

| Metric | PCA | SimCLR | VICReg |
| :--- | :---: | :---: | :---: |
| Accuracy | 0.8264 | **0.9355** | 0.9080 |
| Macro F1 | 0.8241 | **0.9238** | 0.8531 |
| Weighted F1 | 0.8278 | **0.9353** | 0.9056 |

SimCLR achieves the highest scores across all three metrics, outperforming PCA by **10.91** percentage points and VICReg by **2.75** percentage points in accuracy.

### Cross-Batch Label Transfer

| Metric | PCA | SimCLR | VICReg |
| :--- | :---: | :---: | :---: |
| Accuracy | 0.7768 ± 0.1392 | **0.8496 ± 0.0801** | 0.7691 ± 0.1846 |
| Macro F1 | 0.7293 ± 0.1425 | **0.7786 ± 0.1356** | 0.6154 ± 0.2123 |
| Weighted F1 | 0.7743 ± 0.1308 | **0.8437 ± 0.0896** | 0.7320 ± 0.2297 |

SimCLR achieves the highest mean score across all three metrics and the lowest cross-batch variance for accuracy and weighted F1, though fold-to-fold standard deviations show that certain protocols remain much harder to annotate than others.

### Biological and Batch-Related Metrics

| Metric | Preferred Direction | PCA | SimCLR | VICReg |
| :--- | :---: | :---: | :---: | :---: |
| Cell-Type Silhouette | Higher | 0.0600 | **0.1133** | 0.0532 |
| Batch Silhouette | Closer to zero | 0.0344 | 0.0806 | **0.0266** |
| iLISI (scaled) | Higher | **0.0035** | 0.0000 | 0.0000 |
| cLISI (scaled) | Higher | 0.9945 | **0.9997** | 0.9969 |
| Graph Connectivity | Higher | **0.9785** | 0.8029 | 0.8467 |

- **SimCLR** achieves the highest Cell-Type Silhouette (`0.1133`) and scaled cLISI (`0.9997`), matching its strong classification performance, but shows lower Graph Connectivity (`0.8029`) and a higher Batch Silhouette (`0.0806`) because instance discrimination separates `(CellType, Protocol)` pairs into tight, isolated sub-clusters.
- **PCA** retains the highest Graph Connectivity (`0.9785`), preserving connected paths within cell types across batches despite lower classification accuracy.
- **VICReg** obtains the lowest Batch Silhouette (`0.0266`), though rare cell types lose margin separation (`Macro F1 = 0.8531` in-distribution, `0.6154` cross-batch).
- **iLISI** approaches zero across all three methods, showing that naive random gene masking does not resolve local batch separation across sequencing protocols.

---

## Key Takeaways

1. **SimCLR yields the strongest cell-type discrimination** in both in-distribution classification and leave-one-batch-out label transfer.
2. **High cell-type accuracy does not imply batch integration:** strong KNN and cLISI scores coexist with near-zero iLISI across all three unintegrated embeddings.
3. **Different metrics capture competing geometric properties:** evaluating single-cell representations requires balancing local cluster purity (`cLISI`, `Cell-Type Silhouette`), global lineage connectivity (`Graph Connectivity`), and protocol mixing (`iLISI`, `Batch Silhouette`).

---

## Repository Structure

```text
scssl-single-cell/
├── prepare_pbmc.py
├── pca_baseline.py
├── train_simclr.py
├── train_vicreg.py
├── evaluate_embeddings.py
├── cross_batch_eval.py
├── advanced_metrics.py
├── compare_models.py
│
├── results/
│   ├── evaluation_metrics.csv
│   ├── evaluation_metrics.json
│   ├── cross_batch_evaluation.json
│   ├── cross_batch_per_batch.csv
│   ├── cross_batch_summary.csv
│   ├── advanced_metrics.csv
│   ├── advanced_metrics.json
│   ├── final_comparison.csv
│   ├── pca_embeddings.npy
│   ├── simclr_embeddings.npy
│   ├── vicreg_embeddings.npy
│   ├── plots/
│   └── umap/
│
├── data/                 # Local dataset; ignored by Git
├── checkpoints/          # Model checkpoints; ignored by Git
└── README.md
