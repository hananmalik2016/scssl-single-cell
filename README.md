# scSSL-Bench: A Partial Implementation and Evaluation

This project explores self-supervised learning (SSL) for single-cell RNA sequencing (scRNA-seq) data, based on *scSSL-Bench: Benchmarking Self-Supervised Learning for Single-Cell Data* (Ovcharenko et al., ICML 2025).

I implemented three approaches and compared the cell representations they produce on a multi-protocol human PBMC dataset:
- **PCA** — conventional linear dimensionality-reduction baseline.
- **SimCLR** — contrastive self-supervised learning.
- **VICReg** — self-supervised learning based on variance, invariance, and covariance regularization.

The main goal is to test whether self-supervised representations preserve cell-type structure better than PCA, how well labels transfer across held-out sequencing batches, and whether strong cell-type separation translates into batch mixing.

> **Project scope:** This is a partial implementation inspired by `scSSL-Bench`, not a reproduction of the complete paper. It covers three methods and one PBMC dataset, with a smaller set of experiments than the original benchmark.

---

## What This Project Does

1. Preprocess single-cell gene-expression data (`prepare_pbmc.py`).
2. Generate a 64-component PCA baseline (`pca_baseline.py`).
3. Train SimCLR (`train_simclr.py`) and VICReg (`train_vicreg.py`) using unlabeled gene-expression profiles to extract 64-dimensional cell embeddings.
4. Evaluate the embeddings using in-distribution cell-type classification (`evaluate_embeddings.py`) and cross-batch label transfer (`cross_batch_eval.py`).
5. Compare biological structure and batch-related properties via Silhouette, LISI, and Graph Connectivity metrics (`evaluate_embeddings.py`, `advanced_metrics.py`).
6. Consolidate comparison tables and summary plots (`compare_models.py`) alongside UMAP visualizations.

The objective is to understand whether self-supervised representations offer an advantage over PCA and whether better cell-type classification also translates into better batch mixing.

---

## Project Links

- **Original Research Paper:** [scSSL-Bench: Benchmarking Self-Supervised Learning for Single-Cell Data (ICML 2025)](https://proceedings.mlr.press/v267/ovcharenko25a.html)
- **Original Implementation:** [BoevaLab/scSSL-Bench](https://github.com/BoevaLab/scSSL-Bench)

## Dataset and Preprocessing

The experiments use a PBMC dataset from the Broad Institute Single Cell Portal (**SCP424**, Ding et al., 2020). The original dataset contains 30,495 cells; after removing 46 cells labeled `Unassigned`, **30,449 cells** remain.

| Property | Value |
| :--- | :--- |
| Cells | 30,449 |
| Selected genes (HVGs) | 4,000 |
| Cell types | 9 |
| Original batch labels (`Method`) | 8 |
| Unified protocols (`protocol`) | 7 |
| Experiments / patients | 2 |

### Preprocessing (`prepare_pbmc.py`)
1. Load the raw expression matrices and metadata from `data/raw/SCP424/`.
2. Remove cells labeled `Unassigned`.
3. Preserve raw UMI counts in `adata.layers["counts"]`.
4. Normalize each cell to a total count of 10,000 (`sc.pp.normalize_total`).
5. Apply a `log1p` transformation (`sc.pp.log1p`).
6. Select the top 4,000 highly variable genes, using `Method` as the batch key.
7. Retain `CellType`, `batch`, and `protocol` annotations in `adata.obs` and save the processed AnnData object to `data/pbmc_processed.h5ad`.

Cell-type and batch labels are withheld during PCA fitting and SSL training and used only for downstream evaluation.

---

## Methods

All three methods produce 64-dimensional representations from the 4,000 selected genes.

### PCA (`pca_baseline.py`)
- **Input:** 4,000 normalized and log-transformed genes.
- **Components:** 64 (`seed=42`), explaining approximately **30.50%** of the total variance.

### SimCLR (`train_simclr.py`)
SimCLR learns by comparing two augmented versions of the same cell, bringing those two views closer together while separating them from other cells in the batch.
- **Encoder:** `4000 -> 512 -> 256 -> 64` with `BatchNorm1d` and `ReLU` activations.
- **Projection head:** `64 -> 64 -> 32` (discarded after training; the 64D encoder output is used for evaluation).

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
VICReg replaces contrastive negative pairs with three regularization terms:
- **Invariance:** Makes the representations of two augmented views similar.
- **Variance:** Prevents representation dimensions from collapsing to constant values.
- **Covariance:** Reduces correlation between different representation dimensions.

The encoder, projection head, augmentation strategy (`random gene masking`, `p=0.2`), and training hyperparameters (`Adam`, `lr=0.0001`, `batch_size=64`, `50` epochs, `seed=42`) are identical to SimCLR so the two methods can be compared without changing the network architecture.

| Loss Component | Weight |
| :--- | :--- |
| Invariance | 25 |
| Variance | 25 |
| Covariance | 1 |

---

## Evaluation

The same embeddings and evaluation settings are used across PCA, SimCLR, and VICReg.

### In-Distribution Cell-Type Classification (`evaluate_embeddings.py`)
A K-Nearest Neighbors classifier (`k=11`) predicts cell types using an 80:20 stratified train-test split (`seed=42`), with `StandardScaler` fitted on the training set only. Reports Accuracy, Macro F1-score, and Weighted F1-score.

### Cross-Batch Label Transfer (`cross_batch_eval.py`)
An eight-fold leave-one-batch-out evaluation:
1. Seven batches form the reference dataset (`StandardScaler` fitted on reference cells only).
2. The remaining batch is used as the query dataset.
3. A `k=11` KNN classifier is trained using labeled reference cells.
4. The classifier predicts cell types for query cells, excluding cells whose cell types are absent from the reference set.
5. Accuracy, Macro F1, and Weighted F1 are calculated and reported as `mean ± std` across the eight folds.

Because the SSL models were trained on the complete dataset before this evaluation, held-out batches were excluded from supervised reference training but were not unseen during representation learning. This experiment measures cross-batch label transfer using full-dataset-trained representations rather than strict generalization to unseen batches or direct batch correction.

### Silhouette Scores (`evaluate_embeddings.py`)
Euclidean silhouette scores are calculated on the same random sample of 5,000 cells (`seed=42`) for each representation:
- **Cell-type silhouette:** Higher values generally indicate better separation between cell types.
- **Batch silhouette:** Values closer to zero generally indicate weaker separation by batch.

### LISI Metrics (`advanced_metrics.py`)
Local Inverse Simpson's Index (LISI) measures label diversity among each cell's `k=90` Euclidean neighbors (`perplexity=30`):
- **iLISI:** Measures local batch diversity (higher values indicate better batch mixing).
- **cLISI:** Measures local cell-type diversity (lower raw values indicate greater cell-type purity).

Both metrics are rescaled to `[0, 1]` so higher values represent better performance. This implementation uses a custom Euclidean-neighborhood calculation and is not claimed to be numerically equivalent to the official `scIB` package.

### Graph Connectivity (`advanced_metrics.py`)
Measures how well cells belonging to the same cell type remain connected in a `k=15` nearest-neighbor graph. For each cell type, the proportion of cells belonging to its largest connected component is calculated and averaged across cell types (higher values indicate better connectivity).

### UMAP (`evaluate_embeddings.py`, `pca_baseline.py`)
UMAP projects the embeddings into two dimensions, colored by cell type, batch, and protocol for qualitative inspection alongside the quantitative metrics.

---

## Results

### In-Distribution Cell-Type Classification

| Metric | PCA | SimCLR | VICReg |
| :--- | :---: | :---: | :---: |
| Accuracy | 0.8264 | **0.9355** | 0.9080 |
| Macro F1 | 0.8241 | **0.9238** | 0.8531 |
| Weighted F1 | 0.8278 | **0.9353** | 0.9056 |

SimCLR achieves the highest scores across all three classification metrics, outperforming PCA by **10.91** percentage points and VICReg by **2.75** percentage points in accuracy.

### Cross-Batch Label Transfer

| Metric | PCA | SimCLR | VICReg |
| :--- | :---: | :---: | :---: |
| Accuracy | 0.7768 ± 0.1392 | **0.8496 ± 0.0801** | 0.7691 ± 0.1846 |
| Macro F1 | 0.7293 ± 0.1425 | **0.7786 ± 0.1356** | 0.6154 ± 0.2123 |
| Weighted F1 | 0.7743 ± 0.1308 | **0.8437 ± 0.0896** | 0.7320 ± 0.2297 |

SimCLR achieves the highest mean score across all three metrics and the lowest standard deviation for accuracy and weighted F1, though fold-to-fold variation shows that some held-out batches are substantially harder to annotate than others.

### Biological and Batch-Related Metrics

| Metric | Preferred Direction | PCA | SimCLR | VICReg |
| :--- | :---: | :---: | :---: | :---: |
| Cell-Type Silhouette | Higher | 0.0600 | **0.1133** | 0.0532 |
| Batch Silhouette | Closer to zero | 0.0344 | 0.0806 | **0.0266** |
| iLISI (scaled) | Higher | **0.0035** | 0.0000 | 0.0000 |
| cLISI (scaled) | Higher | 0.9945 | **0.9997** | 0.9969 |
| Graph Connectivity | Higher | **0.9785** | 0.8029 | 0.8467 |

- **SimCLR** achieves the highest cell-type silhouette and scaled cLISI alongside the strongest classification scores, but shows lower graph connectivity and a higher batch silhouette than the other methods.
- **PCA** achieves the highest graph connectivity, indicating that its neighborhood graph preserves more connected paths within cell types despite lower classification accuracy.
- **VICReg** obtains the lowest batch silhouette, though its cross-batch macro F1 is lower than both PCA and SimCLR.
- **iLISI** scores are near zero across all three methods, indicating poor local batch mixing under random gene masking (noting that the custom LISI calculation has not been validated numerically against `scIB`).

---

## What We Learned

1. **SimCLR produces the strongest cell-type classification results** among the three methods tested.
2. **Its advantage holds in the leave-one-batch-out label-transfer experiment**, though training the SSL models on the full dataset means this is not a strict unseen-batch test.
3. **PCA retains stronger graph connectivity** despite having lower classification scores.
4. **VICReg has a lower batch silhouette than SimCLR**, but this alone does not establish better batch integration.
5. **The three methods behave differently across metrics**, so evaluating an embedding using classification accuracy alone gives an incomplete picture.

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
├── data/                 # Local dataset; not tracked by Git
├── checkpoints/          # Model checkpoints; not tracked by Git
└── README.md
```

---

## Installation and Running

### Requirements
- Python 3.10+
- PyTorch, NumPy, Pandas, SciPy, scikit-learn, Scanpy, AnnData, Matplotlib

A CUDA-compatible GPU is recommended for training, though CPU execution is supported.

### Setup
```bash
git clone https://github.com/hananmalik2016/scssl-single-cell.git
cd scssl-single-cell

python -m venv .venv
source .venv/bin/activate

pip install numpy pandas scipy scikit-learn matplotlib scanpy anndata torch
```
For GPU training, install a PyTorch build compatible with your CUDA environment.

### Execution Order
Place the downloaded SCP424 raw files in `data/raw/SCP424/`, then run each script in sequence (pass `--help` to any script to see its available options):

```bash
python prepare_pbmc.py          # 1. Preprocess the dataset
python pca_baseline.py          # 2. Generate PCA embeddings
python train_simclr.py          # 3. Train SimCLR
python train_vicreg.py          # 4. Train VICReg
python evaluate_embeddings.py   # 5. Evaluate embeddings
python cross_batch_eval.py      # 6. Run cross-batch evaluation
python advanced_metrics.py      # 7. Calculate advanced metrics
python compare_models.py        # 8. Generate consolidated results and plots
```

---

## Limitations

This implementation has a narrower scope than the original `scSSL-Bench` study:
- Only three methods (PCA, SimCLR, and VICReg) are evaluated.
- Experiments use a single PBMC dataset (`SCP424`).
- Hyperparameters are fixed rather than extensively tuned.
- Cross-batch evaluation uses representations trained on the complete dataset, including the held-out batches.
- The custom LISI calculation has not been verified against the official `scIB` implementation.
- The project does not reproduce the full collection of batch-correction and biological-conservation metrics or the original benchmark's composite scoring procedure.

These results should therefore be viewed as observations from this specific experimental setup rather than a general ranking of self-supervised learning methods across all single-cell datasets.

---

## References

- Ovcharenko, V., et al. (2025). *scSSL-Bench: Benchmarking Self-Supervised Learning for Single-Cell Data*. Proceedings of the 42nd International Conference on Machine Learning (ICML 2025), PMLR 267, pp. 47416–47442.
- Ding, J., et al. (2020). *Systematic comparison of single-cell and single-nucleus RNA-sequencing methods*. Nature Biotechnology, 38(6), 737–746 (Broad Institute Single Cell Portal, **SCP424**).
- Chen, T., Kornblith, S., Norouzi, M., & Hinton, G. (2020). *A Simple Framework for Contrastive Learning of Visual Representations* (SimCLR).
- Bardes, A., Ponce, J., & LeCun, Y. (2022). *VICReg: Variance-Invariance-Covariance Regularization for Self-Supervised Learning*.
- McInnes, L., Healy, J., & Melville, J. (2018). *UMAP: Uniform Manifold Approximation and Projection for Dimension Reduction*.

---

## Acknowledgements

This project was developed as an educational implementation inspired by `scSSL-Bench`.
