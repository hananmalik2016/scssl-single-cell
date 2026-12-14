import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import scanpy as sc
from sklearn.metrics import accuracy_score, f1_score, silhouette_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate PCA, SimCLR, and VICReg embeddings on PBMC.")
    parser.add_argument("--input-h5ad", type=Path, default=Path("data/pbmc_processed.h5ad"))
    parser.add_argument("--pca-emb", type=Path, default=Path("results/pca_embeddings.npy"))
    parser.add_argument("--simclr-emb", type=Path, default=Path("results/simclr_embeddings.npy"))
    parser.add_argument("--vicreg-emb", type=Path, default=Path("results/vicreg_embeddings.npy"))
    parser.add_argument("--out-dir", type=Path, default=Path("results"))
    parser.add_argument("--umap-dir", type=Path, default=Path("results/umap"))
    parser.add_argument("--knn-k", type=int, default=11)
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--silhouette-sample", type=int, default=5000)
    parser.add_argument("--umap-neighbors", type=int, default=15)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def load_and_validate_embedding(path: Path, n_cells: int, expected_dim: int = 64) -> np.ndarray:
    if not path.exists():
        raise FileNotFoundError(f"Missing embedding file: {path}")
    emb = np.load(path)
    if emb.ndim != 2 or emb.shape != (n_cells, expected_dim):
        raise ValueError(f"{path} has shape {emb.shape}, expected ({n_cells}, {expected_dim})")
    if not np.isfinite(emb).all():
        raise ValueError(f"{path} contains NaN or infinite values")
    if float(np.std(emb)) == 0.0:
        raise ValueError(f"{path} has zero variance")
    return np.asarray(emb, dtype=np.float32)


def validate_obs(adata):
    for col in ("CellType", "batch", "protocol"):
        if col not in adata.obs.columns:
            raise KeyError(f"Missing required column '{col}' in adata.obs")
        if adata.obs[col].isna().any():
            raise ValueError(f"Column '{col}' in adata.obs contains NaN values")


def evaluate_knn(
    emb: np.ndarray,
    labels: np.ndarray,
    train_idx: np.ndarray,
    test_idx: np.ndarray,
    n_neighbors: int,
):
    scaler = StandardScaler()
    x_train = scaler.fit_transform(emb[train_idx])
    x_test = scaler.transform(emb[test_idx])

    clf = KNeighborsClassifier(n_neighbors=n_neighbors)
    clf.fit(x_train, labels[train_idx])
    preds = clf.predict(x_test)

    return {
        "Accuracy": float(accuracy_score(labels[test_idx], preds)),
        "Macro F1": float(f1_score(labels[test_idx], preds, average="macro")),
        "Weighted F1": float(f1_score(labels[test_idx], preds, average="weighted")),
    }


def compute_umap_coords(emb: np.ndarray, obs_df, n_neighbors: int, seed: int) -> np.ndarray:
    ad = sc.AnnData(X=emb.copy(), obs=obs_df.copy())
    ad.obsm["X_emb"] = emb
    sc.pp.neighbors(ad, n_neighbors=n_neighbors, use_rep="X_emb", random_state=seed)
    sc.tl.umap(ad, random_state=seed)
    return ad.obsm["X_umap"].astype(np.float32)


def plot_umap(coords: np.ndarray, labels, title: str, out_path: Path):
    categories = list(labels.cat.categories) if hasattr(labels, "cat") else sorted(set(labels))
    label_arr = np.asarray(labels)
    cmap = plt.get_cmap("tab10")

    fig, ax = plt.subplots(figsize=(8.5, 6.0), dpi=200)
    for idx, cat in enumerate(categories):
        mask = label_arr == cat
        ax.scatter(
            coords[mask, 0],
            coords[mask, 1],
            s=3,
            alpha=0.65,
            color=cmap(idx % 10),
            label=f"{cat} ({mask.sum()})",
            linewidths=0,
            rasterized=True,
        )
    ax.set_title(title)
    ax.set_xlabel("UMAP 1")
    ax.set_ylabel("UMAP 2")
    ax.legend(
        loc="center left",
        bbox_to_anchor=(1.02, 0.5),
        frameon=False,
        markerscale=3.5,
        fontsize=8,
    )
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def print_table(metrics_by_method: dict, metric_names: list[str]):
    methods = list(metrics_by_method.keys())
    col_w = max(len(m) for m in metric_names) + 2
    val_w = 10
    header = f"{'Metric':<{col_w}}" + "".join(f"{m:>{val_w}}" for m in methods)
    print(header)
    print("-" * len(header))
    for metric in metric_names:
        row = f"{metric:<{col_w}}" + "".join(
            f"{metrics_by_method[m][metric]:>{val_w}.4f}" for m in methods
        )
        print(row)


def main():
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    args.umap_dir.mkdir(parents=True, exist_ok=True)

    adata = sc.read_h5ad(args.input_h5ad)
    validate_obs(adata)
    n_cells = adata.n_obs

    cell_types = np.asarray(adata.obs["CellType"].astype(str))
    batches = np.asarray(adata.obs["batch"].astype(str))

    embeddings = {
        "PCA": load_and_validate_embedding(args.pca_emb, n_cells),
        "SimCLR": load_and_validate_embedding(args.simclr_emb, n_cells),
        "VICReg": load_and_validate_embedding(args.vicreg_emb, n_cells),
    }

    indices = np.arange(n_cells)
    train_idx, test_idx = train_test_split(
        indices,
        test_size=args.test_size,
        random_state=args.seed,
        stratify=cell_types,
    )

    rng = np.random.RandomState(args.seed)
    sample_size = min(args.silhouette_sample, n_cells)
    sample_idx = rng.choice(n_cells, size=sample_size, replace=False)

    metric_names = [
        "Accuracy",
        "Macro F1",
        "Weighted F1",
        "Cell-type silhouette",
        "Batch silhouette",
    ]
    metrics_by_method = {}
    obs_subset = adata.obs[["CellType", "batch", "protocol"]]

    for method, emb in embeddings.items():
        print(f"Evaluating {method}...")
        knn_scores = evaluate_knn(emb, cell_types, train_idx, test_idx, args.knn_k)
        ct_sil = float(silhouette_score(emb[sample_idx], cell_types[sample_idx], metric="euclidean"))
        batch_sil = float(silhouette_score(emb[sample_idx], batches[sample_idx], metric="euclidean"))

        metrics_by_method[method] = {
            **knn_scores,
            "Cell-type silhouette": ct_sil,
            "Batch silhouette": batch_sil,
        }

        umap_coords = compute_umap_coords(emb, obs_subset, args.umap_neighbors, args.seed)
        prefix = method.lower()
        plot_umap(umap_coords, adata.obs["CellType"], f"{method} (64D) UMAP - CellType", args.umap_dir / f"{prefix}_celltype.png")
        plot_umap(umap_coords, adata.obs["batch"], f"{method} (64D) UMAP - batch", args.umap_dir / f"{prefix}_batch.png")
        plot_umap(umap_coords, adata.obs["protocol"], f"{method} (64D) UMAP - protocol", args.umap_dir / f"{prefix}_protocol.png")

    csv_path = args.out_dir / "evaluation_metrics.csv"
    with csv_path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["Metric", "PCA", "SimCLR", "VICReg"])
        for metric in metric_names:
            writer.writerow([
                metric,
                f"{metrics_by_method['PCA'][metric]:.6f}",
                f"{metrics_by_method['SimCLR'][metric]:.6f}",
                f"{metrics_by_method['VICReg'][metric]:.6f}",
            ])

    json_payload = {
        "config": {
            "dataset": str(args.input_h5ad),
            "n_cells": int(n_cells),
            "embedding_dim": 64,
            "knn_n_neighbors": int(args.knn_k),
            "test_size": float(args.test_size),
            "train_cells": int(len(train_idx)),
            "test_cells": int(len(test_idx)),
            "standard_scaler_fit_on_train_only": True,
            "silhouette_sample_size": int(sample_size),
            "silhouette_metric": "euclidean",
            "umap_n_neighbors": int(args.umap_neighbors),
            "random_state": int(args.seed),
            "limitation": (
                "SSL models (SimCLR, VICReg) were trained without labels on all cells; "
                "the held-out KNN split evaluates label separability of learned representations, "
                "not inductive generalization to unseen cells."
            ),
        },
        "metrics": metrics_by_method,
    }
    json_path = args.out_dir / "evaluation_metrics.json"
    json_path.write_text(json.dumps(json_payload, indent=2) + "\n")

    print("\n=== Unified Evaluation Comparison ===")
    print_table(metrics_by_method, metric_names)
    print(f"\nSaved metrics CSV: {csv_path}")
    print(f"Saved metrics JSON: {json_path}")
    print(f"Saved UMAP plots under: {args.umap_dir}/")


if __name__ == "__main__":
    main()
