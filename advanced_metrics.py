import argparse
import csv
import json
from pathlib import Path

import numpy as np
import pandas as pd
import scanpy as sc
from scipy.sparse.csgraph import connected_components
from sklearn.neighbors import NearestNeighbors


def parse_args():
    parser = argparse.ArgumentParser(
        description="Compute iLISI, cLISI, and Graph Connectivity for PCA, SimCLR, and VICReg."
    )
    parser.add_argument("--input-h5ad", type=Path, default=Path("data/pbmc_processed.h5ad"))
    parser.add_argument("--pca-emb", type=Path, default=Path("results/pca_embeddings.npy"))
    parser.add_argument("--simclr-emb", type=Path, default=Path("results/simclr_embeddings.npy"))
    parser.add_argument("--vicreg-emb", type=Path, default=Path("results/vicreg_embeddings.npy"))
    parser.add_argument("--out-dir", type=Path, default=Path("results"))
    parser.add_argument("--k-lisi", type=int, default=90)
    parser.add_argument("--perplexity", type=float, default=30.0)
    parser.add_argument("--gc-neighbors", type=int, default=15)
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
    for col in ("CellType", "batch"):
        if col not in adata.obs.columns:
            raise KeyError(f"Missing required column '{col}' in adata.obs")
        if adata.obs[col].isna().any():
            raise ValueError(f"Column '{col}' in adata.obs contains NaN values")


def compute_lisi_scores(
    knn_dists: np.ndarray,
    knn_indices: np.ndarray,
    labels: np.ndarray,
    perplexity: float,
    n_iters: int = 50,
) -> np.ndarray:
    n_cells, k = knn_dists.shape
    dists_sq = np.asarray(knn_dists, dtype=np.float64) ** 2
    target_entropy = np.log(perplexity)

    beta = np.ones(n_cells, dtype=np.float64)
    beta_min = np.zeros(n_cells, dtype=np.float64)
    beta_max = np.full(n_cells, np.inf, dtype=np.float64)

    for _ in range(n_iters):
        scaled = -beta[:, None] * dists_sq
        scaled -= np.max(scaled, axis=1, keepdims=True)
        weights = np.exp(scaled)
        probs = weights / np.sum(weights, axis=1, keepdims=True)
        entropy = -np.sum(probs * np.log(np.maximum(probs, 1e-12)), axis=1)

        diff = entropy - target_entropy
        if np.max(np.abs(diff)) < 1e-5:
            break

        too_high = diff > 0
        beta_min = np.where(too_high, beta, beta_min)
        beta_max = np.where(~too_high, beta, beta_max)

        beta_up = np.where(np.isinf(beta_max), beta * 2.0, 0.5 * (beta_min + beta_max))
        beta_down = 0.5 * (beta_min + beta_max)
        beta = np.where(too_high, beta_up, beta_down)

    scaled = -beta[:, None] * dists_sq
    scaled -= np.max(scaled, axis=1, keepdims=True)
    weights = np.exp(scaled)
    probs = weights / np.sum(weights, axis=1, keepdims=True)

    codes = np.asarray(pd.Categorical(labels).codes)
    n_labels = int(codes.max()) + 1
    neighbor_codes = codes[knn_indices]

    simpson = np.zeros(n_cells, dtype=np.float64)
    for c in range(n_labels):
        p_c = np.sum(probs * (neighbor_codes == c), axis=1)
        simpson += p_c ** 2

    return 1.0 / np.maximum(simpson, 1e-12)


def compute_graph_connectivity(
    emb: np.ndarray,
    cell_types: np.ndarray,
    n_neighbors: int,
    seed: int,
) -> tuple[float, dict[str, float]]:
    ad = sc.AnnData(X=np.zeros((emb.shape[0], 1), dtype=np.float32))
    ad.obsm["X_emb"] = emb
    sc.pp.neighbors(ad, n_neighbors=n_neighbors, use_rep="X_emb", random_state=seed)
    conn = ad.obsp["connectivities"].tocsr()

    per_type = {}
    for ct in sorted(np.unique(cell_types).tolist()):
        idx = np.where(cell_types == ct)[0]
        sub_conn = conn[idx][:, idx]
        _, comp_labels = connected_components(sub_conn, directed=False)
        largest_cc = int(np.bincount(comp_labels).max())
        per_type[ct] = float(largest_cc / len(idx))

    return float(np.mean(list(per_type.values()))), per_type


def main():
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    adata = sc.read_h5ad(args.input_h5ad)
    validate_obs(adata)
    n_cells = adata.n_obs

    cell_types = np.asarray(adata.obs["CellType"].astype(str))
    batches = np.asarray(adata.obs["batch"].astype(str))
    n_batches = len(np.unique(batches))
    n_cell_types = len(np.unique(cell_types))

    embeddings = {
        "PCA": load_and_validate_embedding(args.pca_emb, n_cells),
        "SimCLR": load_and_validate_embedding(args.simclr_emb, n_cells),
        "VICReg": load_and_validate_embedding(args.vicreg_emb, n_cells),
    }

    metric_names = ["iLISI", "cLISI", "Graph Connectivity"]
    results = {}

    for method, emb in embeddings.items():
        print(f"Computing advanced metrics for {method}...")
        nn = NearestNeighbors(n_neighbors=args.k_lisi + 1, metric="euclidean", n_jobs=-1)
        nn.fit(emb)
        dists, indices = nn.kneighbors(emb)
        knn_dists = dists[:, 1:]
        knn_indices = indices[:, 1:]

        ilisi_cells = compute_lisi_scores(knn_dists, knn_indices, batches, args.perplexity)
        clisi_cells = compute_lisi_scores(knn_dists, knn_indices, cell_types, args.perplexity)

        raw_ilisi = float(np.median(ilisi_cells))
        raw_clisi = float(np.median(clisi_cells))
        scaled_ilisi = float((raw_ilisi - 1.0) / (n_batches - 1))
        scaled_clisi = float((n_cell_types - raw_clisi) / (n_cell_types - 1))

        gc_score, gc_per_type = compute_graph_connectivity(
            emb, cell_types, args.gc_neighbors, args.seed
        )

        results[method] = {
            "iLISI": scaled_ilisi,
            "cLISI": scaled_clisi,
            "Graph Connectivity": gc_score,
            "raw_median_iLISI": raw_ilisi,
            "raw_median_cLISI": raw_clisi,
            "graph_connectivity_per_cell_type": gc_per_type,
        }

    csv_path = args.out_dir / "advanced_metrics.csv"
    with csv_path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["Metric", "PCA", "SimCLR", "VICReg"])
        for metric in metric_names:
            writer.writerow([
                metric,
                f"{results['PCA'][metric]:.6f}",
                f"{results['SimCLR'][metric]:.6f}",
                f"{results['VICReg'][metric]:.6f}",
            ])

    json_payload = {
        "config": {
            "dataset": str(args.input_h5ad),
            "n_cells": int(n_cells),
            "n_batches": int(n_batches),
            "n_cell_types": int(n_cell_types),
            "k_lisi": int(args.k_lisi),
            "perplexity": float(args.perplexity),
            "lisi_metric": "euclidean",
            "lisi_scaled_range": "[0, 1] (higher is better for both iLISI and cLISI)",
            "graph_connectivity_neighbors": int(args.gc_neighbors),
            "random_state": int(args.seed),
        },
        "metrics": results,
    }
    json_path = args.out_dir / "advanced_metrics.json"
    json_path.write_text(json.dumps(json_payload, indent=2) + "\n")

    print("\n=== Advanced Integration & Bio-Conservation Metrics ===")
    header = f"{'Metric':<22}{'PCA':>10}{'SimCLR':>10}{'VICReg':>10}"
    print(header)
    print("-" * len(header))
    for metric in metric_names:
        print(
            f"{metric:<22}"
            f"{results['PCA'][metric]:>10.4f}"
            f"{results['SimCLR'][metric]:>10.4f}"
            f"{results['VICReg'][metric]:>10.4f}"
        )

    print(f"\nSaved CSV: {csv_path}")
    print(f"Saved JSON: {json_path}")


if __name__ == "__main__":
    main()