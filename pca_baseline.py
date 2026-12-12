import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import scanpy as sc
from sklearn.decomposition import PCA


def parse_args():
    parser = argparse.ArgumentParser(description="PCA baseline on preprocessed PBMC data.")
    parser.add_argument("--input-h5ad", type=Path, default=Path("data/pbmc_processed.h5ad"))
    parser.add_argument("--out-dir", type=Path, default=Path("results"))
    parser.add_argument("--n-components", type=int, default=64)
    parser.add_argument("--n-neighbors", type=int, default=15)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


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


def main():
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    adata = sc.read_h5ad(args.input_h5ad)
    x = adata.X.toarray() if hasattr(adata.X, "toarray") else np.asarray(adata.X)
    x = np.asarray(x, dtype=np.float32)

    pca = PCA(n_components=args.n_components, random_state=args.seed)
    embeddings = pca.fit_transform(x).astype(np.float32)

    evr = pca.explained_variance_ratio_
    cum_evr = np.cumsum(evr)

    np.save(args.out_dir / "pca_embeddings.npy", embeddings)

    adata.obsm["X_pca"] = embeddings
    sc.pp.neighbors(adata, n_neighbors=args.n_neighbors, use_rep="X_pca", random_state=args.seed)
    sc.tl.umap(adata, random_state=args.seed)
    umap_coords = adata.obsm["X_umap"].astype(np.float32)
    np.save(args.out_dir / "pca_umap_coords.npy", umap_coords)

    plot_umap(umap_coords, adata.obs["CellType"], "PCA (64D) UMAP - CellType", args.out_dir / "pca_umap_celltype.png")
    plot_umap(umap_coords, adata.obs["batch"], "PCA (64D) UMAP - batch", args.out_dir / "pca_umap_batch.png")
    plot_umap(umap_coords, adata.obs["protocol"], "PCA (64D) UMAP - protocol", args.out_dir / "pca_umap_protocol.png")

    variance_info = {
        "n_cells": int(embeddings.shape[0]),
        "n_components": int(args.n_components),
        "seed": int(args.seed),
        "n_neighbors": int(args.n_neighbors),
        "total_explained_variance_ratio": float(cum_evr[-1]),
        "explained_variance_ratio": [float(v) for v in evr],
        "cumulative_explained_variance_ratio": [float(v) for v in cum_evr],
    }
    (args.out_dir / "pca_explained_variance.json").write_text(json.dumps(variance_info, indent=2) + "\n")

    print(f"PCA embeddings shape: {embeddings.shape}")
    print(f"Explained variance ratio (64 PCs): {np.array2string(evr, precision=6, suppress_small=True)}")
    print(f"Cumulative explained variance (64 PCs): {np.array2string(cum_evr, precision=6, suppress_small=True)}")
    print(f"Total explained variance (64 PCs): {cum_evr[-1]:.6f} ({cum_evr[-1] * 100:.2f}%)")


if __name__ == "__main__":
    main()
