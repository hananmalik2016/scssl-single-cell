import argparse
import gzip
import json
from pathlib import Path

import numpy as np
import pandas as pd
import scanpy as sc
import scipy.io
import scipy.sparse as sps


def parse_args():
    parser = argparse.ArgumentParser(description="Load and preprocess SCP424 PBMC dataset per scSSL-Bench.")
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw/SCP424"))
    parser.add_argument("--out-h5ad", type=Path, default=Path("data/pbmc_processed.h5ad"))
    parser.add_argument("--out-summary", type=Path, default=Path("data/pbmc_summary.json"))
    parser.add_argument("--target-sum", type=float, default=1e4)
    parser.add_argument("--n-hvgs", type=int, default=4000)
    parser.add_argument("--batch-key", type=str, default="Method", choices=["Method", "protocol", "Experiment"])
    return parser.parse_args()


def load_scp424_pbmc(raw_dir: Path) -> sc.AnnData:
    meta_path = raw_dir / "metadata" / "meta.txt"
    cells_path = raw_dir / "other" / "cells.umi.new.txt"
    genes_path = raw_dir / "other" / "genes.umi.txt"
    counts_path = raw_dir / "other" / "counts.umi.txt.gz"

    meta = pd.read_csv(meta_path, sep="\t").iloc[1:].reset_index(drop=True)
    cells_umi = cells_path.read_text().splitlines()
    genes_umi = genes_path.read_text().splitlines()

    cell_to_col = {name: idx for idx, name in enumerate(cells_umi)}
    keep = meta["NAME"].isin(cell_to_col) & (meta["CellType"] != "Unassigned")
    meta = meta.loc[keep].reset_index(drop=True)
    col_indices = [cell_to_col[name] for name in meta["NAME"]]

    with gzip.open(counts_path, "rb") as f:
        counts = scipy.io.mmread(f).tocsc()[:, col_indices].T.tocsr()

    adata = sc.AnnData(X=counts.astype(np.float32))
    adata.obs_names = pd.Index(meta["NAME"].astype(str).values, name="cell_id")
    adata.var_names = pd.Index(genes_umi, name="gene_id")
    adata.var["ensembl_id"] = [g.split("_", 1)[0] for g in genes_umi]
    adata.var["gene_symbol"] = [g.split("_", 1)[1] if "_" in g else g for g in genes_umi]

    adata.obs["CellType"] = pd.Categorical(meta["CellType"].astype(str))
    adata.obs["Method"] = pd.Categorical(meta["Method"].astype(str))
    adata.obs["Experiment"] = pd.Categorical(meta["Experiment"].astype(str))
    protocol = meta["Method"].replace({
        "10x Chromium (v2) A": "10x Chromium (v2)",
        "10x Chromium (v2) B": "10x Chromium (v2)",
    })
    adata.obs["protocol"] = pd.Categorical(protocol.astype(str))
    adata.obs["nGene"] = pd.to_numeric(meta["nGene"]).values
    adata.obs["nUMI"] = pd.to_numeric(meta["nUMI"]).values
    adata.obs["percent_mito"] = pd.to_numeric(meta["percent.mito"]).values
    adata.obs["Cluster"] = pd.Categorical(meta["Cluster"].astype(str))

    adata.layers["counts"] = sps.csr_matrix(counts, dtype=np.int32)
    return adata


def main():
    args = parse_args()
    adata = load_scp424_pbmc(args.raw_dir)
    n_cells_raw, n_genes_raw = adata.shape

    adata.obs["batch"] = adata.obs[args.batch_key].copy()

    sc.pp.normalize_total(adata, target_sum=args.target_sum)
    sc.pp.log1p(adata)
    sc.pp.highly_variable_genes(
        adata,
        n_top_genes=args.n_hvgs,
        batch_key="batch",
        subset=True,
    )

    adata.uns["source"] = "Broad Single Cell Portal SCP424 (Ding et al. 2020)"
    adata.uns["preprocessing"] = {
        "target_sum": args.target_sum,
        "log1p": True,
        "n_hvgs": int(adata.n_vars),
        "batch_key": args.batch_key,
        "n_cells_before_hvg": int(n_cells_raw),
        "n_genes_before_hvg": int(n_genes_raw),
    }

    args.out_h5ad.parent.mkdir(parents=True, exist_ok=True)
    args.out_summary.parent.mkdir(parents=True, exist_ok=True)
    adata.write_h5ad(args.out_h5ad)

    batch_counts = adata.obs["batch"].value_counts().to_dict()
    protocol_counts = adata.obs["protocol"].value_counts().to_dict()
    experiment_counts = adata.obs["Experiment"].value_counts().to_dict()
    celltype_counts = adata.obs["CellType"].value_counts().to_dict()

    summary = {
        "source": adata.uns["source"],
        "output_h5ad": str(args.out_h5ad),
        "n_cells": int(adata.n_obs),
        "n_genes": int(adata.n_vars),
        "n_genes_original": int(n_genes_raw),
        "n_batches": int(adata.obs["batch"].nunique()),
        "batch_key": args.batch_key,
        "n_protocols": int(adata.obs["protocol"].nunique()),
        "n_experiments": int(adata.obs["Experiment"].nunique()),
        "n_cell_types": int(adata.obs["CellType"].nunique()),
        "has_raw_counts_layer": "counts" in adata.layers,
        "preprocessing": adata.uns["preprocessing"],
        "batch_counts": {str(k): int(v) for k, v in batch_counts.items()},
        "protocol_counts": {str(k): int(v) for k, v in protocol_counts.items()},
        "experiment_counts": {str(k): int(v) for k, v in experiment_counts.items()},
        "cell_type_counts": {str(k): int(v) for k, v in celltype_counts.items()},
    }
    args.out_summary.write_text(json.dumps(summary, indent=2) + "\n")

    print(f"Cells: {summary['n_cells']}")
    print(f"Genes: {summary['n_genes']} (from {summary['n_genes_original']})")
    print(f"Batches ({args.batch_key}): {summary['n_batches']}")
    print(f"Protocols (unified): {summary['n_protocols']}")
    print(f"Experiments (patients): {summary['n_experiments']}")
    print(f"Cell types: {summary['n_cell_types']}")
    print(f"Saved AnnData: {args.out_h5ad}")
    print(f"Saved summary: {args.out_summary}")


if __name__ == "__main__":
    main()
