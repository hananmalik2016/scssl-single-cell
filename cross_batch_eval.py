import argparse
import csv
import json
from pathlib import Path

import numpy as np
import scanpy as sc
from sklearn.metrics import accuracy_score, f1_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler


def parse_args():
    parser = argparse.ArgumentParser(
        description="Leave-one-batch-out cross-batch KNN evaluation for PCA, SimCLR, and VICReg."
    )
    parser.add_argument("--input-h5ad", type=Path, default=Path("data/pbmc_processed.h5ad"))
    parser.add_argument("--pca-emb", type=Path, default=Path("results/pca_embeddings.npy"))
    parser.add_argument("--simclr-emb", type=Path, default=Path("results/simclr_embeddings.npy"))
    parser.add_argument("--vicreg-emb", type=Path, default=Path("results/vicreg_embeddings.npy"))
    parser.add_argument("--out-dir", type=Path, default=Path("results"))
    parser.add_argument("--knn-k", type=int, default=11)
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


def eval_single_batch(
    emb: np.ndarray,
    cell_types: np.ndarray,
    ref_mask: np.ndarray,
    eval_query_mask: np.ndarray,
    n_neighbors: int,
):
    scaler = StandardScaler()
    x_ref = scaler.fit_transform(emb[ref_mask])
    x_query = scaler.transform(emb[eval_query_mask])

    clf = KNeighborsClassifier(n_neighbors=n_neighbors)
    clf.fit(x_ref, cell_types[ref_mask])
    preds = clf.predict(x_query)
    y_true = cell_types[eval_query_mask]

    return {
        "Accuracy": float(accuracy_score(y_true, preds)),
        "Macro F1": float(f1_score(y_true, preds, average="macro", zero_division=0)),
        "Weighted F1": float(f1_score(y_true, preds, average="weighted", zero_division=0)),
    }


def main():
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    adata = sc.read_h5ad(args.input_h5ad)
    validate_obs(adata)
    n_cells = adata.n_obs

    cell_types = np.asarray(adata.obs["CellType"].astype(str))
    batches = np.asarray(adata.obs["batch"].astype(str))
    unique_batches = sorted(np.unique(batches).tolist())

    embeddings = {
        "PCA": load_and_validate_embedding(args.pca_emb, n_cells),
        "SimCLR": load_and_validate_embedding(args.simclr_emb, n_cells),
        "VICReg": load_and_validate_embedding(args.vicreg_emb, n_cells),
    }

    per_batch_rows = []
    method_scores = {m: {"Accuracy": [], "Macro F1": [], "Weighted F1": []} for m in embeddings}

    for batch_name in unique_batches:
        query_mask = batches == batch_name
        ref_mask = ~query_mask

        query_labels = cell_types[query_mask]
        ref_labels = cell_types[ref_mask]
        query_classes = set(np.unique(query_labels).tolist())
        ref_classes = set(np.unique(ref_labels).tolist())
        missing_classes = sorted(query_classes - ref_classes)

        in_ref_mask = np.isin(cell_types, list(ref_classes))
        eval_query_mask = query_mask & in_ref_mask

        total_query = int(query_mask.sum())
        evaluable_query = int(eval_query_mask.sum())
        excluded_query = total_query - evaluable_query

        batch_info = {
            "batch": batch_name,
            "total_query_cells": total_query,
            "evaluable_query_cells": evaluable_query,
            "excluded_query_cells": excluded_query,
            "n_query_cell_types": len(query_classes),
            "n_ref_cell_types": len(ref_classes),
            "missing_in_ref_cell_types": missing_classes,
            "metrics": {},
        }

        for method, emb in embeddings.items():
            scores = eval_single_batch(emb, cell_types, ref_mask, eval_query_mask, args.knn_k)
            batch_info["metrics"][method] = scores
            for k, v in scores.items():
                method_scores[method][k].append(v)

        per_batch_rows.append(batch_info)

    metric_names = ["Accuracy", "Macro F1", "Weighted F1"]
    aggregates = {}
    for method, scores_dict in method_scores.items():
        aggregates[method] = {}
        for metric in metric_names:
            vals = np.asarray(scores_dict[metric], dtype=np.float64)
            aggregates[method][metric] = {
                "mean": float(np.mean(vals)),
                "std": float(np.std(vals, ddof=1)),
            }

    per_batch_csv = args.out_dir / "cross_batch_per_batch.csv"
    with per_batch_csv.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "batch",
            "total_query_cells",
            "evaluable_query_cells",
            "excluded_query_cells",
            "n_query_cell_types",
            "n_ref_cell_types",
            "method",
            "Accuracy",
            "Macro F1",
            "Weighted F1",
        ])
        for row in per_batch_rows:
            for method in embeddings:
                m = row["metrics"][method]
                writer.writerow([
                    row["batch"],
                    row["total_query_cells"],
                    row["evaluable_query_cells"],
                    row["excluded_query_cells"],
                    row["n_query_cell_types"],
                    row["n_ref_cell_types"],
                    method,
                    f"{m['Accuracy']:.6f}",
                    f"{m['Macro F1']:.6f}",
                    f"{m['Weighted F1']:.6f}",
                ])

    summary_csv = args.out_dir / "cross_batch_summary.csv"
    with summary_csv.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["Metric", "PCA_mean", "PCA_std", "SimCLR_mean", "SimCLR_std", "VICReg_mean", "VICReg_std"])
        for metric in metric_names:
            writer.writerow([
                metric,
                f"{aggregates['PCA'][metric]['mean']:.6f}",
                f"{aggregates['PCA'][metric]['std']:.6f}",
                f"{aggregates['SimCLR'][metric]['mean']:.6f}",
                f"{aggregates['SimCLR'][metric]['std']:.6f}",
                f"{aggregates['VICReg'][metric]['mean']:.6f}",
                f"{aggregates['VICReg'][metric]['std']:.6f}",
            ])

    json_payload = {
        "config": {
            "dataset": str(args.input_h5ad),
            "n_cells": int(n_cells),
            "n_batches": len(unique_batches),
            "knn_n_neighbors": int(args.knn_k),
            "standard_scaler_fit_on_reference_only": True,
            "zero_division": 0,
            "std_ddof": 1,
            "limitation": (
                "PCA, SimCLR, and VICReg were fit/trained unsupervised on all 30,449 cells "
                "including the held-out query batch. Therefore, leave-one-batch-out KNN evaluates "
                "cross-batch label transfer in the learned representation space rather than "
                "inductive generalization to an unseen batch excluded from representation learning."
            ),
        },
        "per_batch": per_batch_rows,
        "aggregate": aggregates,
    }
    json_path = args.out_dir / "cross_batch_evaluation.json"
    json_path.write_text(json.dumps(json_payload, indent=2) + "\n")

    print("=== Per-Batch Metadata Summary ===")
    print(f"{'Held-Out Batch':<22} {'Total':>7} {'Eval':>7} {'Excl':>6} {'Q_Types':>8} {'R_Types':>8}")
    print("-" * 62)
    for row in per_batch_rows:
        print(
            f"{row['batch']:<22} {row['total_query_cells']:>7d} "
            f"{row['evaluable_query_cells']:>7d} {row['excluded_query_cells']:>6d} "
            f"{row['n_query_cell_types']:>8d} {row['n_ref_cell_types']:>8d}"
        )

    print("\n=== Per-Batch KNN Metrics ===")
    print(f"{'Held-Out Batch':<22} {'Method':<8} {'Accuracy':>10} {'Macro F1':>10} {'Weighted F1':>12}")
    print("-" * 66)
    for row in per_batch_rows:
        for method in embeddings:
            m = row["metrics"][method]
            print(
                f"{row['batch']:<22} {method:<8} "
                f"{m['Accuracy']:>10.4f} {m['Macro F1']:>10.4f} {m['Weighted F1']:>12.4f}"
            )

    print("\n=== Aggregate Cross-Batch Results (Mean +- Std across 8 batches) ===")
    print(f"{'Metric':<14} {'PCA':>18} {'SimCLR':>18} {'VICReg':>18}")
    print("-" * 70)
    for metric in metric_names:
        row_str = f"{metric:<14}"
        for method in ("PCA", "SimCLR", "VICReg"):
            mean_v = aggregates[method][metric]["mean"]
            std_v = aggregates[method][metric]["std"]
            row_str += f"{f'{mean_v:.4f} +- {std_v:.4f}':>18}"
        print(row_str)

    print(f"\nSaved per-batch CSV: {per_batch_csv}")
    print(f"Saved summary CSV: {summary_csv}")
    print(f"Saved JSON report: {json_path}")


if __name__ == "__main__":
    main()
