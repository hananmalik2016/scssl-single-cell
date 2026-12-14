import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def parse_args():
    parser = argparse.ArgumentParser(description="Consolidate metrics and generate comparison plots.")
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--plots-dir", type=Path, default=Path("results/plots"))
    return parser.parse_args()


def read_metric_csv(path: Path) -> dict[str, dict[str, float]]:
    data = {}
    with path.open("r", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            metric = row["Metric"]
            data[metric] = {k: float(v) for k, v in row.items() if k != "Metric"}
    return data


def read_per_batch_csv(path: Path) -> list[dict]:
    rows = []
    with path.open("r", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append({
                "batch": row["batch"],
                "method": row["method"],
                "Accuracy": float(row["Accuracy"]),
                "Macro F1": float(row["Macro F1"]),
                "Weighted F1": float(row["Weighted F1"]),
            })
    return rows


def plot_benchmark_overview(eval_m: dict, cb_m: dict, adv_m: dict, out_path: Path):
    methods = ["PCA", "SimCLR", "VICReg"]
    colors = ["#5B7C99", "#2A9D8F", "#E76F51"]
    x = np.arange(3)
    width = 0.25

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6), dpi=220)

    # Panel 1: In-Distribution KNN
    p1_metrics = ["Accuracy", "Macro F1", "Weighted F1"]
    for idx, m in enumerate(methods):
        vals = [eval_m[met][m] for met in p1_metrics]
        bars = axes[0].bar(x + (idx - 1) * width, vals, width, label=m, color=colors[idx])
        for b in bars:
            axes[0].text(
                b.get_x() + b.get_width() / 2,
                b.get_height() + 0.012,
                f"{b.get_height():.3f}",
                ha="center",
                va="bottom",
                fontsize=7,
            )
    axes[0].set_title("In-Distribution Classification (KNN)")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(p1_metrics)
    axes[0].set_ylim(0, 1.06)
    axes[0].set_ylabel("Score")
    axes[0].grid(axis="y", linestyle="--", alpha=0.35)

    # Panel 2: Cross-Batch KNN (Mean +- Std across 8 batches)
    p2_metrics = ["Accuracy", "Macro F1", "Weighted F1"]
    for idx, m in enumerate(methods):
        means = [cb_m[met][f"{m}_mean"] for met in p2_metrics]
        stds = [cb_m[met][f"{m}_std"] for met in p2_metrics]
        axes[1].bar(
            x + (idx - 1) * width,
            means,
            width,
            yerr=stds,
            capsize=3,
            label=m,
            color=colors[idx],
            error_kw={"elinewidth": 1.0, "alpha": 0.8},
        )
    axes[1].set_title("Cross-Batch Label Transfer (8 Batches)")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(p2_metrics)
    axes[1].set_ylim(0, 1.08)
    axes[1].grid(axis="y", linestyle="--", alpha=0.35)

    # Panel 3: Integration & Graph Structure
    p3_labels = ["cLISI\n(Bio Purity)", "Graph\nConnectivity", "1 - Batch ASW\n(Mixing)"]
    for idx, m in enumerate(methods):
        vals = [
            adv_m["cLISI"][m],
            adv_m["Graph Connectivity"][m],
            1.0 - eval_m["Batch silhouette"][m],
        ]
        bars = axes[2].bar(x + (idx - 1) * width, vals, width, label=m, color=colors[idx])
        for b in bars:
            axes[2].text(
                b.get_x() + b.get_width() / 2,
                b.get_height() + 0.012,
                f"{b.get_height():.3f}",
                ha="center",
                va="bottom",
                fontsize=7,
            )
    axes[2].set_title("Bio-Conservation & Batch Mixing")
    axes[2].set_xticks(x)
    axes[2].set_xticklabels(p3_labels)
    axes[2].set_ylim(0, 1.08)
    axes[2].grid(axis="y", linestyle="--", alpha=0.35)
    axes[2].legend(loc="lower right", frameon=True, fontsize=8.5)

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_cross_batch_breakdown(per_batch: list[dict], out_path: Path):
    batches = sorted(list({r["batch"] for r in per_batch}))
    methods = ["PCA", "SimCLR", "VICReg"]
    colors = ["#5B7C99", "#2A9D8F", "#E76F51"]
    x = np.arange(len(batches))
    width = 0.26

    lookup = {(r["batch"], r["method"]): r for r in per_batch}
    fig, axes = plt.subplots(2, 1, figsize=(12, 7.2), dpi=220, sharex=True)

    for panel_idx, metric in enumerate(["Accuracy", "Macro F1"]):
        ax = axes[panel_idx]
        for idx, m in enumerate(methods):
            vals = [lookup[(b, m)][metric] for b in batches]
            ax.bar(x + (idx - 1) * width, vals, width, label=m, color=colors[idx])
        ax.set_ylabel(f"Cross-Batch {metric}")
        ax.set_ylim(0, 1.05)
        ax.grid(axis="y", linestyle="--", alpha=0.35)
        if panel_idx == 0:
            ax.set_title("Leave-One-Batch-Out KNN Performance by Held-Out Protocol")
            ax.legend(loc="lower right", ncol=3, frameon=True, fontsize=9)

    axes[1].set_xticks(x)
    axes[1].set_xticklabels(batches, rotation=25, ha="right")
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_tradeoff(eval_m: dict, adv_m: dict, out_path: Path):
    methods = ["PCA", "SimCLR", "VICReg"]
    colors = ["#5B7C99", "#2A9D8F", "#E76F51"]

    fig, ax = plt.subplots(figsize=(6.8, 5.2), dpi=220)
    for idx, m in enumerate(methods):
        # X-axis: Batch Mixing Proxy = 1 - Batch ASW; Y-axis: Bio Conservation = mean(Accuracy, cLISI, Graph Connectivity)
        batch_mixing = 1.0 - eval_m["Batch silhouette"][m]
        bio_score = float(np.mean([
            eval_m["Accuracy"][m],
            adv_m["cLISI"][m],
            adv_m["Graph Connectivity"][m],
        ]))
        ax.scatter(
            batch_mixing,
            bio_score,
            s=180,
            color=colors[idx],
            edgecolors="black",
            linewidths=0.8,
            zorder=4,
            label=m,
        )
        ax.annotate(
            f"{m}\n(Bio={bio_score:.3f}, Mix={batch_mixing:.3f})",
            (batch_mixing, bio_score),
            textcoords="offset points",
            xytext=(8, -4),
            fontsize=8.5,
        )

    ax.set_title("Biological Conservation vs. Batch Mixing Trade-Off")
    ax.set_xlabel("Batch Mixing Score (1 - Batch Silhouette)")
    ax.set_ylabel("Mean Bio-Conservation Score (KNN Acc, cLISI, GC)")
    ax.set_xlim(0.90, 0.99)
    ax.set_ylim(0.88, 0.94)
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(loc="lower left", frameon=True)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def main():
    args = parse_args()
    args.plots_dir.mkdir(parents=True, exist_ok=True)

    eval_m = read_metric_csv(args.results_dir / "evaluation_metrics.csv")
    cb_m = read_metric_csv(args.results_dir / "cross_batch_summary.csv")
    adv_m = read_metric_csv(args.results_dir / "advanced_metrics.csv")
    per_batch = read_per_batch_csv(args.results_dir / "cross_batch_per_batch.csv")

    consolidated_csv = args.results_dir / "final_comparison.csv"
    rows = [
        ("In-Dist Accuracy", f"{eval_m['Accuracy']['PCA']:.4f}", f"{eval_m['Accuracy']['SimCLR']:.4f}", f"{eval_m['Accuracy']['VICReg']:.4f}"),
        ("In-Dist Macro F1", f"{eval_m['Macro F1']['PCA']:.4f}", f"{eval_m['Macro F1']['SimCLR']:.4f}", f"{eval_m['Macro F1']['VICReg']:.4f}"),
        ("In-Dist Weighted F1", f"{eval_m['Weighted F1']['PCA']:.4f}", f"{eval_m['Weighted F1']['SimCLR']:.4f}", f"{eval_m['Weighted F1']['VICReg']:.4f}"),
        ("Cross-Batch Accuracy", f"{cb_m['Accuracy']['PCA_mean']:.4f} +- {cb_m['Accuracy']['PCA_std']:.4f}", f"{cb_m['Accuracy']['SimCLR_mean']:.4f} +- {cb_m['Accuracy']['SimCLR_std']:.4f}", f"{cb_m['Accuracy']['VICReg_mean']:.4f} +- {cb_m['Accuracy']['VICReg_std']:.4f}"),
        ("Cross-Batch Macro F1", f"{cb_m['Macro F1']['PCA_mean']:.4f} +- {cb_m['Macro F1']['PCA_std']:.4f}", f"{cb_m['Macro F1']['SimCLR_mean']:.4f} +- {cb_m['Macro F1']['SimCLR_std']:.4f}", f"{cb_m['Macro F1']['VICReg_mean']:.4f} +- {cb_m['Macro F1']['VICReg_std']:.4f}"),
        ("Cross-Batch Weighted F1", f"{cb_m['Weighted F1']['PCA_mean']:.4f} +- {cb_m['Weighted F1']['PCA_std']:.4f}", f"{cb_m['Weighted F1']['SimCLR_mean']:.4f} +- {cb_m['Weighted F1']['SimCLR_std']:.4f}", f"{cb_m['Weighted F1']['VICReg_mean']:.4f} +- {cb_m['Weighted F1']['VICReg_std']:.4f}"),
        ("Cell-Type Silhouette", f"{eval_m['Cell-type silhouette']['PCA']:.4f}", f"{eval_m['Cell-type silhouette']['SimCLR']:.4f}", f"{eval_m['Cell-type silhouette']['VICReg']:.4f}"),
        ("Batch Silhouette", f"{eval_m['Batch silhouette']['PCA']:.4f}", f"{eval_m['Batch silhouette']['SimCLR']:.4f}", f"{eval_m['Batch silhouette']['VICReg']:.4f}"),
        ("iLISI (scaled)", f"{adv_m['iLISI']['PCA']:.4f}", f"{adv_m['iLISI']['SimCLR']:.4f}", f"{adv_m['iLISI']['VICReg']:.4f}"),
        ("cLISI (scaled)", f"{adv_m['cLISI']['PCA']:.4f}", f"{adv_m['cLISI']['SimCLR']:.4f}", f"{adv_m['cLISI']['VICReg']:.4f}"),
        ("Graph Connectivity", f"{adv_m['Graph Connectivity']['PCA']:.4f}", f"{adv_m['Graph Connectivity']['SimCLR']:.4f}", f"{adv_m['Graph Connectivity']['VICReg']:.4f}"),
    ]

    with consolidated_csv.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["Metric", "PCA", "SimCLR", "VICReg"])
        writer.writerows(rows)

    plot_benchmark_overview(eval_m, cb_m, adv_m, args.plots_dir / "benchmark_overview.png")
    plot_cross_batch_breakdown(per_batch, args.plots_dir / "cross_batch_breakdown.png")
    plot_tradeoff(eval_m, adv_m, args.plots_dir / "bio_vs_batch_tradeoff.png")

    print(f"Saved consolidated CSV: {consolidated_csv}")
    print(f"Saved plots in: {args.plots_dir}/")


if __name__ == "__main__":
    main()