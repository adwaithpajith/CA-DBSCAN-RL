"""
Full comparison: plain DBSCAN, CVR-DBSCAN, AR-DBSCAN, and our CA-DBSCAN-RL
across the three synthetic 3D benchmarks. Produces:
  - results.csv               (raw NMI/ARI/etc table)
  - comparison_bars.png       (NMI+ARI bar chart, methods x datasets)
  - clusters_grid.png         (3D scatter grid: ground truth + all 4 methods, all 3 datasets)
  - REPORT.md                 (short written summary)
"""
import time
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from datasets import DATASETS
from metrics import score
import baseline_dbscan
import baseline_cvr
from run_real_ar_dbscan import run_real_ar_dbscan
import our_model

SIZES = {
    "fused_shells": dict(n_per=700),
    "multiscale_helix": dict(n_per=700),
    "nested_density_curvature": dict(n_dense=800, n_sparse=250),
}

METHOD_ORDER = ["DBSCAN", "CVR-DBSCAN", "AR-DBSCAN (official)", "CA-DBSCAN-RL (ours)"]


def run_all(seed=0):
    rows = []
    label_grids = {}  # (dataset) -> {"true": y, "DBSCAN": labels, ...}
    point_clouds = {}

    for name, fn in DATASETS.items():
        X, y = fn(**SIZES[name])
        point_clouds[name] = X
        label_grids[name] = {"Ground truth": y}
        print(f"=== {name}  (n={len(X)}) ===")

        t0 = time.time()
        labels, info = baseline_dbscan.run(X)
        dt = time.time() - t0
        s = score(y, labels)
        rows.append({"dataset": name, "method": "DBSCAN", "time_s": dt, **s})
        label_grids[name]["DBSCAN"] = labels
        print("  DBSCAN     ", s, f"{dt:.1f}s")

        t0 = time.time()
        labels, info = baseline_cvr.run(X)
        dt = time.time() - t0
        s = score(y, labels)
        rows.append({"dataset": name, "method": "CVR-DBSCAN", "time_s": dt, **s})
        label_grids[name]["CVR-DBSCAN"] = labels
        print("  CVR-DBSCAN ", s, f"{dt:.1f}s")

        t0 = time.time()
        labels, info = run_real_ar_dbscan(X, y, dataset_name=f"Shape-{name}", seed=seed, verbose=False)
        dt = time.time() - t0
        s = score(y, labels)
        rows.append({"dataset": name, "method": "AR-DBSCAN (official)", "time_s": dt,
                     "n_agents": info["n_agents"], **s})
        label_grids[name]["AR-DBSCAN (official)"] = labels
        print("  AR-DBSCAN (official)  ", s, f"{dt:.1f}s", "agents:", info["n_agents"])

        t0 = time.time()
        labels, info = our_model.run(X, y_true=y, seed=seed)
        dt = time.time() - t0
        s = score(y, labels)
        rows.append({"dataset": name, "method": "CA-DBSCAN-RL (ours)", "time_s": dt,
                     "n_agents": info["n_agents"], "curv_k": info["curv_k"], **s})
        label_grids[name]["CA-DBSCAN-RL (ours)"] = labels
        print("  OURS       ", s, f"{dt:.1f}s", "agents:", info["n_agents"], "curv_k:", info["curv_k"])

    df = pd.DataFrame(rows)
    return df, label_grids, point_clouds


def make_bar_chart(df, path):
    datasets = list(DATASETS.keys())
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    x = np.arange(len(datasets))
    width = 0.2
    for metric, ax in zip(["NMI", "ARI"], axes):
        for i, method in enumerate(METHOD_ORDER):
            vals = [df[(df.dataset == d) & (df.method == method)][metric].values[0] for d in datasets]
            ax.bar(x + (i - 1.5) * width, vals, width, label=method)
        ax.set_xticks(x)
        ax.set_xticklabels(datasets, rotation=15, ha='right')
        ax.set_ylabel(metric)
        ax.set_title(f"{metric} by method and dataset")
        ax.axhline(0, color='k', linewidth=0.5)
    axes[0].legend(loc='upper left', bbox_to_anchor=(0, -0.25), ncol=4)
    plt.tight_layout()
    plt.savefig(path, dpi=130, bbox_inches='tight')
    plt.close()


def make_cluster_grid(label_grids, point_clouds, path):
    datasets = list(DATASETS.keys())
    cols = ["Ground truth"] + METHOD_ORDER
    fig = plt.figure(figsize=(4 * len(cols), 4 * len(datasets)))
    plot_idx = 1
    for name in datasets:
        X = point_clouds[name]
        for col in cols:
            ax = fig.add_subplot(len(datasets), len(cols), plot_idx, projection='3d')
            labels = label_grids[name][col]
            ax.scatter(X[:, 0], X[:, 1], X[:, 2], c=labels, s=2, cmap='tab20')
            if plot_idx <= len(cols):
                ax.set_title(col, fontsize=11)
            if (plot_idx - 1) % len(cols) == 0:
                ax.set_ylabel(name, fontsize=10)
            ax.set_xticks([]); ax.set_yticks([]); ax.set_zticks([])
            plot_idx += 1
    plt.tight_layout()
    plt.savefig(path, dpi=110, bbox_inches='tight')
    plt.close()


if __name__ == "__main__":
    import os
    out_dir = os.path.dirname(os.path.abspath(__file__))
    df, label_grids, point_clouds = run_all()
    df.to_csv(os.path.join(out_dir, "results.csv"), index=False)
    make_bar_chart(df, os.path.join(out_dir, "comparison_bars.png"))
    make_cluster_grid(label_grids, point_clouds, os.path.join(out_dir, "clusters_grid.png"))
    print(df[["dataset", "method", "NMI", "ARI", "n_clusters", "noise_frac", "time_s"]]
          .to_string(index=False))
