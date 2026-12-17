"""Generate 300 DPI evaluation and cluster interpretation figures for vgsales segmentation."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA

from features import FEATURE_COLS

logger = logging.getLogger(__name__)

# Colorblind-friendly Okabe-Ito inspired palette
CLUSTER_COLORS = [
    "#0072B2",  # Blue
    "#D55E00",  # Vermilion
    "#009E73",  # Bluish green
    "#CC79A7",  # Reddish purple
    "#E69F00",  # Orange
    "#56B4E9",  # Sky blue
    "#F0E442",  # Yellow
    "#332288",  # Indigo
    "#882255",  # Wine
    "#44AA99",  # Teal
]

FEATURE_LABELS = [
    "Title Count\n(log1p)",
    "Total Global\nSales (log1p)",
    "Avg Global\nSales (log1p)",
    "NA Share",
    "EU Share",
    "JP Share",
    "Other Share",
    "Avg Release\nYear",
]


def _configure_matplotlib_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
            "axes.edgecolor": "#333333",
            "axes.linewidth": 0.9,
            "axes.titlesize": 12,
            "axes.titleweight": "bold",
            "axes.labelsize": 10.5,
            "xtick.labelsize": 9.5,
            "ytick.labelsize": 9.5,
            "legend.fontsize": 9,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
        }
    )


def plot_k_selection(
    metrics_summary: dict[str, Any],
    output_path: Path,
) -> Path:
    """Create 2-panel Elbow (WSSSE) & Silhouette comparison figure at 300 DPI."""
    _configure_matplotlib_style()

    sweep = pd.DataFrame(metrics_summary["sweep_results"])
    legacy = metrics_summary["legacy_baseline"]
    winner = metrics_summary["winner"]

    series_specs = [
        ("KMeans", "log1p_scaled", "KMeans (log1p)", "#0072B2", "o", "-"),
        ("KMeans", "raw_scaled", "KMeans (raw)", "#E69F00", "s", "--"),
        ("BisectingKMeans", "log1p_scaled", "BisectingKMeans (log1p)", "#009E73", "^", "-."),
        ("GaussianMixture", "log1p_scaled", "GaussianMixture (log1p)", "#CC79A7", "D", ":"),
    ]

    fig, (ax_elbow, ax_sil) = plt.subplots(1, 2, figsize=(14.5, 5.8), dpi=300)

    # Left panel: WSSSE Elbow Curve
    for algo, mode, label, color, marker, ls in series_specs:
        if algo == "GaussianMixture":
            continue
        sub = sweep[(sweep["algorithm"] == algo) & (sweep["transform_mode"] == mode)].sort_values("k")
        ax_elbow.plot(
            sub["k"],
            sub["wssse"],
            label=label,
            color=color,
            marker=marker,
            linestyle=ls,
            linewidth=2.0,
            markersize=6.5,
        )

    ax_elbow.axvline(
        winner["k"],
        color="#D55E00",
        linestyle="--",
        linewidth=1.3,
        alpha=0.8,
        label=f"Selected k = {winner['k']}",
    )
    ax_elbow.set_title("A. Within-Cluster Sum of Squared Errors (Elbow)")
    ax_elbow.set_xlabel("Number of Clusters (k)")
    ax_elbow.set_ylabel("WSSSE (Training Cost)")
    ax_elbow.set_xticks(range(2, 11))
    ax_elbow.grid(True, linestyle="--", alpha=0.35)
    ax_elbow.legend(frameon=True, facecolor="white", framealpha=0.92, loc="upper right")

    # Right panel: Silhouette Score Comparison
    for algo, mode, label, color, marker, ls in series_specs:
        sub = sweep[(sweep["algorithm"] == algo) & (sweep["transform_mode"] == mode)].sort_values("k")
        sub = sub.dropna(subset=["silhouette"])
        ax_sil.plot(
            sub["k"],
            sub["silhouette"],
            label=label,
            color=color,
            marker=marker,
            linestyle=ls,
            linewidth=2.0,
            markersize=6.5,
        )

    ax_sil.axhline(
        legacy["silhouette"],
        color="#555555",
        linestyle="--",
        linewidth=1.5,
        label=f"Legacy Baseline (StringIndexer, k={legacy['k']}: {legacy['silhouette']:.3f})",
    )

    # Highlight winning point
    win_k = winner["k"]
    win_sil = winner["silhouette"]
    ax_sil.scatter(
        [win_k],
        [win_sil],
        s=150,
        facecolors="none",
        edgecolors="#D55E00",
        linewidths=2.2,
        zorder=6,
    )

    # Place annotation cleanly in open whitespace below the KMeans/BKM curves
    ax_sil.set_ylim(0.04, 0.55)
    ax_sil.annotate(
        f"Winner: {winner['algorithm']}\nk={win_k}, Sil={win_sil:.3f}",
        xy=(win_k, win_sil),
        xytext=(max(2.2, win_k - 1.5), 0.25),
        fontsize=8.8,
        fontweight="bold",
        color="#B84A00",
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "#FFF8F0", "edgecolor": "#D55E00", "alpha": 0.96},
        arrowprops={"arrowstyle": "->", "color": "#D55E00", "lw": 1.3, "connectionstyle": "arc3,rad=-0.12"},
        zorder=7,
    )

    ax_sil.set_title("B. Silhouette Score Across Algorithms & Transformations")
    ax_sil.set_xlabel("Number of Clusters (k)")
    ax_sil.set_ylabel("Silhouette Score (Squared Euclidean)")
    ax_sil.set_xticks(range(2, 11))
    ax_sil.grid(True, linestyle="--", alpha=0.35)
    ax_sil.legend(
        frameon=True,
        facecolor="white",
        framealpha=0.95,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.15),
        ncol=2,
        fontsize=8.6,
    )
    ax_elbow.legend(
        frameon=True,
        facecolor="white",
        framealpha=0.95,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.15),
        ncol=2,
        fontsize=8.6,
    )

    fig.suptitle(
        "PySpark MLlib Model Selection: Behavioral log1p vs Raw Scaling vs Legacy Baseline",
        fontsize=13.5,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout(rect=[0, 0.08, 1, 0.95])
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved K selection figure to %s", output_path)
    return output_path


def plot_pca_clusters_2d(
    segments_pdf: pd.DataFrame,
    metrics_summary: dict[str, Any],
    output_path: Path,
) -> Path:
    """Create 2D PCA projection of winning clusters on log1p_scaled features at 300 DPI."""
    _configure_matplotlib_style()

    z_cols = [f"z_{c}" for c in FEATURE_COLS]
    X = segments_pdf[z_cols].to_numpy(dtype=float)

    pca = PCA(n_components=2, random_state=42)
    coords = pca.fit_transform(X)
    var_ratio = pca.explained_variance_ratio_ * 100.0

    plot_df = segments_pdf.copy()
    plot_df["pc1"] = coords[:, 0]
    plot_df["pc2"] = coords[:, 1]

    winner = metrics_summary["winner"]
    clusters = sorted(plot_df["cluster"].unique())

    fig, ax = plt.subplots(figsize=(10.5, 7.2), dpi=300)

    for idx, cid in enumerate(clusters):
        color = CLUSTER_COLORS[idx % len(CLUSTER_COLORS)]
        sub = plot_df[plot_df["cluster"] == cid]
        ax.scatter(
            sub["pc1"],
            sub["pc2"],
            s=46,
            alpha=0.78,
            color=color,
            edgecolors="white",
            linewidths=0.5,
            label=f"Cluster {cid} (n={len(sub)})",
            zorder=3,
        )

        # Plot cluster centroid in PCA space
        cx = float(sub["pc1"].mean())
        cy = float(sub["pc2"].mean())
        ax.scatter(
            [cx],
            [cy],
            s=230,
            marker="*",
            color=color,
            edgecolors="black",
            linewidths=1.1,
            zorder=5,
        )
        ax.annotate(
            f"C{cid}",
            xy=(cx, cy),
            xytext=(8, 8),
            textcoords="offset points",
            fontsize=9.5,
            fontweight="bold",
            color="#111111",
            bbox={"boxstyle": "round,pad=0.22", "facecolor": "white", "edgecolor": color, "alpha": 0.9},
            zorder=6,
        )

    # Annotate top-selling representative segment per cluster with gentle non-overlapping offsets
    offsets = [(10, -14), (10, 10), (-95, 10), (-95, -14), (10, 14), (-90, 14)]
    for idx, cid in enumerate(clusters):
        sub = plot_df[plot_df["cluster"] == cid]
        top_row = sub.sort_values("total_global_sales", ascending=False).iloc[0]
        dx, dy = offsets[idx % len(offsets)]
        ax.annotate(
            f"{top_row['Platform']}/{top_row['Genre']}",
            xy=(top_row["pc1"], top_row["pc2"]),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=8.0,
            color="#333333",
            bbox={"boxstyle": "round,pad=0.18", "facecolor": "#FAFAFA", "edgecolor": "#CCCCCC", "alpha": 0.85},
            arrowprops={"arrowstyle": "-", "color": "#888888", "lw": 0.7},
            zorder=4,
        )

    ax.axhline(0, color="#BBBBBB", linestyle=":", linewidth=0.9, zorder=1)
    ax.axvline(0, color="#BBBBBB", linestyle=":", linewidth=0.9, zorder=1)
    ax.set_xlabel(f"Principal Component 1 ({var_ratio[0]:.1f}% Explained Variance)")
    ax.set_ylabel(f"Principal Component 2 ({var_ratio[1]:.1f}% Explained Variance)")
    ax.set_title(
        f"2D PCA Projection of Winning Clusters: {winner['algorithm']} (k={winner['k']}, log1p_scaled)\n"
        f"Total Variance Explained by PC1+PC2: {var_ratio.sum():.1f}% | Silhouette: {winner['silhouette']:.4f}"
    )
    ax.grid(True, linestyle="--", alpha=0.3)
    ax.legend(
        title="Market Segments",
        title_fontsize=9.5,
        frameon=True,
        facecolor="white",
        framealpha=0.92,
        loc="best",
    )

    fig.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved 2D PCA cluster figure to %s", output_path)
    return output_path


def plot_cluster_profiles_heatmap(
    segments_pdf: pd.DataFrame,
    metrics_summary: dict[str, Any],
    output_path: Path,
) -> Path:
    """Create standardized z-score heatmap of winning cluster profiles across all 8 behavioral features."""
    _configure_matplotlib_style()

    z_cols = [f"z_{c}" for c in FEATURE_COLS]
    clusters = sorted(segments_pdf["cluster"].unique())
    z_matrix = (
        segments_pdf.groupby("cluster")[z_cols]
        .mean()
        .loc[clusters]
        .to_numpy(dtype=float)
    )
    counts = segments_pdf.groupby("cluster").size().loc[clusters].to_dict()

    max_abs = max(1.8, float(np.ceil(np.max(np.abs(z_matrix)) * 10) / 10.0))
    vmax = min(max_abs, 2.5)
    vmin = -vmax

    fig, ax = plt.subplots(figsize=(11.8, max(4.6, 0.95 * len(clusters) + 2.0)), dpi=300)
    im = ax.imshow(z_matrix, cmap="RdBu_r", vmin=vmin, vmax=vmax, aspect="auto")

    # Annotate each cell with its exact z-score
    for r in range(z_matrix.shape[0]):
        for c in range(z_matrix.shape[1]):
            val = z_matrix[r, c]
            norm_val = abs(val) / vmax
            text_color = "white" if norm_val > 0.58 else "#111111"
            ax.text(
                c,
                r,
                f"{val:+.2f}",
                ha="center",
                va="center",
                fontsize=9.5,
                fontweight="bold" if norm_val > 0.5 else "normal",
                color=text_color,
            )

    y_labels = [f"Cluster {cid} (n={counts[cid]})" for cid in clusters]
    ax.set_yticks(range(len(clusters)))
    ax.set_yticklabels(y_labels, fontweight="bold")
    ax.set_xticks(range(len(FEATURE_LABELS)))
    ax.set_xticklabels(FEATURE_LABELS, rotation=22, ha="right")

    # Subtle cell grid borders
    ax.set_xticks(np.arange(-0.5, len(FEATURE_LABELS), 1), minor=True)
    ax.set_yticks(np.arange(-0.5, len(clusters), 1), minor=True)
    ax.grid(which="minor", color="white", linestyle="-", linewidth=1.6)
    ax.tick_params(which="minor", bottom=False, left=False)

    cbar = fig.colorbar(im, ax=ax, fraction=0.032, pad=0.03)
    cbar.set_label("Mean Standardized Feature Z-Score (vs. Segment Population)", fontsize=9.5)

    winner = metrics_summary["winner"]
    ax.set_title(
        f"Cluster Behavioral Profiles Heatmap — {winner['algorithm']} (k={winner['k']}, log1p_scaled)\n"
        "Positive (Red) = Above Market Mean | Negative (Blue) = Below Market Mean",
        pad=12,
    )

    fig.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved cluster profile heatmap to %s", output_path)
    return output_path


def generate_all_visualizations(
    metrics_summary: dict[str, Any],
    segments_pdf: pd.DataFrame,
    figures_dir: str | Path = "reports/figures",
) -> dict[str, str]:
    """Generate all three 300 DPI figures and return their file paths."""
    fig_dir = Path(figures_dir)
    fig_dir.mkdir(parents=True, exist_ok=True)

    p1 = plot_k_selection(metrics_summary, fig_dir / "k_selection_elbow_silhouette.png")
    p2 = plot_pca_clusters_2d(segments_pdf, metrics_summary, fig_dir / "pca_clusters_2d.png")
    p3 = plot_cluster_profiles_heatmap(
        segments_pdf, metrics_summary, fig_dir / "cluster_profiles_heatmap.png"
    )
    return {
        "k_selection_elbow_silhouette": str(p1),
        "pca_clusters_2d": str(p2),
        "cluster_profiles_heatmap": str(p3),
    }
