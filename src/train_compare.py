"""Model comparison, multi-seed stability evaluation, and MLflow tracking for vgsales segmentation."""

from __future__ import annotations

import itertools
import json
import logging
import os
from pathlib import Path
from typing import Any

os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")
os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

import mlflow
import numpy as np
import pandas as pd
from pyspark.ml.clustering import BisectingKMeans, GaussianMixture, KMeans
from pyspark.ml.evaluation import ClusteringEvaluator
from pyspark.ml.functions import array_to_vector, vector_to_array
from pyspark.sql import DataFrame, functions as F
from sklearn.metrics import adjusted_rand_score

from features import FEATURE_COLS, LOG1P_FEATURE_COLS

logger = logging.getLogger(__name__)

STABILITY_SEEDS: list[int] = [42, 7, 123, 2024, 999]
K_VALUES: list[int] = list(range(2, 11))


def _build_estimator(algorithm: str, k: int, seed: int):
    if algorithm == "KMeans":
        return KMeans(k=k, seed=seed, featuresCol="features", predictionCol="prediction")
    if algorithm == "BisectingKMeans":
        return BisectingKMeans(k=k, seed=seed, featuresCol="features", predictionCol="prediction")
    if algorithm == "GaussianMixture":
        return GaussianMixture(k=k, seed=seed, featuresCol="features", predictionCol="prediction")
    raise ValueError(f"Unsupported clustering algorithm: {algorithm}")


def _prepare_df_for_algorithm(df: DataFrame, algorithm: str) -> DataFrame:
    """Apply an exact Euclidean isometry (+1.0 shift) for BisectingKMeans.

    Apache Spark's BisectingKMeans splits a cluster center using a perturbation proportional
    to the center's norm. When StandardScaler(withMean=True) centers the dataset at the origin
    (root center norm == 0), BisectingKMeans cannot split the root cluster (SPARK-21277).
    Adding a constant vector (+1.0 per dimension) preserves all pairwise Euclidean distances,
    WSSSE, and Silhouette scores exactly while giving the root center non-zero norm.
    """
    if algorithm != "BisectingKMeans":
        return df
    return df.withColumn(
        "features",
        array_to_vector(F.transform(vector_to_array(F.col("features")), lambda x: x + F.lit(1.0))),
    )


def _evaluate_single_run(
    df: DataFrame,
    algorithm: str,
    k: int,
    transform_mode: str,
    seed: int = 42,
    evaluator: ClusteringEvaluator | None = None,
) -> tuple[dict[str, Any], DataFrame]:
    """Fit one clustering model, evaluate metrics, and return metrics + predictions DataFrame."""
    if evaluator is None:
        evaluator = ClusteringEvaluator(
            featuresCol="features",
            predictionCol="prediction",
            metricName="silhouette",
            distanceMeasure="squaredEuclidean",
        )

    algo_df = _prepare_df_for_algorithm(df, algorithm)
    estimator = _build_estimator(algorithm, k=k, seed=seed)
    model = estimator.fit(algo_df)
    predictions = model.transform(algo_df)

    size_rows = predictions.groupBy("prediction").count().orderBy("prediction").collect()
    cluster_sizes = {str(int(row["prediction"])): int(row["count"]) for row in size_rows}
    counts = list(cluster_sizes.values())
    n_active = len(counts)

    silhouette: float | None = None
    if n_active >= 2:
        silhouette = round(float(evaluator.evaluate(predictions)), 4)

    wssse: float | None = None
    log_likelihood: float | None = None
    if algorithm in ("KMeans", "BisectingKMeans"):
        wssse = round(float(model.summary.trainingCost), 4)
    elif algorithm == "GaussianMixture":
        log_likelihood = round(float(model.summary.logLikelihood), 4)

    metrics = {
        "run_name": f"{algorithm}_{transform_mode}_k{k}_seed{seed}",
        "algorithm": algorithm,
        "transform_mode": transform_mode,
        "k": int(k),
        "seed": int(seed),
        "n_active_clusters": int(n_active),
        "silhouette": silhouette,
        "wssse": wssse,
        "log_likelihood": log_likelihood,
        "min_cluster_size": int(min(counts)) if counts else 0,
        "max_cluster_size": int(max(counts)) if counts else 0,
        "cluster_sizes": cluster_sizes,
    }
    return metrics, predictions


def _log_run_to_mlflow(metrics: dict[str, Any], extra_params: dict[str, Any] | None = None) -> None:
    """Log a single clustering experiment run to MLflow."""
    with mlflow.start_run(run_name=metrics["run_name"]):
        params: dict[str, Any] = {
            "algorithm": metrics["algorithm"],
            "transform_mode": metrics["transform_mode"],
            "k": metrics["k"],
            "seed": metrics["seed"],
        }
        if extra_params:
            params.update(extra_params)
        mlflow.log_params(params)

        numeric_metrics: dict[str, float] = {
            "n_active_clusters": float(metrics["n_active_clusters"]),
            "min_cluster_size": float(metrics["min_cluster_size"]),
            "max_cluster_size": float(metrics["max_cluster_size"]),
        }
        if metrics.get("silhouette") is not None:
            numeric_metrics["silhouette"] = float(metrics["silhouette"])
        if metrics.get("wssse") is not None:
            numeric_metrics["wssse"] = float(metrics["wssse"])
        if metrics.get("log_likelihood") is not None:
            numeric_metrics["log_likelihood"] = float(metrics["log_likelihood"])
        mlflow.log_metrics(numeric_metrics)


def _compute_kneedle_elbow(runs: list[dict[str, Any]]) -> int | None:
    """Estimate Elbow inflection k using max perpendicular distance to the chord (Kneedle method)."""
    valid = sorted(
        [r for r in runs if r.get("wssse") is not None],
        key=lambda r: r["k"],
    )
    if len(valid) < 3:
        return None

    ks = np.array([r["k"] for r in valid], dtype=float)
    costs = np.array([r["wssse"] for r in valid], dtype=float)

    # Normalize to [0, 1] so x and y scales are comparable
    ks_norm = (ks - ks.min()) / (ks.max() - ks.min())
    costs_norm = (costs - costs.min()) / (costs.max() - costs.min() + 1e-12)

    p1 = np.array([ks_norm[0], costs_norm[0]])
    p2 = np.array([ks_norm[-1], costs_norm[-1]])
    line_vec = p2 - p1
    line_len = np.linalg.norm(line_vec)

    distances = []
    for x, y in zip(ks_norm, costs_norm):
        point = np.array([x, y])
        # Distance from point to line segment p1->p2
        dist = abs(np.cross(line_vec, p1 - point)) / (line_len + 1e-12)
        distances.append(float(dist))

    best_idx = int(np.argmax(distances))
    return int(valid[best_idx]["k"])


def select_winning_model(
    sweep_results: list[dict[str, Any]],
    n_segments: int,
    min_cluster_ratio: float = 0.03,
) -> dict[str, Any]:
    """Select the winning (algorithm, k) balancing Silhouette, Elbow inflection, and non-degenerate sizes."""
    log1p_runs = [r for r in sweep_results if r["transform_mode"] == "log1p_scaled"]
    kmeans_log1p = [r for r in log1p_runs if r["algorithm"] == "KMeans"]
    elbow_k = _compute_kneedle_elbow(kmeans_log1p)

    min_allowed_size = max(5, int(round(min_cluster_ratio * n_segments)))

    # Filter to non-degenerate multi-segment candidates (k >= 3, all clusters populated, no tiny outlier clusters)
    candidates = [
        r
        for r in log1p_runs
        if r["k"] >= 3
        and r["silhouette"] is not None
        and r["n_active_clusters"] == r["k"]
        and r["min_cluster_size"] >= min_allowed_size
    ]

    if not candidates:
        # Relax to k >= 2 and min_cluster_size >= 3 if needed
        candidates = [
            r
            for r in log1p_runs
            if r["silhouette"] is not None
            and r["n_active_clusters"] == r["k"]
            and r["min_cluster_size"] >= 3
        ]

    if not candidates:
        candidates = [r for r in log1p_runs if r["silhouette"] is not None]

    # Restrict to the Kneedle elbow neighborhood (|k - elbow_k| <= 1) when available
    # so selection balances Elbow WSSSE inflection, Silhouette separation, and non-degenerate sizes.
    elbow_candidates = (
        [r for r in candidates if abs(r["k"] - elbow_k) <= 1] if elbow_k is not None else []
    )
    pool = elbow_candidates if elbow_candidates else candidates

    winner = max(pool, key=lambda r: (float(r["silhouette"]), r["min_cluster_size"]))
    return {
        "algorithm": winner["algorithm"],
        "transform_mode": winner["transform_mode"],
        "k": winner["k"],
        "seed": winner["seed"],
        "silhouette": winner["silhouette"],
        "wssse": winner["wssse"],
        "log_likelihood": winner["log_likelihood"],
        "min_cluster_size": winner["min_cluster_size"],
        "max_cluster_size": winner["max_cluster_size"],
        "cluster_sizes": winner["cluster_sizes"],
        "kneedle_elbow_k": elbow_k,
        "min_cluster_size_threshold": min_allowed_size,
        "selection_rationale": (
            f"Selected {winner['algorithm']} (k={winner['k']}, log1p_scaled) as the highest-Silhouette "
            f"non-degenerate model (min_cluster_size>={min_allowed_size}) within the Kneedle elbow "
            f"neighborhood (elbow_k={elbow_k}, k in [{elbow_k - 1}..{elbow_k + 1}]); "
            f"silhouette={winner['silhouette']:.4f}, min/max cluster sizes="
            f"{winner['min_cluster_size']}/{winner['max_cluster_size']}."
        ),
    }


def run_multiseed_stability(
    df: DataFrame,
    algorithm: str,
    k: int,
    seeds: list[int] | None = None,
) -> dict[str, Any]:
    """Verify cluster reproducibility across multiple random seeds via pairwise Adjusted Rand Index."""
    if seeds is None:
        seeds = STABILITY_SEEDS

    evaluator = ClusteringEvaluator(
        featuresCol="features",
        predictionCol="prediction",
        metricName="silhouette",
        distanceMeasure="squaredEuclidean",
    )

    label_vectors: dict[int, np.ndarray] = {}
    per_seed_summary: list[dict[str, Any]] = []

    for seed in seeds:
        metrics, preds = _evaluate_single_run(
            df=df,
            algorithm=algorithm,
            k=k,
            transform_mode="log1p_scaled",
            seed=seed,
            evaluator=evaluator,
        )
        ordered = preds.select("Platform", "Genre", "prediction").orderBy("Platform", "Genre").collect()
        label_vectors[seed] = np.array([int(r["prediction"]) for r in ordered], dtype=int)
        per_seed_summary.append(
            {
                "seed": seed,
                "silhouette": metrics["silhouette"],
                "wssse": metrics["wssse"],
                "log_likelihood": metrics["log_likelihood"],
                "min_cluster_size": metrics["min_cluster_size"],
                "max_cluster_size": metrics["max_cluster_size"],
            }
        )

    pairwise_aris: list[dict[str, Any]] = []
    ari_values: list[float] = []
    for s1, s2 in itertools.combinations(seeds, 2):
        ari = float(adjusted_rand_score(label_vectors[s1], label_vectors[s2]))
        ari_values.append(ari)
        pairwise_aris.append({"seed_a": s1, "seed_b": s2, "ari": round(ari, 4)})

    stability = {
        "algorithm": algorithm,
        "k": int(k),
        "seeds": seeds,
        "n_pairs": len(ari_values),
        "ari_mean": round(float(np.mean(ari_values)), 4),
        "ari_std": round(float(np.std(ari_values, ddof=1)), 4) if len(ari_values) > 1 else 0.0,
        "ari_min": round(float(np.min(ari_values)), 4),
        "ari_max": round(float(np.max(ari_values)), 4),
        "per_seed": per_seed_summary,
        "pairwise_aris": pairwise_aris,
    }
    logger.info(
        "Multi-seed stability (%s, k=%d, seeds=%s): ARI mean=%.4f +/- %.4f (min=%.4f, max=%.4f)",
        algorithm,
        k,
        seeds,
        stability["ari_mean"],
        stability["ari_std"],
        stability["ari_min"],
        stability["ari_max"],
    )
    return stability


def build_winning_outputs(
    log1p_scaled_df: DataFrame,
    winner: dict[str, Any],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Fit the winning model at seed=42 and build segment-level DataFrame and cluster profile summary."""
    algo_df = _prepare_df_for_algorithm(log1p_scaled_df, winner["algorithm"])
    estimator = _build_estimator(winner["algorithm"], k=winner["k"], seed=winner["seed"])
    model = estimator.fit(algo_df)
    predictions = model.transform(algo_df)
    # Restore original zero-mean standardized features column for PCA and z-score heatmaps
    if winner["algorithm"] == "BisectingKMeans":
        predictions = predictions.drop("features").join(
            log1p_scaled_df.select("Platform", "Genre", "features"),
            on=["Platform", "Genre"],
            how="inner",
        )

    select_cols = ["Platform", "Genre"] + FEATURE_COLS + LOG1P_FEATURE_COLS[:3] + ["features", "prediction"]
    rows = predictions.select(*select_cols).orderBy("Platform", "Genre").collect()

    records = []
    for row in rows:
        rec = {
            "Platform": row["Platform"],
            "Genre": row["Genre"],
            "cluster": int(row["prediction"]),
        }
        for col_name in FEATURE_COLS:
            rec[col_name] = float(row[col_name])
        for col_name in LOG1P_FEATURE_COLS[:3]:
            rec[col_name] = float(row[col_name])
        feat_vec = row["features"].toArray()
        for idx, col_name in enumerate(FEATURE_COLS):
            rec[f"z_{col_name}"] = float(feat_vec[idx])
        records.append(rec)

    segments_pdf = pd.DataFrame(records)

    # Relabel clusters deterministically in descending order of total_global_sales mean
    # so Cluster 0 is always the highest-volume blockbuster tier and cluster IDs are intuitive.
    order = (
        segments_pdf.groupby("cluster")["total_global_sales"]
        .mean()
        .sort_values(ascending=False)
        .index.tolist()
    )
    remap = {old_id: new_id for new_id, old_id in enumerate(order)}
    segments_pdf["cluster"] = segments_pdf["cluster"].map(remap)

    total_segments = len(segments_pdf)
    profile_rows = []
    for cid, grp in segments_pdf.groupby("cluster"):
        top_ex = grp.sort_values("total_global_sales", ascending=False).head(3)
        examples_str = "; ".join(
            f"{r['Platform']}/{r['Genre']} ({r['total_global_sales']:.1f}M, {int(r['title_count'])} titles)"
            for _, r in top_ex.iterrows()
        )
        profile_rows.append(
            {
                "cluster": int(cid),
                "segment_count": int(len(grp)),
                "segment_share_pct": round(100.0 * len(grp) / total_segments, 2),
                "title_count_mean": round(float(grp["title_count"].mean()), 2),
                "total_global_sales_mean": round(float(grp["total_global_sales"].mean()), 2),
                "total_global_sales_sum": round(float(grp["total_global_sales"].sum()), 2),
                "avg_global_sales_mean": round(float(grp["avg_global_sales"].mean()), 3),
                "na_share_mean": round(float(grp["na_share"].mean()), 4),
                "eu_share_mean": round(float(grp["eu_share"].mean()), 4),
                "jp_share_mean": round(float(grp["jp_share"].mean()), 4),
                "other_share_mean": round(float(grp["other_share"].mean()), 4),
                "avg_release_year_mean": round(float(grp["avg_release_year"].mean()), 2),
                "top_examples": examples_str,
            }
        )

    profiles_pdf = pd.DataFrame(profile_rows).sort_values("cluster").reset_index(drop=True)
    return segments_pdf, profiles_pdf


def run_comparison_and_tracking(
    feature_bundle: dict[str, Any],
    legacy_result: dict[str, Any],
    output_dir: str | Path = "reports",
    mlruns_dir: str | Path = "mlruns",
    experiment_name: str = "vgsales-pyspark-segmentation",
) -> dict[str, Any]:
    """Run all model sweeps, log to MLflow, run multi-seed stability, and persist JSON/CSV reports."""
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    mlruns_path = Path(mlruns_dir).resolve()
    mlruns_path.mkdir(parents=True, exist_ok=True)

    mlflow.set_tracking_uri(mlruns_path.as_uri())
    mlflow.set_experiment(experiment_name)

    # 1. Log legacy baseline run
    _log_run_to_mlflow(
        legacy_result,
        extra_params={"n_segments": legacy_result["n_segments"]},
    )

    evaluator = ClusteringEvaluator(
        featuresCol="features",
        predictionCol="prediction",
        metricName="silhouette",
        distanceMeasure="squaredEuclidean",
    )

    log1p_df = feature_bundle["log1p_scaled_df"]
    raw_df = feature_bundle["raw_scaled_df"]
    n_segments = feature_bundle["dataset_stats"]["segments_after_filter"]

    sweep_results: list[dict[str, Any]] = []

    # 2. Sweep KMeans, BisectingKMeans, GaussianMixture on log1p_scaled
    for algorithm in ("KMeans", "BisectingKMeans", "GaussianMixture"):
        for k in K_VALUES:
            metrics, _ = _evaluate_single_run(
                df=log1p_df,
                algorithm=algorithm,
                k=k,
                transform_mode="log1p_scaled",
                seed=42,
                evaluator=evaluator,
            )
            _log_run_to_mlflow(metrics, extra_params={"n_segments": n_segments})
            sweep_results.append(metrics)
            logger.info(
                "[log1p_scaled] %s k=%d -> silhouette=%s, wssse=%s, ll=%s, min/max=%d/%d",
                algorithm,
                k,
                metrics["silhouette"],
                metrics["wssse"],
                metrics["log_likelihood"],
                metrics["min_cluster_size"],
                metrics["max_cluster_size"],
            )

    # 3. Sweep KMeans on raw_scaled to quantify log1p improvement
    for k in K_VALUES:
        metrics, _ = _evaluate_single_run(
            df=raw_df,
            algorithm="KMeans",
            k=k,
            transform_mode="raw_scaled",
            seed=42,
            evaluator=evaluator,
        )
        _log_run_to_mlflow(metrics, extra_params={"n_segments": n_segments})
        sweep_results.append(metrics)
        logger.info(
            "[raw_scaled] KMeans k=%d -> silhouette=%s, wssse=%s, min/max=%d/%d",
            k,
            metrics["silhouette"],
            metrics["wssse"],
            metrics["min_cluster_size"],
            metrics["max_cluster_size"],
        )

    # 4. Select winning model
    winner = select_winning_model(sweep_results, n_segments=n_segments)
    logger.info("Winner selected: %s", winner["selection_rationale"])

    # 5. Multi-seed stability check on winning model
    stability = run_multiseed_stability(
        df=log1p_df,
        algorithm=winner["algorithm"],
        k=winner["k"],
        seeds=STABILITY_SEEDS,
    )

    # Also log winner + stability summary run to MLflow
    with mlflow.start_run(run_name=f"winner_summary_{winner['algorithm']}_k{winner['k']}"):
        mlflow.log_params(
            {
                "algorithm": winner["algorithm"],
                "transform_mode": winner["transform_mode"],
                "k": winner["k"],
                "seeds": ",".join(str(s) for s in STABILITY_SEEDS),
                "kneedle_elbow_k": winner["kneedle_elbow_k"],
                "n_segments": n_segments,
            }
        )
        summary_metrics = {
            "silhouette": float(winner["silhouette"]),
            "min_cluster_size": float(winner["min_cluster_size"]),
            "max_cluster_size": float(winner["max_cluster_size"]),
            "stability_ari_mean": float(stability["ari_mean"]),
            "stability_ari_std": float(stability["ari_std"]),
            "stability_ari_min": float(stability["ari_min"]),
            "stability_ari_max": float(stability["ari_max"]),
        }
        if winner.get("wssse") is not None:
            summary_metrics["wssse"] = float(winner["wssse"])
        if winner.get("log_likelihood") is not None:
            summary_metrics["log_likelihood"] = float(winner["log_likelihood"])
        mlflow.log_metrics(summary_metrics)

    # 6. Build winning segment assignments and cluster profiles
    segments_pdf, profiles_pdf = build_winning_outputs(log1p_df, winner)

    # Match raw_scaled KMeans at the same k for direct comparison
    raw_at_winner_k = next(
        (
            r
            for r in sweep_results
            if r["algorithm"] == "KMeans"
            and r["transform_mode"] == "raw_scaled"
            and r["k"] == winner["k"]
        ),
        None,
    )
    raw_best_nondegenerate = max(
        (
            r
            for r in sweep_results
            if r["algorithm"] == "KMeans"
            and r["transform_mode"] == "raw_scaled"
            and r["k"] >= 3
            and r["silhouette"] is not None
        ),
        key=lambda r: r["silhouette"],
        default=None,
    )

    # Update winner cluster_sizes to reflect the deterministic relabeled clusters (0..k-1)
    winner["cluster_sizes_relabeled"] = {
        str(int(row["cluster"])): int(row["segment_count"])
        for _, row in profiles_pdf.iterrows()
    }

    metrics_summary = {
        "mlflow_experiment": experiment_name,
        "dataset_stats": feature_bundle["dataset_stats"],
        "skewness": feature_bundle["skewness"],
        "legacy_baseline": legacy_result,
        "raw_kmeans_at_winner_k": raw_at_winner_k,
        "raw_kmeans_best_k3plus": raw_best_nondegenerate,
        "winner": winner,
        "stability": stability,
        "sweep_results": sweep_results,
    }

    summary_json_path = output_path / "metrics_summary.json"
    with open(summary_json_path, "w", encoding="utf-8") as fh:
        json.dump(metrics_summary, fh, indent=2)

    profiles_csv_path = output_path / "cluster_profiles.csv"
    profiles_pdf.to_csv(profiles_csv_path, index=False)

    logger.info("Saved metrics summary to %s", summary_json_path)
    logger.info("Saved cluster profiles to %s", profiles_csv_path)

    return {
        "metrics_summary": metrics_summary,
        "segments_pdf": segments_pdf,
        "profiles_pdf": profiles_pdf,
        "summary_json_path": str(summary_json_path),
        "profiles_csv_path": str(profiles_csv_path),
    }
