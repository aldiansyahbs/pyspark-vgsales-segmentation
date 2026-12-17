"""Reproduce the legacy VideoGameSalesClusterAnalysis PySpark K-Means baseline."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Any

from pyspark.ml import Pipeline
from pyspark.ml.clustering import KMeans
from pyspark.ml.evaluation import ClusteringEvaluator
from pyspark.ml.feature import StandardScaler, StringIndexer, VectorAssembler
from pyspark.sql import SparkSession, functions as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from features import create_spark_session  # noqa: E402

logger = logging.getLogger(__name__)


def run_legacy_baseline(
    spark: SparkSession,
    input_path: str,
    k: int = 5,
    seed: int = 42,
) -> dict[str, Any]:
    """Run the legacy StringIndexer + unlogged Global_Sales KMeans(k=5) baseline."""
    raw_df = (
        spark.read.option("header", "true")
        .option("inferSchema", "true")
        .option("quote", '"')
        .option("escape", '"')
        .csv(str(input_path))
    )
    cleaned_df = raw_df.na.drop()

    grouped_df = (
        cleaned_df.groupBy("Platform", "Genre")
        .agg(F.sum("Global_Sales").alias("Global_Sales"))
        .orderBy("Platform", "Genre")
    )
    n_segments = grouped_df.count()

    platform_indexer = StringIndexer(
        inputCol="Platform", outputCol="PlatformIndex", stringOrderType="frequencyDesc"
    )
    genre_indexer = StringIndexer(
        inputCol="Genre", outputCol="GenreIndex", stringOrderType="frequencyDesc"
    )
    assembler = VectorAssembler(
        inputCols=["PlatformIndex", "GenreIndex", "Global_Sales"],
        outputCol="raw_features",
    )
    scaler = StandardScaler(
        inputCol="raw_features",
        outputCol="features",
        withMean=True,
        withStd=True,
    )
    kmeans = KMeans(k=k, seed=seed, featuresCol="features", predictionCol="prediction")

    pipeline = Pipeline(stages=[platform_indexer, genre_indexer, assembler, scaler, kmeans])
    model = pipeline.fit(grouped_df)
    predictions = model.transform(grouped_df).cache()

    evaluator = ClusteringEvaluator(
        featuresCol="features",
        predictionCol="prediction",
        metricName="silhouette",
        distanceMeasure="squaredEuclidean",
    )
    silhouette = float(evaluator.evaluate(predictions))
    kmeans_model = model.stages[-1]
    wssse = float(kmeans_model.summary.trainingCost)

    size_rows = (
        predictions.groupBy("prediction")
        .count()
        .orderBy("prediction")
        .collect()
    )
    cluster_sizes = {str(int(row["prediction"])): int(row["count"]) for row in size_rows}
    counts = list(cluster_sizes.values())

    # Capture top 3 examples in each legacy cluster to highlight arbitrary nominal grouping
    top_examples: dict[str, list[str]] = {}
    pred_pdf = predictions.select(
        "Platform", "Genre", "Global_Sales", "PlatformIndex", "GenreIndex", "prediction"
    ).toPandas()
    for cid, grp in pred_pdf.groupby("prediction"):
        top = grp.sort_values("Global_Sales", ascending=False).head(3)
        top_examples[str(int(cid))] = [
            f"{r['Platform']} / {r['Genre']} ({r['Global_Sales']:.1f}M)"
            for _, r in top.iterrows()
        ]

    predictions.unpersist()

    result: dict[str, Any] = {
        "run_name": f"legacy_stringindexer_k{k}",
        "algorithm": "KMeans",
        "transform_mode": "legacy_stringindexer",
        "k": int(k),
        "seed": int(seed),
        "n_segments": int(n_segments),
        "n_active_clusters": len(cluster_sizes),
        "silhouette": round(silhouette, 4),
        "wssse": round(wssse, 4),
        "cluster_sizes": cluster_sizes,
        "min_cluster_size": int(min(counts)) if counts else 0,
        "max_cluster_size": int(max(counts)) if counts else 0,
        "top_examples": top_examples,
    }
    logger.info(
        "Legacy baseline (k=%d): silhouette=%.4f, wssse=%.2f, cluster_sizes=%s",
        k,
        result["silhouette"],
        result["wssse"],
        cluster_sizes,
    )
    return result


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    parser = argparse.ArgumentParser(description="Run legacy PySpark K-Means baseline.")
    parser.add_argument("--input", default="data/vgsales.csv", help="Path to vgsales.csv")
    parser.add_argument("--k", type=int, default=5, help="Number of clusters (legacy default: 5)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    args = parser.parse_args()

    spark = create_spark_session("VGsalesLegacyBaseline")
    try:
        result = run_legacy_baseline(spark, args.input, k=args.k, seed=args.seed)
        print(json.dumps(result, indent=2))
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
