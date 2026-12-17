"""Behavioral feature engineering and Spark session configuration for vgsales segmentation."""

from __future__ import annotations

import argparse
import json
import logging
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

from pyspark.ml import Pipeline
from pyspark.ml.feature import StandardScaler, VectorAssembler
from pyspark.sql import DataFrame, SparkSession, functions as F

logger = logging.getLogger(__name__)

FEATURE_COLS: list[str] = [
    "title_count",
    "total_global_sales",
    "avg_global_sales",
    "na_share",
    "eu_share",
    "jp_share",
    "other_share",
    "avg_release_year",
]

SKEWED_COLS: list[str] = [
    "title_count",
    "total_global_sales",
    "avg_global_sales",
]

LOG1P_FEATURE_COLS: list[str] = [
    "log1p_title_count",
    "log1p_total_global_sales",
    "log1p_avg_global_sales",
    "na_share",
    "eu_share",
    "jp_share",
    "other_share",
    "avg_release_year",
]


def configure_runtime_env() -> str | None:
    """Ensure JAVA_HOME, SPARK_LOCAL_IP, and PYSPARK_PYTHON are properly configured for local macOS runs."""
    os.environ["PYSPARK_PYTHON"] = sys.executable
    os.environ["PYSPARK_DRIVER_PYTHON"] = sys.executable
    os.environ.setdefault("SPARK_LOCAL_IP", "127.0.0.1")

    java_home = os.environ.get("JAVA_HOME")
    if java_home and Path(java_home, "bin", "java").exists():
        return java_home

    candidate_homes = [
        Path("/opt/homebrew/opt/openjdk@17/libexec/openjdk.jdk/Contents/Home"),
        Path("/opt/homebrew/opt/openjdk@21/libexec/openjdk.jdk/Contents/Home"),
        Path("/opt/homebrew/opt/openjdk/libexec/openjdk.jdk/Contents/Home"),
        Path("/usr/local/opt/openjdk@17/libexec/openjdk.jdk/Contents/Home"),
        Path("/usr/local/opt/openjdk@21/libexec/openjdk.jdk/Contents/Home"),
    ]
    for candidate in candidate_homes:
        if (candidate / "bin" / "java").exists():
            os.environ["JAVA_HOME"] = str(candidate)
            os.environ["PATH"] = f"{candidate / 'bin'}:{os.environ.get('PATH', '')}"
            return str(candidate)

    try:
        detected = subprocess.check_output(
            ["/usr/libexec/java_home"], stderr=subprocess.DEVNULL, text=True
        ).strip()
        if detected and Path(detected, "bin", "java").exists():
            os.environ["JAVA_HOME"] = detected
            os.environ["PATH"] = f"{Path(detected, 'bin')}:{os.environ.get('PATH', '')}"
            return detected
    except (FileNotFoundError, subprocess.CalledProcessError):
        pass

    return None


def create_spark_session(app_name: str = "VGsalesSegmentation") -> SparkSession:
    """Build a deterministic local PySpark session configured for macOS."""
    configure_runtime_env()
    spark = (
        SparkSession.builder.appName(app_name)
        .master("local[*]")
        .config("spark.driver.bindAddress", "127.0.0.1")
        .config("spark.driver.host", "127.0.0.1")
        .config("spark.sql.shuffle.partitions", "4")
        .config("spark.ui.enabled", "false")
        .config("spark.sql.ansi.enabled", "false")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("ERROR")
    return spark


def load_and_clean_sales(spark: SparkSession, input_path: str) -> tuple[DataFrame, dict[str, int]]:
    """Load vgsales.csv and clean invalid/missing values safely."""
    raw_df = (
        spark.read.option("header", "true")
        .option("quote", '"')
        .option("escape", '"')
        .csv(str(input_path))
    )
    raw_rows = raw_df.count()

    cleaned_df = (
        raw_df.withColumn("Platform", F.trim(F.col("Platform")))
        .withColumn("Genre", F.trim(F.col("Genre")))
        .withColumn("Year", F.expr("try_cast(trim(Year) as double)"))
        .withColumn("NA_Sales", F.coalesce(F.expr("try_cast(NA_Sales as double)"), F.lit(0.0)))
        .withColumn("EU_Sales", F.coalesce(F.expr("try_cast(EU_Sales as double)"), F.lit(0.0)))
        .withColumn("JP_Sales", F.coalesce(F.expr("try_cast(JP_Sales as double)"), F.lit(0.0)))
        .withColumn("Other_Sales", F.coalesce(F.expr("try_cast(Other_Sales as double)"), F.lit(0.0)))
        .withColumn("Global_Sales", F.expr("try_cast(Global_Sales as double)"))
        .filter(
            F.col("Platform").isNotNull()
            & (F.col("Platform") != "")
            & (F.col("Platform") != "N/A")
            & F.col("Genre").isNotNull()
            & (F.col("Genre") != "")
            & (F.col("Genre") != "N/A")
            & F.col("Year").isNotNull()
            & F.col("Global_Sales").isNotNull()
            & (F.col("Global_Sales") > 0.0)
        )
    )
    cleaned_rows = cleaned_df.count()

    stats = {
        "raw_rows": int(raw_rows),
        "cleaned_rows": int(cleaned_rows),
        "dropped_rows": int(raw_rows - cleaned_rows),
    }
    logger.info(
        "Loaded %s: raw_rows=%d, cleaned_rows=%d, dropped_rows=%d",
        input_path,
        stats["raw_rows"],
        stats["cleaned_rows"],
        stats["dropped_rows"],
    )
    return cleaned_df, stats


def build_behavioral_features(
    spark: SparkSession,
    input_path: str,
    min_titles: int = 3,
) -> dict[str, Any]:
    """Aggregate (Platform, Genre) market-behavior features and build raw vs log1p scaled matrices."""
    cleaned_df, row_stats = load_and_clean_sales(spark, input_path)

    agg_df = (
        cleaned_df.groupBy("Platform", "Genre")
        .agg(
            F.count("*").cast("double").alias("title_count"),
            F.sum("Global_Sales").alias("total_global_sales"),
            F.avg("Global_Sales").alias("avg_global_sales"),
            (F.sum("NA_Sales") / F.sum("Global_Sales")).alias("na_share"),
            (F.sum("EU_Sales") / F.sum("Global_Sales")).alias("eu_share"),
            (F.sum("JP_Sales") / F.sum("Global_Sales")).alias("jp_share"),
            (F.sum("Other_Sales") / F.sum("Global_Sales")).alias("other_share"),
            F.avg("Year").alias("avg_release_year"),
        )
        .orderBy("Platform", "Genre")
    )

    segments_before = agg_df.count()
    filtered_df = agg_df.filter(F.col("title_count") >= F.lit(float(min_titles))).orderBy(
        "Platform", "Genre"
    )
    segments_after = filtered_df.count()

    row_stats.update(
        {
            "min_titles_threshold": int(min_titles),
            "segments_before_filter": int(segments_before),
            "segments_after_filter": int(segments_after),
            "segments_filtered_out": int(segments_before - segments_after),
        }
    )
    logger.info(
        "Aggregated (Platform, Genre) segments: before_filter=%d, after_filter(>= %d titles)=%d, filtered_out=%d",
        segments_before,
        min_titles,
        segments_after,
        segments_before - segments_after,
    )

    # Add log1p columns for heavily right-skewed count/volume features
    with_log1p_df = filtered_df
    for col_name in SKEWED_COLS:
        with_log1p_df = with_log1p_df.withColumn(f"log1p_{col_name}", F.log1p(F.col(col_name)))
    with_log1p_df = with_log1p_df.cache()

    # Record skewness before and after log1p
    skew_exprs = [F.skewness(c).alias(f"raw__{c}") for c in FEATURE_COLS] + [
        F.skewness(f"log1p_{c}").alias(f"log1p__{c}") for c in SKEWED_COLS
    ]
    skew_row = with_log1p_df.agg(*skew_exprs).collect()[0].asDict()

    skewness_stats: dict[str, dict[str, float]] = {"before_log1p": {}, "after_log1p": {}}
    for col_name in FEATURE_COLS:
        skewness_stats["before_log1p"][col_name] = round(float(skew_row[f"raw__{col_name}"]), 4)
        if col_name in SKEWED_COLS:
            skewness_stats["after_log1p"][col_name] = round(
                float(skew_row[f"log1p__{col_name}"]), 4
            )
        else:
            skewness_stats["after_log1p"][col_name] = skewness_stats["before_log1p"][col_name]

    logger.info("Skewness before log1p (skewed cols): %s", {
        c: skewness_stats["before_log1p"][c] for c in SKEWED_COLS
    })
    logger.info("Skewness after log1p (skewed cols): %s", {
        c: skewness_stats["after_log1p"][c] for c in SKEWED_COLS
    })

    # Variant 1: raw_scaled
    raw_pipeline = Pipeline(
        stages=[
            VectorAssembler(inputCols=FEATURE_COLS, outputCol="raw_vec"),
            StandardScaler(
                inputCol="raw_vec",
                outputCol="features",
                withMean=True,
                withStd=True,
            ),
        ]
    )
    raw_scaled_df = raw_pipeline.fit(with_log1p_df).transform(with_log1p_df).cache()

    # Variant 2: log1p_scaled
    log1p_pipeline = Pipeline(
        stages=[
            VectorAssembler(inputCols=LOG1P_FEATURE_COLS, outputCol="log1p_vec"),
            StandardScaler(
                inputCol="log1p_vec",
                outputCol="features",
                withMean=True,
                withStd=True,
            ),
        ]
    )
    log1p_scaled_df = log1p_pipeline.fit(with_log1p_df).transform(with_log1p_df).cache()

    return {
        "base_df": with_log1p_df,
        "raw_scaled_df": raw_scaled_df,
        "log1p_scaled_df": log1p_scaled_df,
        "dataset_stats": row_stats,
        "skewness": skewness_stats,
        "feature_cols": FEATURE_COLS,
        "skewed_cols": SKEWED_COLS,
        "log1p_feature_cols": LOG1P_FEATURE_COLS,
    }


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    parser = argparse.ArgumentParser(description="Build behavioral features for vgsales dataset.")
    parser.add_argument("--input", default="data/vgsales.csv", help="Path to vgsales.csv")
    parser.add_argument("--min-titles", type=int, default=3, help="Minimum titles per segment")
    args = parser.parse_args()

    spark = create_spark_session("VGsalesFeatureEngineering")
    try:
        result = build_behavioral_features(spark, args.input, min_titles=args.min_titles)
        print(
            json.dumps(
                {
                    "dataset_stats": result["dataset_stats"],
                    "skewness": result["skewness"],
                },
                indent=2,
            )
        )
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
