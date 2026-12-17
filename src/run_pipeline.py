"""End-to-end CLI runner for PySpark Video Game Sales Unsupervised Segmentation."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from evaluate_viz import generate_all_visualizations  # noqa: E402
from features import build_behavioral_features, create_spark_session  # noqa: E402
from legacy_baseline import run_legacy_baseline  # noqa: E402
from train_compare import run_comparison_and_tracking  # noqa: E402

logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run end-to-end PySpark MLlib vgsales segmentation pipeline."
    )
    parser.add_argument(
        "--input",
        default="data/vgsales.csv",
        help="Path to input vgsales.csv file (default: data/vgsales.csv)",
    )
    parser.add_argument(
        "--output-dir",
        default="reports",
        help="Output directory for JSON/CSV reports and figures (default: reports)",
    )
    parser.add_argument(
        "--mlruns-dir",
        default="mlruns",
        help="Local MLflow tracking directory (default: mlruns)",
    )
    parser.add_argument(
        "--min-titles",
        type=int,
        default=3,
        help="Minimum number of titles per (Platform, Genre) segment (default: 3)",
    )
    return parser.parse_args()


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    args = parse_args()

    input_path = Path(args.input)
    if not input_path.exists():
        raise FileNotFoundError(f"Input dataset not found: {input_path.resolve()}")

    output_dir = Path(args.output_dir)
    figures_dir = output_dir / "figures"
    output_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    logger.info("Starting PySpark vgsales segmentation pipeline with input=%s", input_path)
    spark = create_spark_session("VGsalesSegmentationPipeline")

    try:
        # Step 1: Reproduce legacy baseline
        logger.info("=== Step 1/4: Reproducing legacy StringIndexer KMeans(k=5) baseline ===")
        legacy_result = run_legacy_baseline(spark, str(input_path), k=5, seed=42)

        # Step 2: Behavioral feature engineering (raw_scaled vs log1p_scaled)
        logger.info("=== Step 2/4: Behavioral feature engineering & skewness reduction ===")
        feature_bundle = build_behavioral_features(
            spark, str(input_path), min_titles=args.min_titles
        )

        # Step 3: Model sweep (k=2..10), stability check, and MLflow logging
        logger.info("=== Step 3/4: Model comparison (k=2..10), stability check & MLflow tracking ===")
        compare_outputs = run_comparison_and_tracking(
            feature_bundle=feature_bundle,
            legacy_result=legacy_result,
            output_dir=output_dir,
            mlruns_dir=args.mlruns_dir,
        )

        # Step 4: Generate 300 DPI visualizations
        logger.info("=== Step 4/4: Generating 300 DPI visualizations ===")
        figure_paths = generate_all_visualizations(
            metrics_summary=compare_outputs["metrics_summary"],
            segments_pdf=compare_outputs["segments_pdf"],
            figures_dir=figures_dir,
        )

        winner = compare_outputs["metrics_summary"]["winner"]
        stability = compare_outputs["metrics_summary"]["stability"]
        logger.info("Pipeline completed successfully.")
        logger.info(
            "Summary -> Legacy Silhouette: %.4f | Winner (%s k=%d log1p) Silhouette: %.4f | Multi-seed ARI: %.4f +/- %.4f",
            legacy_result["silhouette"],
            winner["algorithm"],
            winner["k"],
            winner["silhouette"],
            stability["ari_mean"],
            stability["ari_std"],
        )
        logger.info("Artifacts -> JSON: %s | CSV: %s | Figures: %s",
                    compare_outputs["summary_json_path"],
                    compare_outputs["profiles_csv_path"],
                    figure_paths)
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
