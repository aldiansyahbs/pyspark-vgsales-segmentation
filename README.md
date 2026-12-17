# PySpark Video Game Sales Unsupervised Segmentation

A reproducible **PySpark MLlib** clustering pipeline that refactors and upgrades a legacy K-Means script (`VideoGameSalesClusterAnalysis`) into a methodologically sound behavioral market segmentation workflow with skewness mitigation, multi-algorithm comparison (`KMeans`, `BisectingKMeans`, `GaussianMixture`), multi-seed stability verification, MLflow experiment tracking, and 300 DPI diagnostic visualizations.

---

## 1. What Changed: Legacy Baseline vs. Refined Pipeline

The legacy script suffered from four methodological and engineering flaws. This repository reproduces the legacy baseline verbatim in [`src/legacy_baseline.py`](src/legacy_baseline.py) and contrasts it against the upgraded pipeline in [`src/features.py`](src/features.py) and [`src/train_compare.py`](src/train_compare.py).

| Dimension | Legacy Script (`VideoGameSalesClusterAnalysis`) | Upgraded Pipeline (This Project) |
| :--- | :--- | :--- |
| **Input Handling** | Hardcoded HDFS path (`hdfs://localhost:9000/mydir/vgsales.csv`); `na.drop()` left `"N/A"` string years unparsed. | Configurable CLI (`--input`, `--output-dir`, `--min-titles`); safe `try_cast` numeric cleaning drops 271 invalid rows (`16,598 -> 16,327`) and filters noise segments with `< 3` titles (`293 -> 262`). |
| **Categorical Encoding** | Passed nominal `StringIndexer` integer IDs (`PlatformIndex`, `GenreIndex`) directly into Euclidean K-Means, inducing artificial ordinal distances between unrelated platforms/genres. | Replaced nominal IDs with **8 continuous behavioral features** aggregated per `(Platform, Genre)`: `title_count`, `total_global_sales`, `avg_global_sales`, `na_share`, `eu_share`, `jp_share`, `other_share`, `avg_release_year`. |
| **Skewness & Outliers** | Standardized raw `Global_Sales` without log transformation, allowing blockbuster outliers to dominate centroids (isolating an 8-segment outlier cluster). | Applied `log1p` to right-skewed count/volume features before `StandardScaler(withMean=True, withStd=True)`, reducing skewness dramatically (e.g., `total_global_sales`: `2.991 -> 0.059`). |
| **Model Evaluation & Selection** | Fixed `k=5` K-Means with no Silhouette evaluation, Elbow analysis, algorithm comparison, or seed stability verification. | Sweeps `k=2..10` across `KMeans`, `BisectingKMeans`, and `GaussianMixture` (plus `KMeans` on `raw_scaled`), selects within the Kneedle elbow neighborhood (`elbow_k=5`) with non-degenerate cluster guards, and validates 5-seed ARI reproducibility. |
| **Experiment Tracking & Reproducibility** | None; ad-hoc console output. | Local MLflow tracking (`vgsales-pyspark-segmentation` in `mlruns/`), pinned `requirements.txt`, JSON/CSV reports, and 300 DPI plots generated in one CLI command. |

---

## 2. Dataset Cleaning & Skewness Reduction

Running on [`data/vgsales.csv`](data/vgsales.csv) (16,598 titles):

- **Title-level cleaning**: `16,598` raw rows $\rightarrow$ `16,327` valid rows (`271` dropped due to missing/`"N/A"` `Year` or non-positive `Global_Sales`).
- **Segment aggregation**: `293` `(Platform, Genre)` pairs $\rightarrow$ **`262` retained segments** after filtering out noise groups with fewer than 3 titles (`31` filtered out).

| Skewed Volume Feature | Skewness Before `log1p` | Skewness After `log1p` | Reduction |
| :--- | :---: | :---: | :---: |
| `title_count` | `2.0149` | `0.0652` | `-96.8%` |
| `total_global_sales` | `2.9910` | `0.0594` | `-98.0%` |
| `avg_global_sales` | `3.1124` | `1.6161` | `-48.1%` |

---

## 3. Model Comparison & Stability Results

All 38 experiment runs are tracked locally in MLflow under experiment `vgsales-pyspark-segmentation` and exported to [`reports/metrics_summary.json`](reports/metrics_summary.json).

| Model / Variant | Feature Space | `k` | Silhouette (Sq. Euclidean) | WSSSE | Log-Likelihood | Min / Max Cluster Size | Multi-Seed ARI (`5 seeds`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Legacy Baseline (`KMeans`)** | 3D `StringIndexer` IDs + raw sales | `5` | `0.4888`* | `254.78` | — | `8 / 87` | — |
| **KMeans (`raw_scaled`)** | 8D behavioral (unlogged) | `4` | `0.4657` | `938.13` | — | `27 / 108` | — |
| **KMeans (`raw_scaled`, elbow `k=5`)** | 8D behavioral (unlogged) | `5` | `0.3921` | `964.40` | — | `10 / 134` | — |
| **BisectingKMeans (`log1p_scaled`)** | 8D behavioral (`log1p`) | `4` | `0.3546` | `1027.67` | — | `34 / 99` | — |
| **GaussianMixture (`log1p_scaled`)** | 8D behavioral (`log1p`) | `4` | `0.0822` | — | `-384.13` | `45 / 112` | — |
| **Winner: `KMeans` (`log1p_scaled`)** | **8D behavioral (`log1p`)** | **`4`** | **`0.4417`** | **`964.29`** | — | **`34 / 125`** | **`0.7277 ± 0.1371`** |

### Key Analytical Findings

1. **Why the Legacy Silhouette (`0.4888`*) Is Misleading**: The legacy baseline operates in an artificial 3D space (`PlatformIndex`, `GenreIndex`, `Global_Sales`). Partitioning a 2D integer index grid into four quadrants plus an 8-item blockbuster outlier bucket (`PS3/Action`, `Wii/Sports`, `X360/Shooter`) yields an inflated geometric silhouette on meaningless nominal IDs (e.g., grouping `NES/Platform` with `X360/Role-Playing` solely because of frequency-rank proximity).
2. **Impact of `log1p` Transformation**: Without `log1p`, `KMeans (raw_scaled)` exhibits non-monotonic convergence instability (at `k=5`, WSSSE *increases* from `938.13` to `964.40` and Silhouette drops to `0.3921`, shrinking the smallest cluster to `10` outlier segments). With `log1p_scaled`, WSSSE decreases smoothly across `k=2..10` (Kneedle elbow at `k=5`) with balanced cluster sizes (`34`–`125` at `k=4`) and consistently stronger Silhouette at `k=2, 3, 5, 6`.
3. **Algorithm Comparison & Spark `BisectingKMeans` Note**:
   - `KMeans (log1p_scaled)` consistently outperforms `BisectingKMeans` (`0.4417` vs `0.3546` at `k=4`) and `GaussianMixture` (`0.0822` at `k=4`, whose full-covariance elliptical components overlap in Euclidean space).
   - *Engineering Note (SPARK-21277)*: Apache Spark's `BisectingKMeans` splits the root cluster using a perturbation proportional to the root center's norm, which collapses to 1 cluster when `StandardScaler(withMean=True)` centers data at the origin (`norm == 0`). Applying an exact Euclidean isometry (`+1.0` shift per coordinate) preserves all distances, WSSSE, and Silhouette scores while enabling proper hierarchical splitting.
4. **Multi-Seed Stability (`seeds = [42, 7, 123, 2024, 999]`)**: Pairwise Adjusted Rand Index across all 10 seed pairs achieves **`0.7277 ± 0.1371`** (`min = 0.6043`, `max = 0.9913`), with consistent Silhouette (`0.4168–0.4417`) and WSSSE (`956.58–967.19`) across seeds.

![Model Selection: Elbow & Silhouette](reports/figures/k_selection_elbow_silhouette.png)

---

## 4. Winning Cluster Profiles (`KMeans`, `k=4`, `log1p_scaled`)

Exported to [`reports/cluster_profiles.csv`](reports/cluster_profiles.csv) and ordered deterministically by mean `total_global_sales`:

| Cluster | Market Archetype | Segments (`%`) | Mean Titles | Mean Total Sales (`M`) | Mean Sales / Title (`M`) | NA Share | EU Share | JP Share | Other Share | Avg Year | Top Representative Segments |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **0** | **High-Volume Mainstream Global Core** | `125` (`47.7%`) | `111.3` | `59.51` | `0.526` | `51.9%` | `27.1%` | `13.1%` | `7.8%` | `2006.6` | `PS3/Action (304.0M)`, `Wii/Sports (289.9M)`, `X360/Shooter (277.2M)` |
| **1** | **Retro High-Efficiency Classics** | `46` (`17.6%`) | `13.6` | `19.13` | `1.447` | `59.8%` | `14.3%` | `23.6%` | `2.3%` | `1993.6` | `NES/Platform (95.8M)`, `GB/Role-Playing (88.2M)`, `SNES/Platform (65.7M)` |
| **2** | **Modern Emerging & EU/Global Niche** | `57` (`21.8%`) | `19.2` | `5.43` | `0.332` | `38.0%` | `36.2%` | `15.2%` | `10.9%` | `2012.2` | `PS4/Role-Playing (25.8M)`, `PSP/Platform (17.3M)`, `3DS/Racing (14.4M)` |
| **3** | **Japan-Dominant Domestic Market** | `34` (`13.0%`) | `19.4` | `4.99` | `0.326` | `8.4%` | `2.7%` | `87.7%` | `0.8%` | `1997.4` | `SNES/Role-Playing (36.4M)`, `NES/Role-Playing (18.8M)`, `SNES/Sports (17.9M)` |

### Visual Interpretation

![2D PCA Projection of Winning Clusters](reports/figures/pca_clusters_2d.png)

![Standardized Cluster Behavioral Profiles Heatmap](reports/figures/cluster_profiles_heatmap.png)

---

## 5. Project Structure

```text
pyspark-vgsales-segmentation/
├── data/
│   └── vgsales.csv                          # 16,598-row Video Game Sales dataset
├── src/
│   ├── legacy_baseline.py                   # Reproduces original StringIndexer KMeans(k=5)
│   ├── features.py                          # Cleaning, (Platform, Genre) behavioral features & log1p scaling
│   ├── train_compare.py                     # k=2..10 sweep, Kneedle selection, 5-seed ARI, MLflow logging
│   ├── evaluate_viz.py                      # 300 DPI Elbow/Silhouette, PCA 2D, and Z-score heatmap plots
│   └── run_pipeline.py                      # End-to-end CLI entrypoint
├── reports/
│   ├── metrics_summary.json                 # Full experiment metrics, skewness stats, stability & winner
│   ├── cluster_profiles.csv                 # Winning cluster averages & representative segments
│   └── figures/
│       ├── k_selection_elbow_silhouette.png
│       ├── pca_clusters_2d.png
│       └── cluster_profiles_heatmap.png
├── requirements.txt                         # Pinned Python dependencies
├── .gitignore
└── README.md
```

---

## 6. Reproducible Setup & Usage (macOS)

### Prerequisites

PySpark 4.x requires **Java 17 or 21** and **Python 3.11+**. On Apple Silicon macOS via Homebrew:

```bash
brew install openjdk@17 python@3.11
export JAVA_HOME="/opt/homebrew/opt/openjdk@17/libexec/openjdk.jdk/Contents/Home"
export PATH="$JAVA_HOME/bin:$PATH"
java -version
```

> Note: `src/features.py` also auto-detects Homebrew's OpenJDK 17 installation if `JAVA_HOME` is not explicitly exported in the shell.

### Installation

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### Run the End-to-End Pipeline

```bash
python src/run_pipeline.py --input data/vgsales.csv --output-dir reports
```

### Inspect Experiments in MLflow UI

MLflow 3.x requires opting in to the local file store backend when serving `./mlruns`:

```bash
MLFLOW_ALLOW_FILE_STORE=true mlflow ui --backend-store-uri file:./mlruns
```

Then open `http://127.0.0.1:5000` and select experiment **`vgsales-pyspark-segmentation`**.
