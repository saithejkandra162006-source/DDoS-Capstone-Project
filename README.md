# Cross-Dataset Generalisable DDoS Detection using Domain-Adaptive Spark Ensembles

A B.Tech capstone investigating whether DDoS detection models generalise between network-traffic datasets. The project combines scikit-learn baselines, Apache Spark MLlib, a Spark hard-voting ensemble, and CORAL (Correlation Alignment) domain adaptation.

> **Publication status:** the local project retains all six dataset groups and associated source, notebooks, models, predictions, results, graphs, and reports. Raw datasets and derived training inputs under `datasets/` are excluded from this repository because redistribution permission has not been confirmed. The local copies remain available for approved experiments.

## Problem and objectives

Network-flow datasets differ in collection environments, feature schemas, label conventions, and class distributions. A model with strong in-dataset scores can therefore perform poorly when transferred to another dataset. This project:

1. inventories and validates six locally available datasets;
2. evaluates reproducible scikit-learn and Spark MLlib baselines;
3. aligns compatible flow features for selected cross-dataset experiments;
4. compares source-only models with CORAL-adapted models without fitting on target test labels;
5. records predictions, metrics, visualisations, and compatibility decisions.

Cross-dataset comparisons are limited to the supported feature contracts documented in [`reports/methodology.md`](reports/methodology.md). Similar dataset subject matter alone is not treated as evidence that two datasets are comparable.

## Datasets

All six local dataset groups are retained in `datasets/`. Sizes below are the actual local raw-file totals; rows are from the project dataset inventory. These are the files currently present, not a claim that every file in each upstream release is present.

| Dataset | Local files | Approx. rows | Local raw bytes | Description / source |
|---|---:|---:|---:|---|
| CIC-DDoS2019 | 1 CSV | 431,371 | 154,662,153 | Benign and DDoS flow traffic; Canadian Institute for Cybersecurity (CIC) |
| CIC-IDS2017 | 3 CSV | 587,144 | 187,463,847 | Benign traffic and multiple attack families; CIC |
| CSE-CIC-IDS2018 | 1 CSV | 3,155,891 | 1,851,309,818 | Collaborative CSE/CIC network intrusion dataset; CIC |
| BoT-IoT | 1 Parquet | 7,509,984 | 730,570,889 | IoT botnet and normal traffic; UNSW Canberra |
| ToN-IoT | 1 CSV | 211,043 | 29,902,775 | Heterogeneous telemetry and IoT/IIoT attack data; UNSW Canberra |
| CICIoT2023 | 3 Parquet splits | 1,342,314 | 67,142,260 | IoT attacks across 33 attack types and seven categories; CIC |

The six groups contain **10 raw files totaling 3,021,051,742 bytes (about 2.81 GiB)**. The local CIC-IDS2017, CIC-DDoS2019, and CSE-CIC-IDS2018 files are a subset or consolidated representation of the full upstream releases; compare against the official downloads if your study requires all original upstream files. The project did not download or replace any data.

The project documentation records the publisher institutions and verified official dataset portals (UNB CIC and UNSW Canberra). Redistribution permissions for these local copies are unconfirmed, so raw datasets are excluded from GitHub. No `LICENSE` file is included because a project license and permission to redistribute third-party data have not been confirmed. Archived setup and download notes are preserved under `results/archive/old_docs/`.

The six original dataset folders and `datasets/processed/` are intentionally excluded from GitHub. Processed Parquet files contain flow-feature rows and the NumPy arrays contain transformed feature values; they are retained locally and excluded conservatively. Prediction outputs under `results/predictions/` contain only actual labels, predicted labels, and attack probabilities, not raw flow-feature columns.

## Architecture and methods

```text
Raw CSV / Parquet
  -> validation, inventory, and exploratory analysis
  -> cleaning and label mapping
  -> source-train-only imputation/scaling and feature engineering
  -> scikit-learn and Spark MLlib models
  -> hard-voting Spark ensemble
  -> CORAL adaptation from unlabeled target adaptation features
  -> held-out cross-dataset evaluation
  -> predictions, metrics, tables, plots, and reports
```

### Preprocessing and features

Raw files are retained unchanged. Inventory and validation record schema, missing/infinite values, duplicate rows, and label distributions. The documented BoT-IoT/CIC-DDoS2019 common feature mapping has ten semantic features: flow duration, forward/backward/total packets, forward/backward/total bytes, packet rate, byte rate, and protocol. CIC flow duration is converted from microseconds to seconds. Imputation and scaling are fitted on source training data and then applied to held-out data. The seed is 42 and the configured maximum is 100,000 rows per binary class for the relevant sampled experiments.

### Models and domain adaptation

- **scikit-learn:** Logistic Regression, Decision Tree, Random Forest, and Gradient Boosting.
- **Spark MLlib:** Logistic Regression, Decision Tree, Random Forest, and Gradient-Boosted Tree.
- **Ensemble:** hard majority vote over Spark model predictions.
- **CORAL:** covariance alignment using unlabeled target adaptation features; target test labels are not used to fit the adaptation transform, tune thresholds, or select models.
- **Partial-feature experiments:** CICIoT2023 uses the documented Protocol Type and packet Rate features; ToN-IoT uses its supported duration, directional packet/byte, protocol, and derived-rate fields. They are reported as limited-feature experiments, not full-schema equivalence.

Supported recorded pairs are BoT-IoT → CIC-DDoS2019, CIC-DDoS2019 → BoT-IoT, CIC-IDS2017 → CIC-DDoS2019, CSE-CIC-IDS2018 → CIC-DDoS2019, CICIoT2023 → CIC-DDoS2019, and ToN-IoT → CIC-DDoS2019. See [`results/comparisons/cross_dataset_compatibility.csv`](results/comparisons/cross_dataset_compatibility.csv) for the recorded compatibility decisions.

The approved Phase 3 runner separately audits all 30 ordered dataset pairs and evaluates every pair with at least two mapped common features. It records unsupported directions and partial-feature caveats in a run-specific compatibility matrix; do not treat those new runs as equivalent to the historical six-pair results above.

### Evaluation and existing results

Reported metrics include accuracy, precision, recall, F1, ROC-AUC, PR-AUC, false-positive/negative rates, confusion-matrix counts, and available training/prediction timings. The latest validated Phase 3 outputs are retained under `results/final/`.

| Latest Phase 3 experiment | Target-test F1 |
|---|---:|
| Spark Logistic Regression, source-only | 0.0001 |
| Spark Decision Tree, source-only | 0.1981 |
| Spark Random Forest, source-only | 0.5570 |
| Spark Gradient-Boosted Tree, source-only | 0.5783 |
| Spark hard-voting ensemble, source-only | 0.5447 |

Strong source-domain scores do not imply cross-dataset generalisation. The near-zero CORAL outcomes are retained and reported as negative transfer. See [`results/final/main/master_comparison.csv`](results/final/main/master_comparison.csv), [`results/final/pairs/master_comparison_complete.csv`](results/final/pairs/master_comparison_complete.csv), and [`results/README.md`](results/README.md) for details.

## Results, models, and reports

- `results/final/metrics/`: final consolidated summary CSV/JSON metrics (`master_comparison.csv`, `pairwise_comparison.csv`, `compatibility_matrix.csv`, etc.).
- `results/final/graphs/`: 7 curated report-ready PNG visualizations.
- `results/final/main/`: latest main run predictions (`predictions/`) and metadata (`metrics/`).
- `results/final/pairs/`: supported pairwise predictions (`predictions/`), metadata (`metrics/`), and local models (`models/`, gitignored).
- `reports/Final_Report.docx`: final capstone report containing all verified tables, diagrams, and metrics.
- `results/README.md`: result provenance and saved-artifact limitations.
- `results/metrics/`: retained local consolidated Phase 1/2 metrics; excluded from this publication.
- `results/archive/`: local backups and older runs; excluded from this publication.
- `saved_models/`: local legacy model artifacts; excluded from this publication.
- `datasets/processed/`: local-only derived training inputs; excluded from the repository because they contain feature rows derived from restricted datasets.
- `reports/`: methodology, architecture, project report, presentation outline, dataset documentation, and viva notes.

There are nine notebooks, in the intended order:

1. `notebooks/01_dataset_inspection.ipynb`
2. `notebooks/02_exploratory_data_analysis.ipynb`
3. `notebooks/03_data_cleaning.ipynb`
4. `notebooks/04_data_preprocessing.ipynb`
5. `notebooks/05_feature_engineering.ipynb`
6. `notebooks/06_spark_mllib.ipynb`
7. `notebooks/07_domain_adaptation.ipynb`
8. `notebooks/08_cross_dataset_evaluation.ipynb`
9. `notebooks/09_final_evaluation.ipynb`

Run notebooks from the project root and in this sequence. Generated notebook outputs are cleared in the published copies to avoid including dataset-derived tables or local filesystem paths. Some cells train models or regenerate local outputs.

## Software and hardware

The existing verified environment is Windows, Python 3.11.18, Java/OpenJDK 17, PySpark 4.0.1, pandas 3.1.2, NumPy 2.4.6, scikit-learn 1.9.1, Matplotlib 3.11.2, Seaborn 0.13.2, and PyArrow 27.0.0. Notebook execution additionally uses Jupyter/nbconvert. A Java 17 runtime is required for Spark.

The raw datasets alone occupy about 2.81 GiB; processed datasets, models, temporary working memory, and outputs need additional disk space. CSE-CIC-IDS2018 is a 1.85 GB CSV, so adequate RAM and free disk space are important. Exact minimum RAM has not been benchmarked. The project uses sampling/chunked operations where implemented, but full notebook/pipeline runs can be resource-intensive.

On Windows, the existing environment could run local Spark training, but Spark MLlib pipeline persistence was blocked by the missing Hadoop `winutils.exe`/`HADOOP_HOME` setup. Do not interpret that limitation as a persisted Spark model.

## Installation and execution

From PowerShell in the project root:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip install ipykernel
.\.venv\Scripts\python.exe -m ipykernel install --user --name ddos-project --display-name "DDoS Project (.venv)"
```

Run validation and the project audit:

```powershell
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m src.workspace_audit
```

Run the approved Phase 3 BoT-IoT → CIC-DDoS2019 Spark experiment:

```powershell
.\.venv\Scripts\python.exe -m src.phase3_experiments
```

This fits Spark Logistic Regression, Decision Tree, Random Forest, and Gradient
Boosted Tree models. Hyperparameters and CORAL regularization are selected
using source training/validation data only; CORAL receives unlabeled target
adaptation features. Target test labels are loaded only for final evaluation.
Each run writes to a new UTC-stamped directory under `results/phase3/`, with
predictions, model persistence attempts, metrics, tuning records, confusion
matrices, ROC/PR curves, and a master comparison CSV. Existing experiment
outputs are not overwritten. The driver and local Spark workers use the active
`.venv` interpreter. Windows may emit a Hadoop `winutils.exe` warning; model
persistence status is recorded per model rather than claimed as successful.
The run records source-fitted imputation/scaling parameters in
`metrics/preprocessing_parameters.json` and CORAL means, covariances, ridge
values, and alignment matrix in `metrics/coral_alignment_parameters.json`.

After a successful main run, execute the supported directed pair matrix using
that exact run ID:

```powershell
$runId = Get-ChildItem .\results\phase3 -Directory |
    Where-Object { Test-Path (Join-Path $_.FullName 'metrics\run_summary.json') } |
    Sort-Object Name -Descending |
    Select-Object -First 1 -ExpandProperty Name
if (-not $runId) { throw "No completed main Phase 3 run was found." }
.\.venv\Scripts\python.exe -m src.phase3_pairwise --run-id $runId
```

For a retry after an interrupted or failed pairwise attempt, use a distinct
directory name so earlier outputs remain unchanged:

```powershell
.\.venv\Scripts\python.exe -m src.phase3_pairwise --run-id $runId --pair-directory-name pair_matrix_retry_1
```

The pairwise runner audits all 30 ordered dataset pairs and runs only pairs
with at least two documented common features. It uses reproducible balanced
source samples, unstratified target samples, and source-validation-only
selection of preprocessing, CORAL regularization, and probability threshold.
Target test labels are accessed after fitting. New outputs are isolated under
`results/phase3/<run-id>/pair_matrix/`; the committed validated results are
available under `results/final/pairs/`. This command selects the latest main run
that wrote a run summary; pairwise outputs are one-time per run and will not
be overwritten. The report notebooks 07, 08 and 09 only read completed
artifacts and do not retrain or overwrite them.

Archived documentation (including `PROJECT_STATUS.md`, `PHASE2_METHODOLOGY_REPORT.md`, and `INITIAL_PROJECT_INSPECTION.md`) is preserved locally under `results/archive/old_docs/`.

After result organization, the latest verified artifacts are stored under:

- `results/final/main/` - main BoT-IoT to CIC-DDoS2019 Spark experiment.
- `results/final/pairs/` - successful supported-pair retry.
- `results/metrics/` - retained consolidated legacy metrics.
- `saved_models/` - retained legacy scikit-learn and preprocessing artifacts.
- `results/archive/old_runs/` - older Phase 3 runs and legacy logs.

The final pair comparison is `results/final/pairs/master_comparison_complete.csv`.
See [`results/README.md`](results/README.md) for provenance and the undo manifest.

The legacy scikit-learn experiment pipeline can still be selected separately.
It may regenerate historical output paths, so back up outputs before running:

```powershell
.\.venv\Scripts\python.exe -m src.pipeline --experiments boT-cic cic-bot cicids2017-cicddos cse-cicids2018-cicddos ciciot2023-cicddos ton-iot-cicddos
```

See [`reports/methodology.md`](reports/methodology.md) and [`reports/project_architecture.md`](reports/project_architecture.md) for further design details.

## GitHub-safe data handling

The original raw dataset folders and `datasets/processed/` are ignored by Git and remain in the local working copy. Do not add them with `git add -f`, and do not upload them through Git LFS or inside archives. `.gitattributes` intentionally has no LFS rules because no large, permitted artifact currently needs Git LFS. The repository excludes all dataset inputs, local model artifacts, caches, archives, and files over GitHub's 100 MB per-file limit. Published notebook outputs are cleared; validated predictions and figures are kept under `results/final/`.

## Limitations and future work

- Local raw-file presence does not establish that the full official release is present; verify the exact upstream release manifests/checksums for studies that require all files.
- Dataset redistribution terms remain unconfirmed; raw datasets and derived training inputs are excluded from publication.
- Cross-dataset mappings and feature availability differ; unsupported pairs are not forced into the experiment matrix.
- The recorded CORAL outcomes include failures and do not support a blanket claim of improved transfer.
- Persist Spark MLlib pipelines on a supported Hadoop/Spark host and extend the experiment matrix only when the feature semantics and label protocols justify it.
- Consider adding checksums/source-manifest metadata and a pinned, platform-specific environment lock after confirming the supported deployment platform.

## References and acknowledgements

- Canadian Institute for Cybersecurity dataset records: CIC-DDoS2019, CIC-IDS2017, CSE-CIC-IDS2018, and CICIoT2023. Current official download URLs were not independently verified during upload preparation.
- UNSW Canberra dataset records: BoT-IoT and ToN-IoT. Current official download URLs were not independently verified during upload preparation.
- CORAL: Sun, S., Feng, Y., and Saenko, K., “Return of Frustratingly Easy Domain Adaptation,” AAAI 2016 Workshop on Domain Adaptation for Visual Understanding.
- [Apache Spark MLlib](https://spark.apache.org/docs/latest/ml-guide.html), [scikit-learn](https://scikit-learn.org/stable/), and [Git Large File Storage](https://git-lfs.com/).
- GitHub policies: [large files](https://docs.github.com/en/repositories/working-with-files/managing-large-files/about-large-files-on-github), [Git LFS](https://docs.github.com/en/repositories/working-with-files/managing-large-files/about-git-large-file-storage), and [LFS billing](https://docs.github.com/en/billing/concepts/product-billing/git-lfs).
