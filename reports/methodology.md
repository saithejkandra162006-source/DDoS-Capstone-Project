# Preprocessing and Feature Alignment Methodology

## Purpose

Stage 4 creates a documented, reusable common feature space for cross-dataset experiments
between BoT-IoT and CIC-DDoS2019.

## Common Features

| Common feature | BoT-IoT source | CIC-DDoS2019 source | Unit/handling |
|---|---|---|---|
| Flow duration | `dur` | `Flow Duration` | Seconds; CIC microseconds divided by 1,000,000 |
| Forward packets | `spkts` | `Total Fwd Packets` | Packet count |
| Backward packets | `dpkts` | `Total Backward Packets` | Packet count |
| Total packets | `pkts` | Forward + backward packets | Packet count |
| Forward bytes | `sbytes` | `Fwd Packets Length Total` | Bytes |
| Backward bytes | `dbytes` | `Bwd Packets Length Total` | Bytes |
| Total bytes | Forward + backward bytes | Forward + backward bytes | Bytes |
| Packet rate | `rate` | `Flow Packets/s` | Packets/second |
| Byte rate | `bytes / dur` | `Flow Bytes/s` | Bytes/second |
| Protocol | `proto_number` | `Protocol` | Numeric protocol identifier |

## Label Handling

- BoT-IoT: `attack == 0` is benign and `attack == 1` is attack.
- CIC-DDoS2019: `Class == Benign` is benign; all other class values are attacks.
- Original labels are retained in `original_label` for multiclass analysis.
- No target test labels are used to fit the source preprocessing pipeline.

## Preprocessing

- Negative and non-finite values are replaced or removed from the common feature contract.
- Infinite values are replaced with missing values.
- Missing values are median-imputed only from source training data.
- Standard scaling is fitted only on the BoT-IoT training split.
- The CIC-DDoS2019 target is transformed using the source-fitted pipeline.

## Sampling

The Stage 4 implementation uses at most 100,000 rows per binary class for each source/target
dataset to keep preprocessing reproducible and suitable for a Windows CPU environment.
The random seed is 42.
# Methodology

## 1. Dataset verification

The project audits CSV and Parquet datasets read-only, records row and column counts, label fields, missing values, duplicate records, infinite values, dtypes, and local identity evidence.

## 2. Cleaning

Column names are trimmed. Missing values are identified. Infinite values are replaced with missing values where numerical modeling requires it. Duplicate records are measured and retained in raw datasets. Categorical labels are normalized for binary and detailed attack analysis.

## 3. Preprocessing

A stratified source split separates BoT-IoT training and holdout records. Median imputation and standard scaling are fitted on training data only. Target data is transformed only with the fitted source pipeline. Raw target labels are not used for preprocessing.

## 4. Feature engineering

The project maps BoT-IoT and CIC-DDoS2019 fields to ten common semantic features. CIC-DDoS2019 microsecond flow duration is converted to seconds. Packet, byte, rate, and protocol fields are preserved or derived without deleting unknown raw fields.

## 5. Baseline and Spark models

Scikit-learn baselines include Logistic Regression, Decision Tree, Random Forest, and Gradient Boosting. Spark MLlib includes Logistic Regression, Random Forest, and Gradient-Boosted Tree. A hard majority vote combines the three Spark predictions.

## 6. CORAL

CORAL uses unlabeled target adaptation features to estimate source and target covariance matrices. Eigenvalue decomposition obtains regularized whitening and recolouring transforms. Source features are moved toward the target covariance and mean. Target test labels are excluded from covariance estimation and model selection.

## 7. Evaluation

Metrics include accuracy, precision, recall, F1, ROC-AUC, PR-AUC, false-positive rate, false-negative rate, and confusion matrix counts. Training and prediction time are recorded when available.

## 8. Result interpretation

Strong source performance does not establish cross-dataset generalisation. The measured target degradation and unsuccessful CORAL result are reported explicitly. Compatibility pairs are not fabricated or assumed merely because datasets describe network traffic.

For CICIOT2023, only Protocol Type and packet Rate were used. For ToN-IoT, duration, packet/byte fields, derived rates, and protocol mappings were used. Both datasets are clearly marked as partial-feature experiments.
