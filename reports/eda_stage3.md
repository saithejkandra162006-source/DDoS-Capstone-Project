# Stage 3 - Exploratory Data Analysis

## Scope

EDA was performed with a 100,000-record sample per dataset for distributions and correlations.
Class counts were calculated from complete file scans where practical.  All figures were exported at 300 DPI.

## Dataset Dimensions and Binary Class Distribution

| Dataset | Rows | Columns | Benign | Attack |
|---|---:|---:|---:|---:|
| BoT-IoT | 7509984 | 40 | 35800 | 7474184 |
| CIC-DDoS2019 | 431371 | 80 | 97831 | 333540 |
| CIC-IDS2017 | 587144 | 79 | 454971 | 132173 |
| CICIoT2023 | 1342314 | 42 | 199988 | 1142326 |
| CSE-CIC-IDS2018 | 3155891 | 79 | 700000 | 2455891 |
| ToN-IoT | 211043 | 44 | 50000 | 161043 |

## Generated Figures

- `dataset_dimensions.png`: dataset row-count comparison.
- `binary_class_distribution.png`: benign versus attack record counts.
- Dataset-specific `_correlation.png`: numerical correlation matrices.
- Dataset-specific `_distributions.png`: numerical feature distributions.

## Interpretation and Limitations

- Raw Benign/Normal/0 labels were grouped as benign; all other labels were grouped as attacks.
- DDoS and non-DDoS attack categories remain available in raw label counts for multiclass analysis.
- Correlation matrices use at most the first 15 numerical fields in each sample.
- Feature distributions use the 1st-99th percentile range to improve readability.
- The correlation and distribution views are descriptive, not proof of predictive causation.
- CICIoT2023 split overlap must be removed or managed before future in-dataset model validation.