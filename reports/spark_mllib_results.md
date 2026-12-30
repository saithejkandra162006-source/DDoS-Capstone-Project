# Stage 6 - Spark MLlib Results

## Runtime

- PySpark: 4.0.1
- Spark master: `local[2]`
- Java: OpenJDK 17
- Training rows: 108,640
- BoT-IoT holdout rows: 27,160
- CIC-DDoS2019 target rows: 197,831

## Ensemble Definition

The proposed ensemble is an unweighted majority hard vote of:

1. Spark Logistic Regression
2. Spark Random Forest
3. Spark Gradient-Boosted Tree

GBT was not given a fabricated probability value because Spark 4 GBTClassifier
does not expose `probabilityCol` in this workspace.  Ensemble metrics therefore use
the actual model predictions.

## Comparison

| Model | BoT-IoT F1 | CIC-DDoS2019 F1 | BoT-IoT ROC-AUC | CIC-DDoS2019 ROC-AUC |
|---|---:|---:|---:|---:|
| Spark Logistic Regression | 0.8938 | 0.00002 | 0.8282 | 0.5005 |
| Spark Random Forest | 0.9994 | 0.5309 | 1.0000 | 0.7516 |
| Spark Gradient-Boosted Tree | 0.9990 | 0.5114 | 1.0000 | 0.5924 |
| Spark Hard-Voting Ensemble | 0.9991 | 0.3757 | 0.9995 | 0.6606 |

## Findings

The Spark models showed strong BoT-IoT holdout performance but lower CIC-DDoS2019
cross-dataset F1. Spark Random Forest was strongest among individual models on the
CIC target. The majority ensemble did not outperform the Random Forest on the CIC
target, so no adaptation benefit can be claimed at this stage.

## Persistence Limitation

Local Spark pipeline persistence was blocked on Windows because `HADOOP_HOME` and
`winutils.exe` are unavailable. The status was recorded for each model instead of
silently treating the save as successful. Model training, prediction, and prediction
artifacts were completed successfully.
