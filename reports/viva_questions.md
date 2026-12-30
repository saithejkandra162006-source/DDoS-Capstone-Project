# Viva Questions and Answers

## 1. What is the project objective?

The project detects DDoS/attack traffic and evaluates whether a model trained on one network dataset remains effective on another dataset.

## 2. Why is Apache Spark used?

Spark MLlib supports scalable DataFrame, feature, model, and prediction workflows for large network datasets.

## 3. How does the project prevent data leakage?

Training-only imputing/scaling, source holdout separation, and a target test split are used. Target labels are not supplied to CORAL adaptation or target model selection.

## 4. What is CORAL?

Correlation Alignment estimates source and target covariance matrices and transforms source features toward the target covariance and mean.

## 5. Did CORAL improve the main result?

No. The implemented CORAL Random Forest produced 0.0 F1 on the held-out CIC-DDoS2019 test split, while source-only Random Forest produced 0.5360 F1.

## 6. What ensemble was used?

An unweighted majority hard vote was implemented across Spark Logistic Regression, Random Forest, and Gradient-Boosted Tree predictions.

## 7. Why do Spark pipelines persist poorly on Windows?

Local Spark persistence can require `HADOOP_HOME` and `winutils.exe`. The project records the blocked save status instead of claiming success.

## 8. What remains for future work?

Additional dataset pairs, better common schemas, class-conditional adaptation, calibrated soft voting, stacking, and Hadoop-enabled persistence.
