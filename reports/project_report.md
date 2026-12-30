# Cross-Dataset Generalisable DDoS Detection using Domain-Adaptive Spark Ensembles

## Abstract

This project develops an Apache Spark and machine-learning pipeline for DDoS detection and cross-dataset generalisation. It audits six network datasets, maps compatible traffic features, trains scikit-learn and PySpark baselines, constructs a Spark hard-voting ensemble, and evaluates CORAL domain adaptation. The implementation also preserves real negative adaptation results rather than overstating generalisation.

## Problem statement

A model trained on one traffic dataset may fail on another because feature distributions, units, packet mix, attack definitions, and class balance differ. The project investigates this gap with leakage-safe data preparation and held-out cross-dataset evaluation.

## Dataset and feature strategy

The BoT-IoT and CIC-DDoS2019 datasets were processed into ten common semantic features. The raw datasets remain unchanged. BoT-IoT provided a 108,640-row training sample and 27,160-row holdout. CIC-DDoS2019 provided a 197,831-row target sample.

## Implemented methods

- Logistic Regression
- Decision Tree
- Random Forest
- Gradient Boosting
- Spark Logistic Regression
- Spark Random Forest
- Spark Gradient-Boosted Tree
- Spark unweighted hard-voting ensemble
- CORAL source-to-target covariance alignment

## Experimental results

The existing scikit-learn and Spark experiments show strong source holdout performance and clear degradation on CIC-DDoS2019. The source-only Random Forest achieved 0.9994 BoT-IoT holdout F1 and 0.5360 on the separately held-out CIC-DDoS2019 test split. The CORAL Random Forest measured 0.0 F1 on the same target test split. This negative result demonstrates that covariance alignment alone did not improve this model under the selected feature and target setup.

A reverse experiment used CIC-DDoS2019 as source and BoT-IoT as target. It achieved 0.9972 source holdout F1, 0.0830 source-only target F1, and 0.0070 CORAL target F1. CORAL did not improve the reverse transfer and further confirmed substantial distribution mismatch.

A third verified experiment mapped CIC-IDS2017 to CIC-DDoS2019 using nine available common CIC features. Protocol was excluded because CIC-IDS2017 lacks that column. The source holdout F1 was 0.99965, target source-only F1 was 0.11134, and target CORAL F1 was 0.0.

A CSE-CIC-IDS2018 to CIC-DDoS2019 experiment achieved 0.98568 source holdout F1. Both source-only and CORAL target F1 were 0.0.

CICIOT2023 was evaluated with Protocol Type and packet Rate, achieving 0.76191 source-only target F1 and 0.67369 CORAL target F1. ToN-IoT was evaluated with ten semantically normalized features, achieving 0.42619 source-only target F1 and 0.24657 CORAL target F1.

## Limitations

- Spark MLlib pipeline persistence is blocked on Windows because `winutils.exe` and `HADOOP_HOME` are unavailable.
- Cross-dataset support is currently completed only for the BoT-IoT/CIC-DDoS2019 pair.
- The common-feature mapping loses dataset-specific features.
- CORAL did not improve results for the implemented experiment.
- External dataset provenance was not independently checksum-verified.

## Future work

- Add reverse and additional compatible cross-dataset experiments.
- Improve common-feature schema matching and feature normalisation.
- Compare CORAL with class-conditional alignment.
- Add calibrated soft-voting and stacking ensembles.
- Test training-only over- and under-sampling.
- Run on a Hadoop-enabled Spark cluster for native model persistence.
