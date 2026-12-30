# Stage 5 - Baseline Machine Learning Results

## Experimental Setup

- Source training data: BoT-IoT
- Source holdout data: 20% stratified split of the Stage 4 BoT-IoT sample
- Cross-dataset target: CIC-DDoS2019
- Features: 10 semantically aligned traffic features
- Seed: 42
- Cross-validation: 3-fold stratified F1
- SVM: Not executed at this stage due to CPU cost

## Comparison

| Model | BoT-IoT F1 | CIC-DDoS2019 F1 | BoT-IoT Accuracy | CIC-DDoS2019 Accuracy | BoT-IoT ROC-AUC | CIC-DDoS2019 ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|
| Logistic Regression | 0.6211 | 0.0004 | 0.5851 | 0.4869 | 0.5761 | 0.5124 |
| Decision Tree | 0.9993 | 0.1931 | 0.9990 | 0.5006 | 0.9999 | 0.4804 |
| Random Forest | 0.9994 | 0.5383 | 0.9991 | 0.6461 | 1.0000 | 0.7953 |
| Gradient Boosting | 0.9992 | 0.0780 | 0.9989 | 0.4974 | 1.0000 | 0.7885 |

## Interpretation

All tree ensembles and logistic regression performed strongly on the BoT-IoT holdout,
but all cross-dataset F1 scores were substantially lower on CIC-DDoS2019. The Random Forest
was the strongest baseline on the CIC target among the four executed models, while Logistic
Regression, Decision Tree, and Gradient Boosting showed severe degradation.

These results are evidence of covariate or feature-distribution mismatch and do not establish
that the common feature mapping is invalid or that further adaptation will succeed.

## Remaining Work

- Run Spark MLlib baselines and a Spark ensemble.
- Implement and measure domain adaptation.
- Repeat the reverse experiment from CIC-DDoS2019 to BoT-IoT.
- Add ablation and explainability studies.
