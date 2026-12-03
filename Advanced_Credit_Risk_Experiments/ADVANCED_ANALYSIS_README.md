# Supplementary Rule-Based Credit Risk Experiments

This package reuses the original manually selected rules and the 1,120-row labelled training dataset.

## Running

Keep `training_data.csv`, `model_2_rule_ablation_8_vs_14.ipynb`, and either `run_advanced_analysis.py` or `advanced_rule_analysis.ipynb` together. Install requirements with `pip install -r requirements.txt`. Run `python run_advanced_analysis.py` or the notebook. Generated CSV and PNG outputs go to `advanced_validation_outputs/`.

## Analyses

1. Fixed-rule five-fold stratified scoring (five subsets of 224 records, random_state=42; **no model fitting or model selection**).
2. Leave-one-rule-out scoring for the fourteen-rule system on the previously examined 280-record stratified holdout (random_state=42).
3. Directional perturbation analysis for amount +/-5% and duration +/-1 month on the same holdout.

## Limitations

The data and original validation results were previously examined. Consequently the leave-one-out rule effects are exploratory and not independent test results. Five-fold scores measure how frozen rules score on five subsets, not conventional training-based cross-validation. A rule that has no effect on this sample may affect other populations or become influential in combination with other changes.
