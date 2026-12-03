# Rule-Based AI for Credit Risk Assessment

## Project Overview

This project was developed for the Artificial Intelligence module (CPU5006-20P) at Bath Spa University.

The aim is to investigate how the complexity of IF–THEN rules affects credit risk classification. The project compares two rule-based AI models and an additional version with fewer rules to understand whether adding more conditions improves accuracy.

The research also examines how small changes in an applicant's financial information can affect the predicted risk category.

## Research Question

**How does increasing the complexity of manually designed IF–THEN rules affect high-risk credit classification and sensitivity to small changes in applicant financial characteristics?**

## Dataset

The project uses a credit risk dataset containing:

- 1,120 labelled records in `training_data.csv`
- 280 unlabelled records in `test_data.csv`

Each applicant has financial information such as credit amount, loan duration, checking account status, savings, housing and job category.

The labelled dataset was divided into 75% development data and 25% validation data, giving 840 development records and 280 validation records.

The target column, `Risk`, contains two categories: `good` and `bad`.

## Models Developed

### Model 1: Simple Rule-Based AI

The first model uses five manually written IF–THEN rules.

The rules are checked in order using Python's `if`, `elif` and `else` statements. Once a condition matches, the model returns a prediction without checking the remaining rules.

For example, applicants requesting more than 7,500 in credit are classified as bad risk. If none of the rules matches, the model predicts good risk.

This model provides a simple starting point for comparison.

### Model 2: Complex Rule-Based AI

The second model uses fourteen weighted IF–THEN rules.

Unlike Model 1, this model checks all the rules. Each matching rule adds or subtracts points from a risk score.

Positive weights increase the score, while negative weights reduce it. If the final score is 3 or higher, the applicant is classified as bad risk. Otherwise, the prediction is good risk.

Some rules also combine several financial characteristics, such as credit amount and loan duration.

### Rule-Ablation Experiment

An additional experiment was carried out using a reduced version of Model 2 with eight rules instead of fourteen.

The purpose was to see whether removing some conditions would improve or reduce performance.

The scoring method, rule weights and classification threshold remained unchanged.

## Evaluation Methods

All models were compared using the following measures:

- **Accuracy:** The percentage of applicants classified correctly.
- **Precision:** How many applicants predicted as bad risk were actually bad risk.
- **Recall:** How many actual bad-risk applicants were correctly identified.
- **F1-score:** A measure that combines precision and recall.
- **Confusion matrix:** Shows correct predictions and classification errors.

The project focuses particularly on recall because incorrectly identifying a high-risk applicant as low risk could have consequences for a lender.

## Main Results

The results on the 280 labelled validation records were:

| Model | Accuracy | Precision | Recall | F1-score |
|---|---|---|---|---|
| Model 1: 5 rules | 66.43% | 67.16% | 64.29% | 65.69% |
| Ablation: 8 rules | 63.93% | 67.89% | 52.86% | 59.44% |
| Model 2: 14 rules | 65.00% | 67.80% | 57.14% | 62.02% |

The five-rule model achieved the highest accuracy and recall.

However, the fourteen-rule weighted model performed better than the eight-rule version. This suggests that some additional rules can be useful, although having more rules does not automatically produce better results.

## Additional Experiments

### Five-Fold Evaluation

The 1,120 labelled records were divided into five groups with similar proportions of good- and bad-risk applicants.

Each group was evaluated using the same fixed rules. This helped examine how model performance varied across different parts of the dataset.

The rules were not retrained or changed between groups.

### Individual-Rule Ablation

Each of Model 2's fourteen rules was removed individually to see how the model's predictions changed.

The results showed that some rules had a larger effect than others.

For example, removing C5, which checks for a low checking-account balance, reduced bad-risk recall by 11.43 percentage points.

Removing C14, which reduces risk for small loans with short durations, increased recall by 5 percentage points.

These tests used the previously examined validation records, so the results are exploratory rather than independent confirmation.

### Decision Sensitivity

The models were also tested after making small changes to applicant information:

- Increasing or decreasing credit amount by 5%.
- Increasing or decreasing loan duration by one month.

The experiment recorded how many predictions changed and whether applicants moved from good to bad risk or from bad to good risk.

This helped investigate how sensitive each model was to small changes in financial characteristics.

## Technologies Used

- **Python:** Used to implement the rule-based algorithms.
- **Pandas:** Used to read and organise the dataset.
- **NumPy:** Used for numerical operations.
- **Scikit-learn:** Used for data splitting and performance evaluation.
- **Matplotlib:** Used to produce graphs and confusion matrices.
- **SciPy:** Used for statistical testing.
- **Jupyter Notebook:** Used to develop, run and document the experiments.

## How to Run the Project

1. Download or clone this GitHub repository.
2. Open the project folder in VS Code or Jupyter Notebook.
3. Install the required Python libraries using:

   `pip install -r requirements.txt`

4. Keep `training_data.csv` and `test_data.csv` in the same folder as the relevant notebooks.
5. Open the notebooks and select **Run All**.
6. Check the generated graphs, CSV files and evaluation results.

The advanced analysis also requires `model_2_rule_ablation_8_vs_14.ipynb` in the same working folder because the script reuses its rule definitions.

## Limitations

The rules and classification thresholds were manually selected for experimental purposes. They are not based on official lending policies.

The models were evaluated using one credit risk dataset, so their results may differ when applied to other data.

The additional rule-removal experiments were exploratory because the validation records had already been examined.

The models are intended to demonstrate rule-based AI methods and should not be used to make real lending decisions.

## Conclusion

The experiments showed that adding more IF–THEN rules does not always improve credit risk classification.

The simple model achieved the strongest overall results, but the rule-ablation experiments showed that certain additional conditions can improve predictions within the weighted model.

The main finding is that the selection, weighting and interaction of rules are important when designing a rule-based AI system.

