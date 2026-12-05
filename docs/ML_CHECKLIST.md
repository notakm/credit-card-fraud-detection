# ML Project Checklist

A list of questions to answer, in order, when building a machine learning project on tabular data. Nobody memorises "the steps". You answer these questions, and the steps follow.

Each step below has three parts:
- **The question** to ask yourself.
- **In this project:** what the answer was for credit card fraud, with the real numbers.
- **Pitfalls:** mistakes beginners often make at this step.

---

## 1. What's the goal, and what does a mistake cost?

**In this project:** Flag fraudulent transactions. Missing a fraud (false negative) costs much more than a false alarm (false positive). Fraud is only 0.17% of the data, so accuracy is useless. I chose **PR-AUC** as the main metric, and **recall** (how many frauds I catch) as the target when picking a threshold.

**Pitfalls:**
- Picking accuracy by default. On imbalanced data, a model that always says "normal" gets 99.8%.
- Starting to code before deciding how you'll measure success.

## 2. What does the data look like? (EDA)

**In this project:** 284,807 rows, 31 columns (`Time`, `Amount`, V1–V28 from PCA, `Class`). No missing values. **1,081 duplicate rows** dropped. Fraud rate **0.17%** (very imbalanced). `Amount` and `Time` are on a different scale from the V features, so they need scaling.

**Checklist:** shape, data types, missing values, duplicates, class balance, distributions of key features, features vs. target.

**Pitfalls:**
- Skipping duplicates. They can leak between train and test and inflate your scores.
- Not checking class balance. That one number changes the whole project.

## 3. How will I test honestly?

**In this project:** Split into train and test **first** (80/20, **stratified** so both have 0.17% fraud). The test set (56,746 rows, 95 frauds) was not touched until the very end. Scaling was fitted on train only. Resampling (SMOTE, undersampling) was applied **only to training data**, inside the CV folds.

**Pitfalls:**
- Scaling or resampling before splitting. Information from the test set leaks into training (data leakage).
- Looking at test results, changing something, and looking again. Then the test set is no longer honest.
- Not stratifying on imbalanced data. A random split can leave very few frauds in the test set.

## 4. What's the dumbest possible model?

**In this project:** A Dummy model that always predicts "normal": **accuracy 0.998, recall 0**. It catches zero frauds. Every real model has to beat it on the metric that matters.

**Pitfalls:**
- Skipping the baseline. Without it you can't tell whether 99.9% accuracy is good (it isn't, here).

## 5. What's a simple, real model?

**In this project:** Logistic Regression, **PR-AUC 0.692**. Already far better than the dummy, and easy to understand.

**Pitfalls:**
- Jumping straight to the fanciest model. A simple model tells you how hard the problem is.
- Forgetting to scale features for linear models.

## 6. Can a stronger model do better?

**In this project:** Random Forest **PR-AUC 0.797**, XGBoost **PR-AUC 0.826**. XGBoost won on my chosen metric, so it became the main model.

**Pitfalls:**
- Comparing models on different metrics or different data splits.
- Choosing a model because it's popular rather than because it scores better on *your* metric.

## 7. Is there a special problem to fix?

**In this project:** The special problem was **class imbalance**. I tried class weights, SMOTE and undersampling, compared with **5-fold cross-validation** on training data (PR-AUC):

| Method | CV PR-AUC |
|---|---|
| Plain XGBoost | 0.843 ± 0.028 |
| Class weights | 0.849 ± 0.028 |
| SMOTE | 0.848 ± 0.029 |
| Undersampling | 0.698 (on test, much worse) |

The differences between plain, weights and SMOTE are smaller than the ± spread, so they **tie**. When methods tie, **keep the simplest**: plain XGBoost.

**Pitfalls:**
- Assuming SMOTE always helps. Test it.
- Calling a 0.006 improvement a win when the spread is 0.028. That's noise.
- Applying SMOTE before cross-validation (leakage).

## 8. Where do I draw the line? (threshold)

**In this project:** A model outputs a probability, and the default cut-off of 0.5 isn't always best. I picked the threshold using **out-of-fold predictions on the training data** (target about 80% recall), never using the test set. Result: threshold **0.208**. On the test set, checked once: **precision 0.948, recall 0.768**, catching **73 of 95 frauds** with about 4 false alarms.

**Pitfalls:**
- Tuning the threshold on the test set. Then your test score is optimistic.
- Leaving it at 0.5 without thinking about the cost of each mistake.

## 9. Why does it decide what it decides? (explainability)

**In this project:** SHAP showed the top features are **V14, V4, V12, V10**. Low V14/V12/V10 and high V4 push a transaction toward fraud.

**Pitfalls:**
- Shipping a model you can't explain. Banks and regulators will ask why a transaction was blocked.
- Reading SHAP as cause and effect. It explains the model, not the real world.

## 10. How will someone use it? (deployment)

**In this project:** Saved the model, the scaler and the threshold together (they must match). Built a **FastAPI** service (`/health`, `/predict`) and a **Streamlit** app, and packaged both with **Docker Compose** so anyone can run them with one command.

**Pitfalls:**
- Saving the model but not the scaler or threshold. Predictions will then be wrong.
- "Works on my machine". Pin your requirements and use Docker.

## 11. How do I explain it? (communication)

**In this project:** The README shows the results table, the key decisions with the reasons behind them, and the limitations (anonymised features, only 95 test frauds, old data).

**Pitfalls:**
- Only showing the best number. Explain the decisions and admit the limitations. That's what reviewers and interviewers look for.

---

## The habit at every step: does this number make sense?

After every result, stop and ask whether it's believable. Examples from this project:

- **99.8% accuracy with recall 0** → suspicious. The model just predicts "normal" every time.
- **A gain of 0.006 PR-AUC with a spread of ±0.028** → probably noise, not a real improvement.
- **Only 95 frauds in the test set** → one or two frauds change recall by 1–2%, so small differences may be luck.
- **A score that's too good** (like 1.000) → look for leakage: duplicates, the target hiding in a feature, or scaling before splitting.

## How to become independent

1. **Rebuild this project from a blank notebook**, using only this checklist. Look up *syntax* (docs, Google) but not the steps. When you get stuck, write down where. That's your gap to study.
2. **Do a new dataset on your own**, for example Kaggle's *Telco Customer Churn* or *Heart Disease*. Same checklist, different problem.
3. **Compare with others** only after you've finished: read the top Kaggle notebooks for that dataset and compare their choices with yours.
