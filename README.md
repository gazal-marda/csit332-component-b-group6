# CSIT332 Semester Project - Component B (The Runs)

**Group 6**

Contributors: Gazal, Brij, Heena

This is Component B: the pilot dataset (`synthetic_pilot.csv`, 20,000 rows, features f1 to f10 and a binary label y with about 20% positives) run through six classifiers at four sample sizes.

**Week 1** built the study arm. For each sample size (50, 100, 200, 500) we do 100 replicates. In each replicate we draw a stratified random sample of that size, run stratified 5-fold cross-validation, and record the AUC of the six classifiers on every fold. That gives 4 x 100 x 6 x 5 = 12,000 rows in `results.csv`.

**Week 2** added the truth arm. We split the data into a 14,000-row study pool and a 6,000-row frozen test set that nothing ever trains on (stratified, seed 13). `results.csv` was re-run so every sample now comes from the pool only, not the full 20,000 rows. For each sample size we also fit the six classifiers on the same training folds the study arm used and scored them on the frozen set instead, which gives their true AUC at that sample size (`truth.csv`). We did the same with ten 90% subsets of the pool for the asymptotic, abundant-data row, and recorded how much those ten fits vary (`stability.csv`).

## Files

| File | What it is |
|---|---|
| `run_pilot.py` | the study-arm runner: splits the data into pool and frozen set, draws samples from the pool, produces `results.csv` |
| `truth.py` | the truth arm: builds `truth.csv` and `stability.csv` from the same pool and frozen set |
| `results.csv` | 12,000 rows: dataset_id, protocol_id, n_sub, replicate_id, classifier_id, fold_id, auc |
| `truth.csv` | true AUC per classifier per sample size, plus the asymptotic row: dataset_id, classifier_id, n_sub, true_auc |
| `stability.csv` | mean, standard deviation and range of the ten asymptotic fits, per classifier |
| `check_results.py` | checks the format of `results.csv`, `truth.csv` and `stability.csv`, reruns a few replicates to confirm they match, and prints the summary table |
| `summary_by_classifier.csv` | mean, spread and min/max of study-arm AUC per classifier and sample size (made by `check_results.py`) |
| `Week1_note.pdf` | the Week 1 note: run time, what surprised us, and our list of ambiguities |
| `Week2_note.pdf` | the Week 2 note: true AUC table, which classifier is actually best at each sample size, and the stability numbers |
| `run_log.txt` | console output from `run_pilot.py` |
| `truth_log.txt` | console output from `truth.py` |
| `check_output.txt` | console output from `check_results.py` |
| `requirements.txt` | python packages needed |
| `data/` | put `synthetic_pilot.csv` here (not committed, download it from the LMS) |

## How to run

```
pip install -r requirements.txt
python run_pilot.py
python truth.py
python check_results.py
```

`run_pilot.py` and `truth.py` both read `data/synthetic_pilot.csv` by default, and both do their own pool/frozen split from the same seed so they always agree on which rows are in the pool and which are frozen. You can give either one a different path, for example `python run_pilot.py path/to/file.csv`. The full run of `run_pilot.py` takes a few minutes, and `truth.py` takes a bit longer because every fit is scored on the 6,000-row frozen set.

We used Python 3.12.3, numpy 2.4.4, pandas 3.0.2 and scikit-learn 1.8.0.

## Classifiers

| classifier_id | model | settings |
|---|---|---|
| logreg | LogisticRegression | C=1.0, max_iter=1000, random_state=0 |
| knn | KNeighborsClassifier | n_neighbors=5 |
| dtree | DecisionTreeClassifier | max_depth=5, random_state=0 |
| svm | SVC | kernel="rbf", C=1.0, gamma="scale", probability=True, random_state=0 |
| rf | RandomForestClassifier | n_estimators=100, random_state=0 |
| gb | HistGradientBoostingClassifier | max_iter=100, random_state=0 |

## Choices we made where the instructions did not say

- The seed for a replicate is `n_sub * 10000 + replicate_id`. The same seed is used for drawing the sample and for shuffling the folds.
- `replicate_id` goes from 1 to 100 and `fold_id` from 1 to 5.
- The sample is drawn with `train_test_split(..., stratify=y)`, so the share of positives stays close to the 20% in the full data.
- Folds come from `StratifiedKFold` with `shuffle=True`.
- A fresh copy of each classifier is fitted on every fold.
- AUC is computed from `predict_proba(...)[:, 1]` for all six classifiers, including the SVM.
- AUC values are saved without rounding.
- Rows in `results.csv` are ordered by n_sub, replicate, classifier, then fold.
- The pool/frozen split is 70/30, stratified on y, with `random_state=13`.
- The truth arm uses replicate_id 1 to 50, the same seeds the study arm already uses for those replicates, so the sample and folds are identical between the two arms. Only the test data differs: the held-out fifth for the study arm, the frozen 6,000 rows for the truth arm.
- The ten asymptotic subsets are 90% of the pool, stratified, with seeds 700000 to 700009.
- `truth.csv` stores `n_sub` as 50, 100, 200, 500 or the word `asymptotic`.

More detail on these is in the Week 1 and Week 2 notes.
