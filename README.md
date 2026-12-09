# CSIT332 Semester Project - Component B (Group 6)

**Group 6:** Gazal, Brij, Heena

**Component B:** the simulated studies. For each dataset we draw many random samples of different sizes, score six classifiers on them (the study arm), and work out each classifier's true AUC at each sample size by scoring on a frozen test set that nothing trains on (the truth arm).

We are the catch-up group in Step 4. This repository implements the Step 3 specification, validates it on the synthetic pilot against the reference values and against Group 5, and cross-checks Group 5's results on magic_gamma and adult.

## Setup

Python 3.12.3. Every result in this repository was produced with the versions pinned in `requirements.txt` (numpy, pandas, scipy, scikit-learn, joblib and threadpoolctl).

```
pip install -r requirements.txt
```

The three thread variables (`OMP_NUM_THREADS`, `OPENBLAS_NUM_THREADS`, `MKL_NUM_THREADS`) are set to 1 before numpy is imported, and the random forest uses `n_jobs=1`. Speed comes from running replicates in separate processes, for example `export CSIT332_N_JOBS=4`. The results are the same for any number of jobs, and `python check_rf_reproducibility.py` tests this for the random forest.

## Files

| File | What it does |
|---|---|
| `run_pilot.py` | study arm: split80 and cv5 at n = 50, 100, 200, 500, 1000, 2000 with 100 replicates each |
| `truth.py` | truth arm: true AUC at each sample size and the asymptotic row, plus the stability file |
| `check_results.py` | checks every output file, reruns replicates from scratch, writes a summary table |
| `check_rf_reproducibility.py` | checks that the random forest gives identical numbers across repeats and across 1 and 4 parallel jobs |
| `best_table.py` | builds the table of the best classifier at each sample size, for each dataset |
| `compare_with_group5.py` | compares our truth with Group 5's, cell by cell |
| `compare_with_reference.py` | compares our truth with `reference_truth_v2.csv` |
| `compare_study_with_reference.py` | compares our study-arm results with `reference_results_v2.csv`, cell by cell |
| `results/<dataset_id>/` | the outputs for one dataset (listed below) |
| `validation/` | the synthetic pilot checks and comparisons |
| `manifests/` | the preparing groups' `manifest.csv` files |
| `group5_results/<dataset_id>/` | copies of Group 5's truth files |
| `data/`, `splits/` | the dataset csv files and the committed splits (not committed to git) |

Files in `results/<dataset_id>/`:

| File | What it holds |
|---|---|
| `results_<dataset_id>.csv` | dataset_id, protocol_id, n_sub, replicate_id, classifier_id, repeat_id, fold_id, auc |
| `results_<dataset_id>_skipped.csv` | every skipped sample size and why (a header only means none were skipped) |
| `results_<dataset_id>_runinfo.txt` | the dataset's row and feature counts, split used, pool and frozen sizes, operating system, cpu, cores, library versions and run time of the study arm |
| `truth_<dataset_id>.csv` | dataset_id, classifier_id, n_sub, true_auc, with an `asymptotic` row for each classifier |
| `stability_<dataset_id>.csv` | classifier_id, mean, sd, range over the ten asymptotic fits (same layout as `reference_stability_v2.csv`) |
| `truth_<dataset_id>_runinfo.txt` | the same machine details and run time for the truth arm, plus the frozen-subset seed and the number of rows used for the asymptotic fits |
| `results_<dataset_id>_summary_by_classifier.csv` | mean AUC, spread and number of times each classifier was top, per protocol and sample size |

`results/best_classifier_by_size.csv` (and a wide version) holds the best classifier at each sample size for every dataset in `results/`. It is built by `python best_table.py`.

## Synthetic pilot

The pilot has no split from Component A, so it makes its own 70/30 stratified split with `random_state=332`, the course split seed.

```
python run_pilot.py data/synthetic_pilot.csv synthetic_pilot results/synthetic_pilot/results_synthetic_pilot.csv
python truth.py data/synthetic_pilot.csv synthetic_pilot results/synthetic_pilot/truth_synthetic_pilot.csv results/synthetic_pilot/stability_synthetic_pilot.csv
python check_results.py results/synthetic_pilot/results_synthetic_pilot.csv data/synthetic_pilot.csv synthetic_pilot results/synthetic_pilot/truth_synthetic_pilot.csv results/synthetic_pilot/stability_synthetic_pilot.csv validation/reference_truth_v2.csv
python compare_with_reference.py
python compare_study_with_reference.py results/synthetic_pilot/results_synthetic_pilot.csv reference_results_v2.csv
python check_rf_reproducibility.py
python best_table.py
python compare_with_group5.py results/synthetic_pilot/truth_synthetic_pilot.csv group5_results/synthetic_pilot/truth_synthetic_pilot.csv validation/comparison_with_group5_synthetic_pilot.csv
```

`validation/reference_truth_v2.csv` is the reference file from the LMS. `reference_results_v2.csv` is about 4 MB, so it is not committed; download it from the LMS into the repository folder before running `compare_study_with_reference.py`.

## Real datasets

Real datasets always use the committed split and checksum of the group that prepared them. The scripts read the md5 and the split file from the manifest in `CSIT332_MANIFEST`, stop if the md5 of the csv does not match, and stop if no split file is found. The md5 check accepts the file as written, or with Unix or Windows line endings, because Group 1's manifest was written on Windows.

Group 7's split files are csv files with `row_index` and `split` columns, and Group 5's report says Group 1's are json files. The loader reads a csv with a `row_index` (or `index`) column and a `split` column (values pool and test), a json file with a list of frozen rows under a key that contains `test` or `frozen` (it prints the keys it found if there is none), or a csv with a single column of frozen row numbers. It stops if a row is listed twice or is outside the dataset.

### magic_gamma (Group 7)

Group 7's repository is `ibrahgraphix/csit332_project_group7`. Their script prepares it, and their profile table lists magic_gamma as 19,020 rows, 10 features, prevalence 35.16%, split seed 332, pool 13,314 rows and test 5,706 rows.

```
git clone https://github.com/ibrahgraphix/csit332_project_group7.git
cd csit332_project_group7/scripts
pip install pandas scikit-learn
python prepare_magic_gamma.py ../out
```

The script prints the rows, features, prevalence, seed and md5 and writes the csv into `out`. Copy that csv to `data/magic_gamma.csv` here, copy their `manifest.csv` to `manifests/group7_manifest.csv`, and copy `splits/magic_gamma_split.csv` into `splits/`. Our run should then print `pool 13314, frozen 5706`.

```
export CSIT332_N_JOBS=4
export CSIT332_MANIFEST=manifests/group7_manifest.csv
python run_pilot.py data/magic_gamma.csv magic_gamma results/magic_gamma/results_magic_gamma.csv
python truth.py data/magic_gamma.csv magic_gamma results/magic_gamma/truth_magic_gamma.csv results/magic_gamma/stability_magic_gamma.csv
python check_results.py results/magic_gamma/results_magic_gamma.csv data/magic_gamma.csv magic_gamma results/magic_gamma/truth_magic_gamma.csv results/magic_gamma/stability_magic_gamma.csv
python compare_with_group5.py results/magic_gamma/truth_magic_gamma.csv group5_results/magic_gamma/truth_magic_gamma.csv results/magic_gamma/comparison_with_group5.csv
```

### adult (Group 1)

We use Group 1's version of adult (48,842 rows, 96 features), the same one Group 5 used. Group 7's repository also contains an adult (45,222 rows, 80 features), which is a different version and must not be used here. Its committed split has a pool of 34,189 rows and a frozen set of 14,653 rows, so truth is scored on a fixed stratified 10,000 of them. Group 1's repository is `LIMOUS007/CSIT332_project_group1`, and its script downloads OpenML dataset 1590:

```
git clone https://github.com/LIMOUS007/CSIT332_project_group1.git
cd CSIT332_project_group1
pip install openml pandas numpy scikit-learn
python prep/prepare_adult.py
```

Copy the `data/adult_clean.csv` it writes to `data/adult.csv` here, copy Group 1's `manifest.csv` to `manifests/group1_manifest.csv`, and copy the split file named in that manifest for adult into `splits/`. Our run should print `pool 34189, frozen 14653`.

```
export CSIT332_N_JOBS=4
export CSIT332_MANIFEST=manifests/group1_manifest.csv
python run_pilot.py data/adult.csv adult results/adult/results_adult.csv
python truth.py data/adult.csv adult results/adult/truth_adult.csv results/adult/stability_adult.csv
python check_results.py results/adult/results_adult.csv data/adult.csv adult results/adult/truth_adult.csv results/adult/stability_adult.csv
python compare_with_group5.py results/adult/truth_adult.csv group5_results/adult/truth_adult.csv results/adult/comparison_with_group5.csv
```

After the real datasets have finished, run `python best_table.py` again so the best-classifier table covers them.

`manifests/` already holds Group 7's and Group 1's `manifest.csv`. The split files are not committed here: copy `splits/magic_gamma_split.csv` from Group 7's repository and `data/adult_split.json` from Group 1's into `splits/`.

### Comparing with Group 5

Group 5's repository is `rk4500/CSIT332-Component-B`. Their truth and stability files for synthetic_pilot, magic_gamma and adult are copied into `group5_results/<dataset_id>/`, taken from their commit e40f77c (8 December). The comparison is only meaningful if both of us used the same dataset file and the same split. Both of us check the md5 against the same manifest. The frozen set changes AUC by about 0.004 to 0.006 on its own, so a different split would show up as a difference that is not an implementation difference.

## What the code does

**Pool and frozen set.** Each dataset is split into a study pool and a frozen test set, and every sample is drawn from the pool only. If the frozen set has more than 10,000 rows, truth is scored on a stratified subset of 10,000 of them, drawn with `random_state=332`.

**Draws and the five-positive rule.** A draw of size `n_sub` has `round(n_sub * prevalence)` positives, using the prevalence of the pool, and the draw is stratified. If that number is below 5, or `n_sub` is larger than the pool, the sample size is skipped for the whole dataset and written to `results_skipped.csv`.

**Seeds.** Every seed comes from the dataset id, `n_sub` and `replicate_id` (a sha256 of that text plus a tag for what the seed is for), including the ten asymptotic fits. So two datasets never share a seed, and replicate 7 at `n_sub=200` is the same 200 rows in both protocols. The pilot split and the frozen subset use the course seed 332.

**Classifiers.** Each one is a pipeline with a `StandardScaler` that is fitted inside every training fold.

| classifier_id | model | settings |
|---|---|---|
| logreg | LogisticRegression | C=1.0, max_iter=1000, random_state=0 |
| knn | KNeighborsClassifier | n_neighbors=5 |
| dtree | DecisionTreeClassifier | max_depth=5, random_state=0 |
| svm | SVC | kernel="rbf", C=1.0, gamma="scale", random_state=0 |
| rf | RandomForestClassifier | n_estimators=100, n_jobs=1, random_state=0 |
| gb | HistGradientBoostingClassifier | max_iter=100, random_state=0 |

The SVM is scored with `decision_function` (no `probability=True`). The other five use `predict_proba(...)[:, 1]`.

**Protocols.** `split80` is one stratified 80/20 split inside the sample. `cv5` is stratified 5-fold cross-validation. Both use 100 replicates at all six sample sizes. Repeated cross-validation is not run, so `repeat_id` is 1 everywhere. For split80 `fold_id` is 1.

**Truth arm.** For each sample size and each of replicates 1 to 50, the classifier is fitted on the training rows of each cv5 fold (the same draw and folds as the study arm) and scored on the frozen rows. The five fold values are averaged, then the 50 replicates are averaged. For the asymptotic row each classifier is fitted ten times on a stratified random subset of the pool with 20,000 rows or 90% of the pool, whichever is smaller, and scored on the frozen rows. `stability_<dataset_id>.csv` has the mean, the standard deviation (n - 1) and the range of those ten fits.

## Synthetic pilot results

All the checks in `check_results.py` pass on the pilot except the 0.01 reference check described below: file format, skipped list, pool and frozen set, same seed gives the same sample, every fold has both classes, reruns match the stored results (including the truth at n = 50), and the stability file. The output is in `validation/check_output_synthetic_pilot.txt`.

**Random forest reproducibility.** With the threads fixed to 1 and `n_jobs=1`, the random forest now reproduces. Running the same replicates twice, and running them with 1 job and with 4 jobs, gives identical numbers for all six classifiers in the study arm (432 rows, 72 of them random forest) and in the truth arm. The output is in `validation/rf_reproducibility.txt`.

**Against the reference values.** Our truth was compared with all 42 values of `reference_truth_v2.csv` from the LMS. 40 of the 42 are within 0.01. The two that are not are knn at 100 rows (0.0132 below the reference) and rf at 100 rows (0.0128 below). Averaged over all 42 cells our values are 0.002 below the reference. On the abundant-data row they are on average equal to it, and the largest single difference there is 0.0062. The comparison is in `validation/truth_comparison_synthetic_pilot.csv`.

**Stability against the reference.** Our ten asymptotic fits have means within 0.0062 of `reference_stability_v2.csv` for every classifier, and the standard deviations are of the same size as the reference ones (all below 0.004).

**Study arm against the reference results.** `compare_study_with_reference.py` compares the mean AUC of every split80 and cv5 cell (72 cells) with `reference_results_v2.csv`. The mean difference is -0.0018 and 54 of the 72 cells are within 0.01. The cells that are further apart are at small sizes, where one replicate's AUC varies a lot, so we also scaled each difference by its standard error. 3 of the 72 cells are more than 2 standard errors apart and none are more than 3, which is about what chance alone gives for 72 cells. The output is in `validation/study_arm_vs_reference_results_synthetic_pilot.csv`.

**Against Group 5.** Group 5's pilot truth is their `results/synthetic_pilot/truth_synthetic_pilot.csv` (copied into `group5_results/synthetic_pilot/`). All 42 cells are within 0.01. The largest difference is 0.0098 (gb at 50 rows), the mean absolute difference is 0.0033, and the abundant-data row differs by at most 0.0025. Both of us are below the reference for all classifiers at 100 rows, and both are 0.003 to 0.008 below it for rf and dtree at 1,000 and 2,000 rows. Fitting on all n rows instead of four-fifths closes most of the rf gap but not clearly the others, so we do not know the cause, and we followed the Step 3 procedure of fitting on the cv5 training folds.

**Best classifier by true AUC.** logreg at 50, 100 and 200 rows (at 200 it leads svm by only 0.0007), svm at 500, 1,000 and 2,000 rows, and gb with abundant data (0.8388 against svm 0.8224).

The pilot results in this repository were produced on a Linux machine with 1 core, see `results_synthetic_pilot_runinfo.txt` and `truth_synthetic_pilot_runinfo.txt` in `results/synthetic_pilot/` for the machine, library versions and run times.

## Real dataset results

Both datasets were run with split80 and cv5 at all six sample sizes (100 replicates) plus the truth arm. Repeated CV was skipped, as Step 4 allows for Group 6. No sample size was skipped on either dataset.

| | magic_gamma | adult |
|---|---|---|
| Prepared by | Group 7, `prepare_magic_gamma.py` | Group 1, `prep/prepare_adult.py` |
| MD5 | `29cc560f9ee144872fbede691ee3e50c`, matches the manifest | `3c71bea73676ab941bdbd2c0193bc291`, matches the manifest's `f4d5087d824677a47d3d509406535c18` after converting to Windows line endings |
| Pool / frozen | 13,314 / 5,706 | 34,189 / 14,653 (truth scored on 10,000) |
| Checks in `check_results.py` | all 8 pass | all 8 pass |
| Run time (2 cores) | study 599 s, truth 402 s | study 826 s, truth 744 s |

The check output is in `validation/check_output_<dataset_id>.txt`.

**Best classifier by true AUC** (from `results/best_classifier_by_size.csv`):

| dataset | 50 | 100 | 200 | 500 | 1000 | 2000 | abundant data |
|---|---|---|---|---|---|---|---|
| synthetic_pilot | logreg | logreg | logreg | svm | svm | svm | gb |
| magic_gamma | svm | rf | rf | rf | rf | rf | gb |
| adult | rf | rf | rf | rf | rf | gb | gb |

On all three datasets the best classifier at n = 100 is different from the best with abundant data. Two of these are near ties: on magic_gamma gb is ahead of rf with abundant data by only 0.0008, and on adult at n = 2000 gb, logreg and rf are within 0.001.

**Against Group 5.** We used the same data files (same MD5) and the same committed splits as Group 5. The comparison files are `results/<dataset_id>/comparison_with_group5.csv` and `.txt`.

| dataset | cells within 0.01 | mean absolute difference | largest difference | largest on the abundant-data row | same best classifier at every size |
|---|---|---|---|---|---|
| synthetic_pilot | 42 of 42 | 0.0033 | 0.0098 (gb, 50) | 0.0025 | yes |
| magic_gamma | 41 of 42 | 0.0021 | 0.0156 (logreg, 50) | 0.0008 | yes |
| adult | 41 of 42 | 0.0022 | 0.0108 (dtree, 100) | 0.0008 | yes |

The largest differences are all at n = 50 or 100. The seed formula is each group's own choice, so our 50 truth replicates are different rows from Group 5's, and at the smallest sizes that alone moves the average. From n = 500 up the two versions differ by at most 0.0043 on adult and 0.0015 on magic_gamma.

## Choices where the instructions did not say

- `replicate_id` and `fold_id` start at 1.
- Folds come from `StratifiedKFold` with `shuffle=True`.
- AUC values are saved without rounding in `results_<dataset_id>.csv` and `truth_<dataset_id>.csv`, and in new `stability_<dataset_id>.csv` files. The pilot stability file was written before the layout change and keeps four decimals.
- The pilot split uses seed 332 because it is the seed used for every committed split in the project.
