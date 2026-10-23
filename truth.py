import sys
import time

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

from run_pilot import (DATA_PATH, DATASET_ID, FEATURES, SAMPLE_SIZES,
                       draw_sample, get_classifiers, make_splits,
                       split_pool_frozen)

TRUTH_OUT_PATH = "truth.csv"
STABILITY_OUT_PATH = "stability.csv"
N_TRUTH_REPLICATES = 50
N_ASYMPTOTIC_FITS = 10
ASYMPTOTIC_TRAIN_FRACTION = 0.9
ASYMPTOTIC_SEED_BASE = 700000
TRUTH_COLUMNS = ["dataset_id", "classifier_id", "n_sub", "true_auc"]


def truth_for_size(pool, X_frozen, y_frozen, n_sub):
    base_models = get_classifiers()
    replicate_means = {classifier_id: [] for classifier_id in base_models}
    for replicate_id in range(1, N_TRUTH_REPLICATES + 1):
        sample = draw_sample(pool, n_sub, replicate_id)
        X = sample[FEATURES].to_numpy()
        y = sample["y"].to_numpy()
        splits = make_splits(y, n_sub, replicate_id)
        for classifier_id, base_model in base_models.items():
            fold_aucs = []
            for train_idx, _ in splits:
                model = clone(base_model)
                model.fit(X[train_idx], y[train_idx])
                scores = model.predict_proba(X_frozen)[:, 1]
                fold_aucs.append(roc_auc_score(y_frozen, scores))
            replicate_means[classifier_id].append(np.mean(fold_aucs))
    return {classifier_id: np.mean(values) for classifier_id, values in replicate_means.items()}


def asymptotic_fits(pool, X_frozen, y_frozen):
    base_models = get_classifiers()
    fits = {classifier_id: [] for classifier_id in base_models}
    for i in range(N_ASYMPTOTIC_FITS):
        seed = ASYMPTOTIC_SEED_BASE + i
        subset, _ = train_test_split(pool, train_size=ASYMPTOTIC_TRAIN_FRACTION, stratify=pool["y"], random_state=seed)
        X = subset[FEATURES].to_numpy()
        y = subset["y"].to_numpy()
        for classifier_id, base_model in base_models.items():
            model = clone(base_model)
            model.fit(X, y)
            scores = model.predict_proba(X_frozen)[:, 1]
            fits[classifier_id].append(roc_auc_score(y_frozen, scores))
    return fits


def main():
    data_path = sys.argv[1] if len(sys.argv) > 1 else DATA_PATH
    data = pd.read_csv(data_path)
    pool, frozen = split_pool_frozen(data)
    print("study pool:", len(pool), "rows, frozen test set:", len(frozen), "rows", flush=True)

    X_frozen = frozen[FEATURES].to_numpy()
    y_frozen = frozen["y"].to_numpy()

    classifier_order = list(get_classifiers())
    rows = []
    start = time.time()

    for n_sub in SAMPLE_SIZES:
        t = time.time()
        truth = truth_for_size(pool, X_frozen, y_frozen, n_sub)
        for classifier_id in classifier_order:
            rows.append([DATASET_ID, classifier_id, n_sub, truth[classifier_id]])
        print(f"n_sub={n_sub}  done in {time.time()-t:.0f}s", flush=True)

    t = time.time()
    fits = asymptotic_fits(pool, X_frozen, y_frozen)
    print(f"asymptotic fits done in {time.time()-t:.0f}s", flush=True)

    stability_rows = []
    for classifier_id in classifier_order:
        values = np.array(fits[classifier_id])
        mean_auc = values.mean()
        std_auc = values.std(ddof=1)
        range_auc = values.max() - values.min()
        rows.append([DATASET_ID, classifier_id, "asymptotic", mean_auc])
        stability_rows.append([classifier_id, mean_auc, std_auc, range_auc])

    truth = pd.DataFrame(rows, columns=TRUTH_COLUMNS)
    truth.to_csv(TRUTH_OUT_PATH, index=False)

    stability = pd.DataFrame(stability_rows, columns=["classifier_id", "mean_auc", "std_auc", "range_auc"])
    stability.to_csv(STABILITY_OUT_PATH, index=False, float_format="%.4f")

    total = time.time() - start
    print(f"wrote {len(truth)} rows to {TRUTH_OUT_PATH}")
    print(f"wrote {len(stability)} rows to {STABILITY_OUT_PATH}")
    print(f"total time: {total:.0f} seconds ({total / 60:.1f} minutes)")


if __name__ == "__main__":
    main()
