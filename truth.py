import os

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_var] = "1"

import sys
import time

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.base import clone
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

from run_pilot import (BASE_RANDOM_STATE, DATA_PATH, DATASET_ID, FROZEN_CAP_SEED, N_JOBS, cap_frozen,
                       derive_seed, draw_sample, get_classifiers, infer_feature_columns, load_data,
                       make_splits, plan_cells, resolve_inputs, score_estimator, split_pool_frozen,
                       write_run_info)

TRUTH_OUT_PATH = os.environ.get("CSIT332_TRUTH_OUT", "truth.csv")
STABILITY_OUT_PATH = os.environ.get("CSIT332_STABILITY_OUT", "stability.csv")
N_TRUTH_REPLICATES = int(os.environ.get("CSIT332_N_TRUTH_REPLICATES", "50"))
N_ASYMPTOTIC_FITS = int(os.environ.get("CSIT332_N_ASYMPTOTIC_FITS", "10"))
ASYMPTOTIC_TRAIN_FRACTION = 0.9
ASYMPTOTIC_MAX_ROWS = 20000
TRUTH_COLUMNS = ["dataset_id", "classifier_id", "n_sub", "true_auc"]


def _truth_replicate(pool, X_frozen, y_frozen, feature_cols, n_sub, replicate_id, dataset_id):
    sample = draw_sample(pool, n_sub, replicate_id, dataset_id)
    X, y = sample[feature_cols].to_numpy(), sample["y"].to_numpy()
    splits = make_splits(y, n_sub, replicate_id, "cv5", dataset_id)
    out = {}
    for classifier_id, base in get_classifiers(BASE_RANDOM_STATE).items():
        aucs = []
        for tr, _ in splits:
            model = clone(base).fit(X[tr], y[tr])
            aucs.append(roc_auc_score(y_frozen, score_estimator(model, X_frozen)))
        out[classifier_id] = float(np.mean(aucs))
    return out


def truth_for_size(pool, X_frozen, y_frozen, feature_cols, n_sub, dataset_id=DATASET_ID):
    reps = Parallel(n_jobs=N_JOBS)(
        delayed(_truth_replicate)(pool, X_frozen, y_frozen, feature_cols, n_sub, r, dataset_id)
        for r in range(1, N_TRUTH_REPLICATES + 1))
    return {c: float(np.mean([r[c] for r in reps])) for c in get_classifiers()}


def _asymptotic_one(pool, X_frozen, y_frozen, feature_cols, i, train_rows, dataset_id):
    subset, _ = train_test_split(pool, train_size=train_rows, stratify=pool["y"].to_numpy(),
                                 random_state=derive_seed(dataset_id, 0, i, "asymptotic"))
    X, y = subset[feature_cols].to_numpy(), subset["y"].to_numpy()
    out = {}
    for classifier_id, base in get_classifiers(BASE_RANDOM_STATE).items():
        model = clone(base).fit(X, y)
        out[classifier_id] = float(roc_auc_score(y_frozen, score_estimator(model, X_frozen)))
    return out


def asymptotic_train_rows(pool):
    return min(ASYMPTOTIC_MAX_ROWS, int(ASYMPTOTIC_TRAIN_FRACTION * len(pool)))


def asymptotic_fits(pool, X_frozen, y_frozen, feature_cols, dataset_id=DATASET_ID):
    rows = asymptotic_train_rows(pool)
    res = Parallel(n_jobs=N_JOBS)(
        delayed(_asymptotic_one)(pool, X_frozen, y_frozen, feature_cols, i, rows, dataset_id)
        for i in range(N_ASYMPTOTIC_FITS))
    return {c: [r[c] for r in res] for c in get_classifiers()}


def main():
    data_path = sys.argv[1] if len(sys.argv) > 1 else DATA_PATH
    dataset_id = sys.argv[2] if len(sys.argv) > 2 else DATASET_ID
    truth_out = sys.argv[3] if len(sys.argv) > 3 else TRUTH_OUT_PATH
    stability_out = sys.argv[4] if len(sys.argv) > 4 else STABILITY_OUT_PATH

    for out_file in (truth_out, stability_out):
        os.makedirs(os.path.dirname(out_file) or ".", exist_ok=True)
    expected_md5, split_file = resolve_inputs(dataset_id)
    df = load_data(data_path, expected_md5)
    feature_cols = infer_feature_columns(df)
    pool, frozen_full = split_pool_frozen(df, split_file)
    frozen = cap_frozen(frozen_full, dataset_id)
    feasible, _ = plan_cells(pool, dataset_id)
    print(f"dataset={dataset_id} pool={len(pool)} frozen={len(frozen_full)} "
          f"scored on {len(frozen)} rows; asymptotic fits on {asymptotic_train_rows(pool)} rows", flush=True)

    X_frozen, y_frozen = frozen[feature_cols].to_numpy(), frozen["y"].to_numpy()
    order = list(get_classifiers())
    rows, start = [], time.time()
    for n_sub in feasible:
        t = time.time()
        truth = truth_for_size(pool, X_frozen, y_frozen, feature_cols, n_sub, dataset_id)
        rows.extend([dataset_id, c, n_sub, truth[c]] for c in order)
        print(f"n_sub={n_sub} done in {time.time() - t:.1f}s", flush=True)

    t = time.time()
    fits = asymptotic_fits(pool, X_frozen, y_frozen, feature_cols, dataset_id)
    print(f"asymptotic fits done in {time.time() - t:.1f}s", flush=True)
    stab = []
    for c in order:
        v = np.array(fits[c])
        rows.append([dataset_id, c, "asymptotic", float(v.mean())])
        stab.append([c, v.mean(), v.std(ddof=1) if len(v) > 1 else float("nan"), v.max() - v.min()])

    pd.DataFrame(rows, columns=TRUTH_COLUMNS).to_csv(truth_out, index=False)
    pd.DataFrame(stab, columns=["classifier_id", "mean", "sd", "range"]).to_csv(stability_out, index=False)
    write_run_info(os.path.splitext(truth_out)[0] + "_runinfo.txt", time.time() - start, [
        f"dataset_id: {dataset_id}", f"pool_rows: {len(pool)}", f"frozen_rows: {len(frozen_full)}",
        f"frozen rows used to score truth: {len(frozen)}",
        f"frozen subset seed: {FROZEN_CAP_SEED if len(frozen) < len(frozen_full) else 'not needed, frozen set is not above 10000 rows'}",
        f"asymptotic fit rows: {asymptotic_train_rows(pool)}",
        f"truth replicates: {N_TRUTH_REPLICATES}", f"asymptotic fits: {N_ASYMPTOTIC_FITS}"])
    print(f"wrote {len(rows)} rows to {truth_out}, {len(stab)} to {stability_out}; "
          f"total {time.time() - start:.0f}s", flush=True)


if __name__ == "__main__":
    main()
