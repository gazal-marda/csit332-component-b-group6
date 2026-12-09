import sys

import pandas as pd
from joblib import Parallel, delayed

from run_pilot import (COLUMNS, DATA_PATH, DATASET_ID, PROTOCOLS, cap_frozen, infer_feature_columns,
                       load_data, resolve_inputs, run_replicate, split_pool_frozen)
from truth import _truth_replicate

SIZES = [50, 200]
REPLICATES = range(1, 7)


def study_rows(pool, feature_cols, dataset_id, n_jobs):
    jobs = [(p, n, r) for p in PROTOCOLS for n in SIZES for r in REPLICATES]
    out = Parallel(n_jobs=n_jobs)(
        delayed(run_replicate)(pool, feature_cols, n, r, p, dataset_id) for p, n, r in jobs)
    return pd.DataFrame([row for rows in out for row in rows], columns=COLUMNS)


def truth_values(pool, X_frozen, y_frozen, feature_cols, dataset_id, n_jobs):
    out = Parallel(n_jobs=n_jobs)(
        delayed(_truth_replicate)(pool, X_frozen, y_frozen, feature_cols, 50, r, dataset_id)
        for r in range(1, 5))
    return pd.DataFrame(out)


def main():
    data_path = sys.argv[1] if len(sys.argv) > 1 else DATA_PATH
    dataset_id = sys.argv[2] if len(sys.argv) > 2 else DATASET_ID
    expected_md5, split_file = resolve_inputs(dataset_id)
    df = load_data(data_path, expected_md5)
    feature_cols = infer_feature_columns(df)
    pool, frozen_full = split_pool_frozen(df, split_file)
    frozen = cap_frozen(frozen_full, dataset_id)
    X_frozen, y_frozen = frozen[feature_cols].to_numpy(), frozen["y"].to_numpy()

    first = study_rows(pool, feature_cols, dataset_id, 1)
    second = study_rows(pool, feature_cols, dataset_id, 1)
    parallel = study_rows(pool, feature_cols, dataset_id, 4)
    rf_rows = int((first["classifier_id"] == "rf").sum())
    same_repeat = first.equals(second)
    same_parallel = first.equals(parallel)
    rf_same = first[first["classifier_id"] == "rf"].equals(parallel[parallel["classifier_id"] == "rf"])
    print(f"study arm: {len(first)} rows, {rf_rows} of them random forest")
    print(f"same run twice with 1 job: identical = {same_repeat}")
    print(f"1 job against 4 jobs: identical = {same_parallel}")
    print(f"random forest rows only, 1 job against 4 jobs: identical = {rf_same}")

    t_one = truth_values(pool, X_frozen, y_frozen, feature_cols, dataset_id, 1)
    t_four = truth_values(pool, X_frozen, y_frozen, feature_cols, dataset_id, 4)
    truth_same = t_one.equals(t_four)
    print(f"truth arm (n=50, 4 replicates), 1 job against 4 jobs: identical = {truth_same}")
    ok = same_repeat and same_parallel and rf_same and truth_same
    print("random forest reproduces" if ok else "random forest does NOT reproduce")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
