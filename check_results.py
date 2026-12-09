import os

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_var] = "1"

import sys

import numpy as np
import pandas as pd

from run_pilot import (COLUMNS, DATA_PATH, DATASET_ID, N_FOLDS, N_REPLICATES, OUT_PATH,
                       PROTOCOLS, SKIPPED_COLUMNS, cap_frozen, draw_sample, get_classifiers,
                       infer_feature_columns, load_data, make_splits, plan_cells,
                       resolve_inputs, run_replicate, split_pool_frozen)
from truth import (N_ASYMPTOTIC_FITS, N_TRUTH_REPLICATES, STABILITY_OUT_PATH, TRUTH_COLUMNS,
                   TRUTH_OUT_PATH, truth_for_size)

REF_TOLERANCE = 0.01


def check_format(results, dataset_id, feasible):
    p = []
    classifiers = list(get_classifiers())
    if list(results.columns) != COLUMNS:
        return [f"columns are {list(results.columns)}, expected {COLUMNS}"]
    if results.empty:
        return ["results file has 0 rows"]
    if results["auc"].isna().any():
        p.append("missing auc values")
    if not results["auc"].between(0, 1).all():
        p.append("auc outside 0 to 1")
    if set(results["dataset_id"]) != {dataset_id}:
        p.append(f"dataset_id is not {dataset_id} everywhere")
    if set(results["protocol_id"]) != set(PROTOCOLS):
        p.append(f"protocol_id values are {sorted(set(results['protocol_id']))}")
    if set(results["classifier_id"]) != set(classifiers):
        p.append("classifier ids do not match the spec")
    if sorted(results["n_sub"].unique()) != feasible:
        p.append(f"sample sizes present {sorted(results['n_sub'].unique())}, expected {feasible}")
    if set(results["repeat_id"]) != {1}:
        p.append("repeat_id should be 1 everywhere (no repeated CV in this run)")
    key = ["protocol_id", "n_sub", "replicate_id", "classifier_id", "repeat_id", "fold_id"]
    if results.duplicated(key).any():
        p.append("duplicate rows")
    expected = sum(N_REPLICATES * len(classifiers) * (N_FOLDS if pr == "cv5" else 1)
                   for pr in PROTOCOLS for _ in feasible)
    if len(results) != expected:
        p.append(f"expected {expected} rows, found {len(results)}")
    return p


def check_skipped(path, skipped_expected):
    if not os.path.exists(path):
        return [f"{path} not found (list of skipped cells is a required deliverable)"]
    s = pd.read_csv(path)
    if list(s.columns) != SKIPPED_COLUMNS:
        return ["skipped-cells file has wrong columns"]
    if sorted(s["n_sub"]) != sorted(skipped_expected["n_sub"]):
        return ["skipped cells do not match round(n_sub x prevalence) < 5"]
    return []


def check_pool_frozen(data, pool, frozen):
    p = []
    if len(pool) + len(frozen) != len(data):
        p.append("pool + frozen rows do not add up to the dataset")
    if abs(pool["y"].mean() - data["y"].mean()) > 0.02 or abs(frozen["y"].mean() - data["y"].mean()) > 0.02:
        p.append("class balance in pool or frozen drifted from the full data")
    return p


def check_samples(pool, dataset_id, feasible):
    p = []
    for n in feasible:
        a, b, c = (draw_sample(pool, n, r, dataset_id) for r in (1, 1, 2))
        if len(a) != n:
            p.append(f"sample at n={n} has {len(a)} rows")
        if not a.equals(b):
            p.append(f"same seed gave different rows at n={n}")
        if n < len(pool) and a.equals(c):
            p.append(f"different replicates gave identical rows at n={n}")
    return p


def check_folds(pool, dataset_id, feasible):
    p = []
    for n in feasible:
        for r in range(1, N_REPLICATES + 1):
            y = draw_sample(pool, n, r, dataset_id)["y"].to_numpy()
            for protocol in PROTOCOLS:
                for tr, te in make_splits(y, n, r, protocol, dataset_id):
                    if len(np.unique(y[te])) < 2 or len(np.unique(y[tr])) < 2:
                        p.append(f"single-class fold: {protocol} n={n} rep={r}")
    return p


def check_reproducible(pool, feature_cols, results, dataset_id, feasible):
    p = []
    for protocol in PROTOCOLS:
        for n in feasible:
            rep = int(results[(results.protocol_id == protocol) & (results.n_sub == n)]["replicate_id"].iloc[0])
            again = pd.DataFrame(run_replicate(pool, feature_cols, n, rep, protocol, dataset_id), columns=COLUMNS)
            stored = results[(results.protocol_id == protocol) & (results.n_sub == n)
                             & (results.replicate_id == rep)].reset_index(drop=True)
            if len(again) != len(stored) or not np.allclose(
                    again["auc"].to_numpy(), stored["auc"].to_numpy(), rtol=0, atol=1e-12):
                p.append(f"rerun of {protocol} n={n} rep={rep} does not match stored results")
    return p


def check_truth(truth, pool, frozen, feature_cols, dataset_id, feasible):
    p = []
    classifiers = set(get_classifiers())
    if list(truth.columns) != TRUTH_COLUMNS:
        return ["truth columns or order wrong"]
    if truth["true_auc"].isna().any():
        p.append("truth has NaN values")
    elif not truth["true_auc"].between(0, 1).all():
        p.append("true_auc outside 0 to 1")
    if set(truth["dataset_id"]) != {dataset_id}:
        p.append("dataset_id wrong in truth")
    if set(truth["classifier_id"]) != classifiers:
        p.append("classifier ids wrong in truth")
    if set(truth["n_sub"].astype(str)) != {str(n) for n in feasible} | {"asymptotic"}:
        p.append(f"truth n_sub values are {sorted(set(truth['n_sub'].astype(str)))}; "
                 f"expected {feasible} plus asymptotic")
    if len(truth) != len(classifiers) * (len(feasible) + 1):
        p.append(f"expected {len(classifiers) * (len(feasible) + 1)} truth rows, found {len(truth)}")
    if truth.duplicated(["classifier_id", "n_sub"]).any():
        p.append("duplicate classifier/n_sub rows in truth")
    n = feasible[0]
    rerun = truth_for_size(pool, frozen[feature_cols].to_numpy(), frozen["y"].to_numpy(), feature_cols, n, dataset_id)
    for c, v in rerun.items():
        row = truth[(truth.classifier_id == c) & (truth.n_sub.astype(str) == str(n))]
        if row.empty or not np.isclose(row["true_auc"].iloc[0], v, atol=1e-9):
            p.append(f"rerun of truth at n={n} for {c} does not match truth file")
    return p


def check_stability(stab):
    p = []
    if set(stab["classifier_id"]) != set(get_classifiers()):
        p.append("stability file is missing classifiers")
    if (stab["sd"] < 0).any() or (stab["range"] < 0).any():
        p.append("negative spread values")
    if (stab["range"] + 1e-12 < stab["sd"]).any():
        p.append("range smaller than sd")
    return p


def compare_reference(truth, ref_path):
    ref = pd.read_csv(ref_path)
    a = truth.assign(k=truth.n_sub.astype(str))[["classifier_id", "k", "true_auc"]]
    b = ref.assign(k=ref.n_sub.astype(str))[["classifier_id", "k", "true_auc"]].rename(columns={"true_auc": "ref_auc"})
    m = a.merge(b, on=["classifier_id", "k"], how="outer")
    m["abs_diff"] = (m["true_auc"] - m["ref_auc"]).abs()
    return m


def make_summary(results):
    rep = (results.groupby(["protocol_id", "n_sub", "replicate_id", "classifier_id"], as_index=False)["auc"]
           .mean().rename(columns={"auc": "rep_auc"}))
    summ = (rep.groupby(["protocol_id", "n_sub", "classifier_id"], as_index=False)["rep_auc"]
            .agg(mean_auc="mean", sd_across_reps="std", min_auc="min", max_auc="max"))
    rep["is_top"] = rep.groupby(["protocol_id", "n_sub", "replicate_id"])["rep_auc"].transform(
        lambda s: np.isclose(s, s.max(), rtol=0, atol=1e-12))
    wins = rep.groupby(["protocol_id", "n_sub", "classifier_id"], as_index=False)["is_top"].sum().rename(
        columns={"is_top": "times_top"})
    summ = summ.merge(wins, on=["protocol_id", "n_sub", "classifier_id"])
    order = {c: i for i, c in enumerate(get_classifiers())}
    summ = summ.sort_values(["protocol_id", "n_sub", "classifier_id"], key=lambda s: s.map(order) if s.name == "classifier_id" else s)
    summ["times_top"] = summ["times_top"].astype(int)
    return summ.reset_index(drop=True)


def report(name, problems):
    if problems:
        print(f"FAIL  {name}")
        for x in problems[:8]:
            print("      ", x)
    else:
        print(f"ok    {name}")
    return not problems


def main():
    a = sys.argv
    results_path = a[1] if len(a) > 1 else OUT_PATH
    data_path = a[2] if len(a) > 2 else DATA_PATH
    dataset_id = a[3] if len(a) > 3 else DATASET_ID
    truth_path = a[4] if len(a) > 4 else TRUTH_OUT_PATH
    stab_path = a[5] if len(a) > 5 else STABILITY_OUT_PATH
    ref_path = a[6] if len(a) > 6 else ""

    expected_md5, split_file = resolve_inputs(dataset_id)
    data = load_data(data_path, expected_md5)
    feature_cols = infer_feature_columns(data)
    pool, frozen_full = split_pool_frozen(data, split_file)
    frozen = cap_frozen(frozen_full, dataset_id)
    feasible, skipped = plan_cells(pool, dataset_id)
    print(f"      pool {len(pool)}, frozen {len(frozen_full)} (scored on {len(frozen)}), "
          f"prevalence {pool['y'].mean():.3f}, feasible sizes {feasible}")
    if len(skipped):
        print("      skipped cells:", dict(zip(skipped.n_sub, skipped.reason)))

    results = pd.read_csv(results_path)
    ok = report("format of results file", check_format(results, dataset_id, feasible))
    stem = os.path.splitext(results_path)[0]
    ok &= report("skipped-cells list", check_skipped(stem + "_skipped.csv", skipped))
    ok &= report("pool and frozen set look right", check_pool_frozen(data, pool, frozen_full))
    ok &= report("same seed gives same sample", check_samples(pool, dataset_id, feasible))
    ok &= report("every fold has both classes", check_folds(pool, dataset_id, feasible))
    ok &= report("rerun matches stored results", check_reproducible(pool, feature_cols, results, dataset_id, feasible))

    if os.path.exists(truth_path):
        truth = pd.read_csv(truth_path)
        print(f"      ({N_TRUTH_REPLICATES} replicates per size, {N_ASYMPTOTIC_FITS} asymptotic fits)")
        ok &= report("truth file, and a rerun at the first feasible size",
                     check_truth(truth, pool, frozen, feature_cols, dataset_id, feasible))
        if ref_path:
            m = compare_reference(truth, ref_path)
            bad = m[(m["abs_diff"] > REF_TOLERANCE) | m["abs_diff"].isna()]
            ok &= report(f"truth within {REF_TOLERANCE} of reference", [
                f"{r.classifier_id} n={r.k}: ours={r.true_auc} ref={r.ref_auc}" for r in bad.itertuples()])
            print(f"      largest difference vs reference: {m['abs_diff'].max():.4f}")
    else:
        print("FAIL  truth file not found")
        ok = False
    if os.path.exists(stab_path):
        ok &= report("stability file", check_stability(pd.read_csv(stab_path)))
    else:
        print("FAIL  stability file not found")
        ok = False

    summary = make_summary(results)
    summary.to_csv(stem + "_summary_by_classifier.csv", index=False, float_format="%.4f")
    print()
    print(summary.round(4).to_string(index=False))
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
