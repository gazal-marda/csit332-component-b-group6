import sys

import pandas as pd


def compare_truth_tables(g6, g5):
    a = g6.assign(n_key=g6["n_sub"].astype(str))[["classifier_id", "n_key", "true_auc"]].rename(columns={"true_auc": "g6_true_auc"})
    b = g5.assign(n_key=g5["n_sub"].astype(str))[["classifier_id", "n_key", "true_auc"]].rename(columns={"true_auc": "g5_true_auc"})
    m = a.merge(b, on=["classifier_id", "n_key"], how="outer")
    m["signed_diff_g6_minus_g5"] = m["g6_true_auc"] - m["g5_true_auc"]
    m["abs_diff"] = m["signed_diff_g6_minus_g5"].abs()
    m["missing_in"] = ""
    m.loc[m["g6_true_auc"].isna(), "missing_in"] = "group6"
    m.loc[m["g5_true_auc"].isna(), "missing_in"] = "group5"
    m["_sort"] = pd.to_numeric(m["n_key"], errors="coerce").fillna(10**9)
    m = m.sort_values(["_sort", "classifier_id"]).drop(columns="_sort")
    return m.rename(columns={"n_key": "n_sub"}).reset_index(drop=True)


def main():
    if len(sys.argv) < 3:
        sys.exit("Usage: python compare_with_group5.py <group6_truth.csv> <group5_truth.csv> [out_csv]")
    out = sys.argv[3] if len(sys.argv) > 3 else "comparison_group6_vs_group5.csv"
    comp = compare_truth_tables(pd.read_csv(sys.argv[1]), pd.read_csv(sys.argv[2]))
    comp.to_csv(out, index=False, float_format="%.6f")
    print(comp.round(4).to_string(index=False))
    valid = comp.dropna(subset=["abs_diff"])
    if not valid.empty:
        r = valid.loc[valid["abs_diff"].idxmax()]
        print(f"\nLargest absolute difference: {r['abs_diff']:.6f} (classifier={r['classifier_id']}, "
              f"n_sub={r['n_sub']}, g6={r['g6_true_auc']:.6f}, g5={r['g5_true_auc']:.6f})")
        print(f"Mean absolute difference: {valid['abs_diff'].mean():.6f} over {len(valid)} cells")
    gaps = comp[comp["missing_in"] != ""]
    if len(gaps):
        print(f"\nWARNING: {len(gaps)} cell(s) present in only one file:")
        print(gaps[["classifier_id", "n_sub", "missing_in"]].to_string(index=False))
    print(f"Saved comparison table to {out}")


if __name__ == "__main__":
    main()
