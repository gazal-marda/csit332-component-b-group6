import sys

import pandas as pd


def main():
    ours_path = sys.argv[1] if len(sys.argv) > 1 else "results/synthetic_pilot/truth_synthetic_pilot.csv"
    reference_path = sys.argv[2] if len(sys.argv) > 2 else "validation/reference_truth_v2.csv"
    out_path = sys.argv[3] if len(sys.argv) > 3 else "validation/truth_comparison_synthetic_pilot.csv"

    ours = pd.read_csv(ours_path, dtype={"n_sub": str})
    reference = pd.read_csv(reference_path, dtype={"n_sub": str})
    reference = reference[reference["dataset_id"] == "synthetic_pilot"]
    merged = reference.merge(ours, on=["dataset_id", "classifier_id", "n_sub"], suffixes=("_reference", "_ours"))
    merged["difference"] = merged["true_auc_ours"] - merged["true_auc_reference"]
    merged["abs_difference"] = merged["difference"].abs()
    merged.to_csv(out_path, index=False)

    print(f"compared {len(merged)} values from {reference_path}")
    print(merged.round(4).to_string(index=False))
    worst = merged.loc[merged["abs_difference"].idxmax()]
    print()
    print(f"largest difference: {worst['abs_difference']:.4f} ({worst['classifier_id']} at n_sub={worst['n_sub']})")
    print(f"mean difference (ours minus reference): {merged['difference'].mean():.4f}")
    print(f"values within 0.01: {(merged['abs_difference'] <= 0.01).sum()} of {len(merged)}")


if __name__ == "__main__":
    main()
