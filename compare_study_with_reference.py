import sys

import numpy as np
import pandas as pd


def per_cell(df):
    by_rep = df.groupby(["protocol_id", "n_sub", "classifier_id", "replicate_id"])["auc"].mean()
    return by_rep.groupby(level=[0, 1, 2]).agg(["mean", "std", "count"])


def main():
    ours_path = sys.argv[1] if len(sys.argv) > 1 else "results/synthetic_pilot/results_synthetic_pilot.csv"
    reference_path = sys.argv[2] if len(sys.argv) > 2 else "reference_results_v2.csv"
    out_path = sys.argv[3] if len(sys.argv) > 3 else "validation/study_arm_vs_reference_results_synthetic_pilot.csv"

    ours = pd.read_csv(ours_path)
    reference = pd.read_csv(reference_path)
    both = per_cell(reference).join(per_cell(ours), lsuffix="_ref", rsuffix="_ours", how="inner")
    both["diff"] = both["mean_ours"] - both["mean_ref"]
    se = np.sqrt(both["std_ref"] ** 2 / both["count_ref"] + both["std_ours"] ** 2 / both["count_ours"])
    both["z"] = both["diff"] / se
    out = both.reset_index()[["protocol_id", "n_sub", "classifier_id", "mean_ref", "mean_ours", "diff", "z"]]
    out.to_csv(out_path, index=False, float_format="%.4f")

    print(f"compared {len(out)} cells (protocol, n_sub, classifier) present in both files")
    print(f"mean difference (ours minus reference): {out['diff'].mean():.4f}")
    print(f"cells within 0.01: {(out['diff'].abs() <= 0.01).sum()} of {len(out)}")
    print(f"cells with |z| above 2: {(out['z'].abs() > 2).sum()}, above 3: {(out['z'].abs() > 3).sum()}")
    print(f"largest |z|: {out['z'].abs().max():.2f}")


if __name__ == "__main__":
    main()
