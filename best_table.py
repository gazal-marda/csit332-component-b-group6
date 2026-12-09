import glob

import pandas as pd

ORDER = ["50", "100", "200", "500", "1000", "2000", "asymptotic"]


def main():
    rows = []
    for path in sorted(glob.glob("results/*/truth_*.csv")):
        if path.endswith("_runinfo.csv"):
            continue
        truth = pd.read_csv(path, dtype={"n_sub": str})
        for dataset_id, part in truth.groupby("dataset_id"):
            for n_sub in [s for s in ORDER if s in set(part["n_sub"])]:
                cell = part[part["n_sub"] == n_sub].sort_values("true_auc", ascending=False)
                best, runner = cell.iloc[0], cell.iloc[1]
                rows.append([dataset_id, n_sub, best["classifier_id"], best["true_auc"],
                             runner["classifier_id"], runner["true_auc"], best["true_auc"] - runner["true_auc"]])
    table = pd.DataFrame(rows, columns=["dataset_id", "n_sub", "best_classifier", "best_auc",
                                        "runner_up", "runner_up_auc", "gap"])
    table.to_csv("results/best_classifier_by_size.csv", index=False)
    wide = table.assign(cell=table["best_classifier"] + " (" + table["best_auc"].round(4).astype(str) + ")")
    wide = wide.pivot(index="dataset_id", columns="n_sub", values="cell")[[s for s in ORDER if s in set(table["n_sub"])]]
    wide.to_csv("results/best_classifier_by_size_wide.csv")
    print(wide.to_string())


if __name__ == "__main__":
    main()
