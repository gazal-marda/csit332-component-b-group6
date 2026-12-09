import os

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_var] = "1"

import hashlib
import json
import platform
import subprocess
import sys
import time

import numpy as np
import joblib
import pandas as pd
import scipy
import sklearn
from joblib import Parallel, delayed
from sklearn.base import clone
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

GROUP_ID = "group_6"
COMPONENT_ID = "component_b"
DATA_PATH = os.environ.get("CSIT332_DATA_PATH", "data/synthetic_pilot.csv")
DATASET_ID = os.environ.get("CSIT332_DATASET_ID", "synthetic_pilot")
OUT_PATH = os.environ.get("CSIT332_RESULTS_OUT", "results.csv")
SPLIT_FILE = os.environ.get("CSIT332_SPLIT_FILE", "")
EXPECTED_MD5 = os.environ.get("CSIT332_EXPECTED_MD5", "")
MANIFEST = os.environ.get("CSIT332_MANIFEST", "")
N_JOBS = int(os.environ.get("CSIT332_N_JOBS", "1"))

SAMPLE_SIZES = [50, 100, 200, 500, 1000, 2000]
PROTOCOLS = ["split80", "cv5"]
N_REPLICATES = int(os.environ.get("CSIT332_N_REPLICATES", "100"))
N_FOLDS = 5
FROZEN_FRACTION = 0.30
SPLIT_SEED = 332
FROZEN_CAP_SEED = 332
MIN_POSITIVES = 5
BASE_RANDOM_STATE = 0
FROZEN_CAP = 10000

COLUMNS = ["dataset_id", "protocol_id", "n_sub", "replicate_id",
           "classifier_id", "repeat_id", "fold_id", "auc"]
SKIPPED_COLUMNS = ["dataset_id", "n_sub", "prevalence", "expected_positives", "reason"]


def derive_seed(dataset_id, n_sub, replicate_id, salt=""):
    payload = f"{dataset_id}|{n_sub}|{replicate_id}|{salt}".encode("utf-8")
    return int(hashlib.sha256(payload).hexdigest()[:8], 16)


def file_md5s(path):
    with open(path, "rb") as f:
        raw = f.read()
    unix = raw.replace(b"\r\n", b"\n")
    windows = unix.replace(b"\n", b"\r\n")
    return {"as written": hashlib.md5(raw).hexdigest(),
            "unix line endings": hashlib.md5(unix).hexdigest(),
            "windows line endings": hashlib.md5(windows).hexdigest()}


def infer_feature_columns(df):
    if "y" not in df.columns:
        raise ValueError("Input dataset must contain a 'y' target column.")
    return [c for c in df.columns if c != "y"]


def get_classifiers(random_state=BASE_RANDOM_STATE):
    return {
        "logreg": make_pipeline(StandardScaler(),
                                LogisticRegression(C=1.0, max_iter=1000, random_state=random_state)),
        "knn": make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=5)),
        "dtree": make_pipeline(StandardScaler(),
                               DecisionTreeClassifier(max_depth=5, random_state=random_state)),
        "svm": make_pipeline(StandardScaler(),
                             SVC(kernel="rbf", C=1.0, gamma="scale", random_state=random_state)),
        "rf": make_pipeline(StandardScaler(),
                            RandomForestClassifier(n_estimators=100, n_jobs=1, random_state=random_state)),
        "gb": make_pipeline(StandardScaler(),
                            HistGradientBoostingClassifier(max_iter=100, random_state=random_state)),
    }


def score_estimator(estimator, X_eval):
    if isinstance(estimator[-1], SVC):
        return np.asarray(estimator.decision_function(X_eval)).ravel()
    return np.asarray(estimator.predict_proba(X_eval))[:, 1]


def resolve_inputs(dataset_id):
    expected_md5, split_file = EXPECTED_MD5, SPLIT_FILE
    if MANIFEST:
        table = pd.read_csv(MANIFEST, dtype=str)
        row = table[table["dataset_id"] == dataset_id]
        if row.empty:
            raise SystemExit(f"{dataset_id} is not listed in {MANIFEST}")
        row = row.iloc[0]
        expected_md5 = expected_md5 or str(row["md5"])
        if not split_file:
            named = str(row["split_file"])
            found = [p for p in (named, os.path.join("splits", os.path.basename(named))) if os.path.exists(p)]
            if not found:
                raise SystemExit(f"split file {named} from the manifest was not found, put it in splits/")
            split_file = found[0]
    if not split_file and dataset_id != "synthetic_pilot":
        raise SystemExit(f"no split file for {dataset_id}, use the committed split from Component A")
    return expected_md5, split_file


def load_data(path, expected_md5=EXPECTED_MD5):
    if expected_md5:
        sums = file_md5s(path)
        matched = [name for name, value in sums.items() if value == expected_md5.lower()]
        if not matched:
            raise SystemExit(f"MD5 mismatch for {path}: got {sums['as written']}, expected {expected_md5}. "
                             "Do not continue; contact the preparing group.")
        print(f"md5 ok for {path} ({matched[0]})", flush=True)
    return pd.read_csv(path)


def read_frozen_positions(path):
    if path.lower().endswith(".json"):
        with open(path) as f:
            content = json.load(f)
        keys = [k for k, v in content.items() if isinstance(v, list) and ("test" in k.lower() or "frozen" in k.lower())]
        if not keys:
            raise ValueError(f"no test or frozen list in {path}, the keys are {list(content)}")
        return np.asarray(content[keys[0]], dtype=int)
    s = pd.read_csv(path)
    s.columns = [c.lower() for c in s.columns]
    if "split" in s.columns:
        idx_col = next((c for c in s.columns if "index" in c), s.columns[0])
        is_frozen = s["split"].astype(str).str.lower().isin(["frozen", "test"])
        return s.loc[is_frozen, idx_col].to_numpy(dtype=int)
    return s.iloc[:, 0].to_numpy(dtype=int)


def load_split_file(df, path):
    frozen_idx = read_frozen_positions(path)
    if len(np.unique(frozen_idx)) != len(frozen_idx):
        raise ValueError("split file lists some rows more than once")
    if frozen_idx.min() < 0 or frozen_idx.max() >= len(df):
        raise ValueError("split file has row numbers outside the dataset")
    mask = np.zeros(len(df), dtype=bool)
    mask[frozen_idx] = True
    return df.loc[~mask].reset_index(drop=True), df.loc[mask].reset_index(drop=True)


def split_pool_frozen(df, split_file=None, frozen_fraction=FROZEN_FRACTION, seed=SPLIT_SEED):
    split_file = SPLIT_FILE if split_file is None else split_file
    if split_file:
        return load_split_file(df, split_file)
    pool_idx, frozen_idx = train_test_split(df.index, test_size=frozen_fraction,
                                            stratify=df["y"].to_numpy(), random_state=seed)
    return df.loc[pool_idx].reset_index(drop=True), df.loc[frozen_idx].reset_index(drop=True)


def cap_frozen(frozen, dataset_id=DATASET_ID, cap=FROZEN_CAP):
    if len(frozen) <= cap:
        return frozen
    sub, _ = train_test_split(frozen, train_size=cap, stratify=frozen["y"].to_numpy(),
                              random_state=FROZEN_CAP_SEED)
    return sub.reset_index(drop=True)


def expected_positives(n_sub, prevalence):
    return int(np.floor(n_sub * prevalence + 0.5))


def plan_cells(pool, dataset_id=DATASET_ID):
    prevalence = float(pool["y"].mean())
    feasible, skipped = [], []
    for n_sub in SAMPLE_SIZES:
        pos = expected_positives(n_sub, prevalence)
        if n_sub > len(pool):
            skipped.append([dataset_id, n_sub, round(prevalence, 4), pos, "n_sub exceeds pool size"])
        elif pos < MIN_POSITIVES:
            skipped.append([dataset_id, n_sub, round(prevalence, 4), pos, "fewer than 5 positives"])
        else:
            feasible.append(n_sub)
    return feasible, pd.DataFrame(skipped, columns=SKIPPED_COLUMNS)


def draw_sample(pool, n_sub, replicate_id, dataset_id=DATASET_ID):
    seed = derive_seed(dataset_id, n_sub, replicate_id, "sample")
    if n_sub == len(pool):
        return pool.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    splitter = StratifiedShuffleSplit(n_splits=1, train_size=n_sub, random_state=seed)
    idx, _ = next(splitter.split(pool, pool["y"].to_numpy()))
    return pool.iloc[idx].reset_index(drop=True)


def make_splits(y, n_sub, replicate_id, protocol_id, dataset_id=DATASET_ID):
    if protocol_id == "split80":
        seed = derive_seed(dataset_id, n_sub, replicate_id, "split80")
        return list(StratifiedShuffleSplit(n_splits=1, test_size=0.20, random_state=seed)
                    .split(np.zeros(len(y)), y))
    if protocol_id == "cv5":
        seed = derive_seed(dataset_id, n_sub, replicate_id, "cv5")
        return list(StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=seed)
                    .split(np.zeros(len(y)), y))
    raise ValueError(f"Unsupported protocol_id: {protocol_id}")


def run_replicate(pool, feature_cols, n_sub, replicate_id, protocol_id, dataset_id=DATASET_ID):
    sample = draw_sample(pool, n_sub, replicate_id, dataset_id)
    X = sample[feature_cols].to_numpy()
    y = sample["y"].to_numpy()
    rows = []
    for fold_id, (tr, te) in enumerate(make_splits(y, n_sub, replicate_id, protocol_id, dataset_id), 1):
        if len(np.unique(y[te])) < 2 or len(np.unique(y[tr])) < 2:
            raise RuntimeError(f"single-class fold: {dataset_id} {protocol_id} n={n_sub} rep={replicate_id}")
        for classifier_id, base in get_classifiers().items():
            model = clone(base).fit(X[tr], y[tr])
            auc = float(roc_auc_score(y[te], score_estimator(model, X[te])))
            rows.append([dataset_id, protocol_id, n_sub, replicate_id, classifier_id, 1, fold_id, auc])
    return rows


def cpu_name():
    name = platform.processor() or platform.machine()
    try:
        if sys.platform == "darwin":
            name = subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
        elif os.path.exists("/proc/cpuinfo"):
            with open("/proc/cpuinfo") as f:
                name = next(l.split(":", 1)[1].strip() for l in f if l.startswith("model name"))
    except Exception:
        pass
    return name


def write_run_info(path, seconds, extra=None):
    lines = list(extra or [])
    lines += [f"os: {platform.platform()}", f"cpu: {cpu_name()}", f"cores_available: {os.cpu_count()}",
              f"cores_used: {N_JOBS}", f"python: {sys.version.split()[0]}", f"numpy: {np.__version__}",
              f"pandas: {pd.__version__}", f"scipy: {scipy.__version__}", f"scikit-learn: {sklearn.__version__}",
              f"joblib: {joblib.__version__}", f"run_seconds: {seconds:.0f}"]
    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")


def main():
    data_path = sys.argv[1] if len(sys.argv) > 1 else DATA_PATH
    dataset_id = sys.argv[2] if len(sys.argv) > 2 else DATASET_ID
    out_path = sys.argv[3] if len(sys.argv) > 3 else OUT_PATH

    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    expected_md5, split_file = resolve_inputs(dataset_id)
    df = load_data(data_path, expected_md5)
    feature_cols = infer_feature_columns(df)
    if not split_file:
        print(f"no split file given, using our own stratified 70/30 split with random_state={SPLIT_SEED}", flush=True)
    pool, frozen = split_pool_frozen(df, split_file)
    feasible, skipped = plan_cells(pool, dataset_id)
    print(f"[{GROUP_ID} | {COMPONENT_ID}] dataset={dataset_id} pool={len(pool)} frozen={len(frozen)} "
          f"feasible sizes={feasible}", flush=True)
    stem = os.path.splitext(out_path)[0]
    skipped.to_csv(stem + "_skipped.csv", index=False)

    all_rows, start = [], time.time()
    for protocol_id in PROTOCOLS:
        for n_sub in feasible:
            t0 = time.time()
            reps = Parallel(n_jobs=N_JOBS)(
                delayed(run_replicate)(pool, feature_cols, n_sub, r, protocol_id, dataset_id)
                for r in range(1, N_REPLICATES + 1))
            for rep_rows in reps:
                all_rows.extend(rep_rows)
            print(f"protocol={protocol_id} n_sub={n_sub} done in {time.time() - t0:.1f}s", flush=True)

    results = pd.DataFrame(all_rows, columns=COLUMNS)
    results.to_csv(out_path, index=False)
    total = time.time() - start
    write_run_info(stem + "_runinfo.txt", total, [
        f"dataset_id: {dataset_id}", f"rows: {len(df)}", f"features: {len(feature_cols)}",
        f"split: {split_file if split_file else 'own split, random_state ' + str(SPLIT_SEED)}",
        f"pool_rows: {len(pool)}", f"frozen_rows: {len(frozen)}",
        f"md5 checked against manifest: {'yes' if expected_md5 else 'no'}",
        f"skipped sample sizes: {sorted(skipped['n_sub']) if len(skipped) else 'none'}"])
    print(f"wrote {len(results)} rows to {out_path} in {total:.0f}s; "
          f"{len(skipped)} skipped cell(s) listed in {stem}_skipped.csv", flush=True)


if __name__ == "__main__":
    main()
