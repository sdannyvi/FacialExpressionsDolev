"""
Checks every zs_rag12 benchmark run against the unpredicted test set it ran on, validates it, and saves it to
processed_results_csv/<dataset>_zs_rag12.csv.

AffectNet ran in two jobs: the first results csv holds all the test samples, but its rows 1700-3999 have no
predictions. The second (cropped) run holds exactly those samples, so they replace the empty rows.

Run as a module from the project root, so that config (imported by validate_framework_results) and fer_rag
both import:
    PYTHONPATH=src python -m experiments.benchmarks.process_results
"""

from pathlib import Path

import pandas as pd

from fer_rag.evaluation.vis_results import validate_framework_results, validate_results

EXP_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = EXP_DIR.parents[1]
RUNS_DIR = EXP_DIR / "runs"
OUT_DIR = EXP_DIR / "processed_results_csv"

# dataset -> (its results csv(s), the unpredicted test set the run was given as --test_path)
RUNS = {
    "rafdb": ([RUNS_DIR / "rafdb_zs_rag12" / "rafdb_zs_rag12_10084.csv"],
              PROJECT_ROOT / "data" / "raf-db" / "train_test_sets" / "test_set.csv"),
    "radboud": ([RUNS_DIR / "radboud_zs_rag12" / "radboud_zs_rag12_10085.csv"],
                PROJECT_ROOT / "data" / "RAFD" / "test_set_radboud.csv"),
    "ferplus": ([RUNS_DIR / "ferplus_zs_rag12" / "ferplus_zs_rag12_10024.csv"],
                PROJECT_ROOT / "rag_thresholds" / "train_test_sets" / "private_test_50%.csv"),
    "affectnet": ([RUNS_DIR / "affectnet_zs_rag12" / "affectnet_zs_rag12_10086.csv",
                   RUNS_DIR / "affectnet_zs_rag12" / "affectnet_zs_rag12_cropped_20260926_0243.csv"],
                  PROJECT_ROOT / "data" / "affectnet" / "train_test_set" / "validation_set.csv"),
}


def check_against_reference(df, ref, name):
    """raise if the results are not exactly the reference test set's samples, once each, in its order"""
    if len(df) != len(ref):
        raise ValueError(f"{name}: {len(df)} result rows but {len(ref)} test samples")
    if df["file_path"].duplicated().any():
        raise ValueError(f"{name}: {df['file_path'].duplicated().sum()} duplicated file_path rows")
    missing = set(ref["file_path"]) - set(df["file_path"])
    if missing:
        raise ValueError(f"{name}: {len(missing)} test samples have no result row")
    if not (df["file_path"].values == ref["file_path"].values).all():
        raise ValueError(f"{name}: the result rows are not in the test set's order")
    if not (df["true_label"].values == ref["true_label"].values).all():
        raise ValueError(f"{name}: true_label differs from the test set")
    print(f"{name}: {len(df)} rows, unique, same samples and order as the test set")


OUT_DIR.mkdir(exist_ok=True)

for name, (result_paths, ref_path) in RUNS.items():
    print(f"\n=================== {name} ===================")
    # round_trip reads the stored float values back exactly
    parts = [pd.read_csv(path, float_precision="round_trip") for path in result_paths]
    if len(parts) > 1:
        # the first run's rows it never predicted have no route; the second run holds exactly those samples
        df = pd.concat([parts[0][parts[0]["route"].notna()], parts[1]], ignore_index=True)
    else:
        df = parts[0]

    check_against_reference(df, pd.read_csv(ref_path), name)
    df = validate_results(df)
    df = validate_framework_results(df)

    out_path = OUT_DIR / f"{name}_zs_rag12.csv"
    df.to_csv(out_path, index=False)
    print(f"saved {name}: {df['route'].value_counts().to_dict()} -> {out_path}")
