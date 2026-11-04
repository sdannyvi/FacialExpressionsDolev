"""
Analysis of the oracle zs_rag12 run over the full validation set. Its "prediction" column already holds the
answer of every sample: the original RAG's on the rows the oracle gate kept, and the sum of class
distribution probabilities rule (rule__sum_class_prob) on the rows it routed to the framework.

Saves to figures/:
    1+2. accuracy and macro F1 of the oracle framework on all samples and on the framework samples only
    3.   error analysis by retrieval level (error_analysis_retrieval_cases)
    4.   ZS vs oracle framework correct / wrong by retrieval level, out of the full validation set
    5.   the oracle framework against the original RAG, the 1-NN retriever and the real gated framework,
         on all samples, on the oracle framework samples, and on the samples only the oracle routes

Run from the project root:
    PYTHONPATH=src python experiments/oracle/oracle_results.py
"""

import os
from pathlib import Path

import matplotlib
# the tables are only saved to files; the default Qt backend crashes the local env when a figure is created
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

from fer_rag.evaluation.analysis import (TEXT_SIZE, error_analysis_retrieval_cases, split_by_retrieval_case,
                                         table_override_rescue)
from fer_rag.evaluation.vis_results import validate_results

ORACLE_DIR = Path(__file__).resolve().parent
EXPERIMENTS_DIR = ORACLE_DIR.parent
FIGURES_DIR = ORACLE_DIR / "figures"
ORACLE_RESULTS = ORACLE_DIR / "full_oracle_run" / "oracle_zs_rag12_full_results.csv"
ORIGINAL_RAG = EXPERIMENTS_DIR / "generator_comparison" / "runs" / "llava_next_34b" / "rag_llava_next_34b_8704.csv"
ZERO_SHOT = EXPERIMENTS_DIR / "generator_comparison" / "runs" / "llava_next_34b" / "zero_shot_llava_next_34b_8730.csv"
# the real gated framework of the same branches, written by gated_framework_comparison/process_results.py
GATED_FRAMEWORK = EXPERIMENTS_DIR / "gated_framework_comparison" / "processed_res_csv" / "ferplus_zs_rag12.csv"
NAME = "ferplus_oracle_zs_rag12"

# validate_results rewrites "anger" -> "angry" in the predictions and warns on anything that breaks the metrics
oracle = validate_results(pd.read_csv(ORACLE_RESULTS, float_precision="round_trip"))
original = validate_results(pd.read_csv(ORIGINAL_RAG))
zs = validate_results(pd.read_csv(ZERO_SHOT))
gated_framework = pd.read_csv(GATED_FRAMEWORK)

# every file holds the same samples in the same order, so one row mask fits them all
for name, df in [("original RAG", original), ("zero-shot", zs), ("gated framework", gated_framework)]:
    if not (df["file_path"].values == oracle["file_path"].values).all():
        raise ValueError(f"the {name} results do not hold the oracle run's rows in the same order")

classes = sorted(oracle["true_label"].unique())
framework_rows = oracle["route"] == "framework"
# the rows the oracle routes to the framework and the real gate does not
oracle_only_rows = framework_rows & (gated_framework["route"] != "framework")


def scores(pred, mask):
    """accuracy and macro F1 (%) of pred against the true labels, over the rows of mask"""
    true = oracle["true_label"][mask]
    accuracy = accuracy_score(true, pred[mask]) * 100
    macro_f1 = f1_score(true, pred[mask], labels=classes, average="macro", zero_division=0) * 100
    return f"{accuracy:.2f}", f"{macro_f1:.2f}"


def save_table(rows, columns, title):
    """print the table and save it as figures/<title>.pdf"""
    print(f"\n{title}\n{pd.DataFrame(rows, columns=columns).to_string(index=False)}")

    fig, ax = plt.subplots(figsize=(12, 0.6 * len(rows) + 2))
    ax.axis("off")
    ax.set_title(title)
    table = ax.table(cellText=rows, colLabels=columns, loc="center", cellLoc="left", colLoc="left")
    table.auto_set_font_size(False)
    table.set_fontsize(TEXT_SIZE)
    table.auto_set_column_width(col=list(range(len(columns))))
    table.scale(1, 2.4)
    for (row, column), cell in table.get_celld().items():
        # only horizontal lines between rows, like the other tables of this experiment
        cell.visible_edges = "BT" if row == 0 else "B"
        cell.set_edgecolor("#d9d9d9")
        cell.PAD = 0.08

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    out_path = FIGURES_DIR / f"{title}.pdf"
    fig.savefig(out_path, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)
    print(f"Saved: {out_path}")


all_rows = pd.Series(True, index=oracle.index)
subsets = [(f"All samples (N={len(oracle)})", all_rows),
           (f"Oracle framework samples (N={framework_rows.sum()})", framework_rows),
           (f"Oracle-only samples (N={oracle_only_rows.sum()})", oracle_only_rows)]

# 1+2. the oracle framework on all samples, and its effectiveness on the samples it routed to the framework
save_table([[subset, *scores(oracle["prediction"], mask)] for subset, mask in subsets[:2]],
           ["Samples", "Accuracy (%)", "Macro F1 (%)"],
           f"{NAME} - accuracy and macro F1 (sum class distribution)")

# 3. error analysis by retrieval level over all samples. The function saves to a relative "figures" folder,
# so it is run from this folder
os.chdir(ORACLE_DIR)
error_analysis_retrieval_cases(oracle, dataset_name=f"{NAME} ")

# 4. ZS vs the oracle framework by retrieval level; every percentage is out of the full validation set
table_override_rescue(split_by_retrieval_case(oracle), zs, FIGURES_DIR,
                      title=f"{NAME} - ZS vs oracle framework by retrieval level, out of total samples",
                      total=len(oracle))

# 5. the oracle framework against the baselines and the real gated framework, on the same samples
methods = [("Original RAG", original["prediction"]),
           ("Retriever-as-classifier (1-NN)", original["top_label_1"]),
           ("Gated framework (zs_rag12)", gated_framework["pred_sum_class_dist"]),
           ("Oracle framework (zs_rag12)", oracle["prediction"])]
save_table([[subset, method, *scores(pred, mask)] for subset, mask in subsets for method, pred in methods],
           ["Samples", "Method", "Accuracy (%)", "Macro F1 (%)"],
           f"{NAME} - oracle vs gated framework and baselines")
