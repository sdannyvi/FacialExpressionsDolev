"""
Accuracy and macro F1 of the original RAG, the retriever-as-classifier (1-NN: the label of the top-1
retrieved example) and every decision rule of the three gated frameworks, in two tables: over the full
validation set, and over the gated samples only (the rows the gate routed to the framework).
Reads the processed csvs written by process_results.py and saves the tables to figures/framework_comparison/.

Run from the project root:
    PYTHONPATH=src python experiments/gated_framework_comparison/results_analysis_new.py
"""

from pathlib import Path

import matplotlib
# the tables are only saved to files; the default Qt backend crashes the local env when a figure is created
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

from fer_rag.evaluation.analysis import TEXT_SIZE
from fer_rag.evaluation.vis_results import validate_results

EXP_DIR = Path(__file__).resolve().parent
PROCESSED_DIR = EXP_DIR / "processed_res_csv"
FIGURES_DIR = EXP_DIR / "figures" / "framework_comparison"
ORIGINAL_RAG = EXP_DIR.parent / "generator_comparison" / "runs" / "llava_next_34b" / "rag_llava_next_34b_8704.csv"
FRAMEWORKS = ["zs_rag12", "rag1_rag2", "zs_rag1_rag2"]
RULE_NAMES = {"pred_sum_class_dist": "Sum class distribution", "pred_max_conf": "Max confidence",
              "pred_majority_vote": "Majority vote"}
COLUMNS = ["Method", "Decision rule", "Accuracy (%)", "Macro F1 (%)"]

# validate_results rewrites "anger" -> "angry" in the predictions and warns on anything that breaks the metrics
original = validate_results(pd.read_csv(ORIGINAL_RAG))
frameworks = {name: pd.read_csv(PROCESSED_DIR / f"ferplus_{name}.csv") for name in FRAMEWORKS}

# every processed csv holds the original RAG's rows in the same order, so one row mask fits them all
for name, df in frameworks.items():
    if not (df["file_path"].values == original["file_path"].values).all():
        raise ValueError(f"ferplus_{name}.csv does not hold the original RAG's rows in the same order")

classes = sorted(original["true_label"].unique())
# both runs gated the same samples
gated = frameworks["zs_rag12"]["route"] == "framework"


def comparison_table(mask, title):
    """Accuracy and macro F1 of every method over the rows of mask, printed and saved as <title>.pdf"""
    true = original["true_label"][mask]
    methods = [("Original RAG", "-", original["prediction"]),
               ("Retriever-as-classifier (1-NN)", "-", original["top_label_1"])]
    for name, df in frameworks.items():
        methods += [(name, rule, df[col]) for col, rule in RULE_NAMES.items() if col in df.columns]

    rows = []
    for method, rule, pred in methods:
        accuracy = accuracy_score(true, pred[mask]) * 100
        macro_f1 = f1_score(true, pred[mask], labels=classes, average="macro", zero_division=0) * 100
        rows.append([method, rule, f"{accuracy:.2f}", f"{macro_f1:.2f}"])
    print(f"\n{title}\n{pd.DataFrame(rows, columns=COLUMNS).to_string(index=False)}")

    fig, ax = plt.subplots(figsize=(12, 0.6 * len(rows) + 2))
    ax.axis("off")
    ax.set_title(title)
    table = ax.table(cellText=rows, colLabels=COLUMNS, loc="center", cellLoc="left", colLoc="left")
    table.auto_set_font_size(False)
    table.set_fontsize(TEXT_SIZE)
    table.auto_set_column_width(col=list(range(len(COLUMNS))))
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


comparison_table(pd.Series(True, index=original.index),
                 f"Full validation set (N={len(original)}) - accuracy and macro F1")
comparison_table(gated, f"Gated samples only (N={gated.sum()}) - accuracy and macro F1")
