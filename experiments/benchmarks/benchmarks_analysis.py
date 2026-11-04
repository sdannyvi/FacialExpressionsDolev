"""
Accuracy and macro F1 of the zs_rag12 gated framework on every benchmark, from the processed csvs written by
process_results.py. Saves the table to figures/.

"prediction" is already the framework's answer: rules_direct_zs_rag12 uses the sum of class probabilities
rule (decision_rule "sum_class_prob" in src/fer_rag/frameworks/registry.py) on the gated samples, and the
original RAG on the rest. process_results.py checked this on every framework row.

Run from the project root:
    PYTHONPATH=src python experiments/benchmarks/benchmarks_analysis.py
"""

from pathlib import Path

import matplotlib
# the table is only saved to a file; the default Qt backend crashes the local env when a figure is created
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

from fer_rag.evaluation.analysis import TEXT_SIZE

EXP_DIR = Path(__file__).resolve().parent
PROCESSED_DIR = EXP_DIR / "processed_results_csv"
FIGURES_DIR = EXP_DIR / "figures"
DATASETS = {"rafdb": "RAF-DB", "radboud": "Radboud (RaFD)", "ferplus": "FER+", "affectnet": "AffectNet"}
COLUMNS = ["Dataset", "Samples", "Gated samples", "Framework\naccuracy (%)", "Framework\nmacro F1 (%)",
           "1-NN\naccuracy (%)", "1-NN\nmacro F1 (%)"]
TITLE = ("Gated framework zs_rag12 (sum class probabilities) vs retriever-as-classifier (1-NN) - "
         "accuracy and macro F1 per benchmark")


def scores(true, pred, classes):
    """accuracy and macro F1 (%) of pred against true"""
    accuracy = accuracy_score(true, pred) * 100
    macro_f1 = f1_score(true, pred, labels=classes, average="macro", zero_division=0) * 100
    return f"{accuracy:.2f}", f"{macro_f1:.2f}"


rows = []
for name, display_name in DATASETS.items():
    df = pd.read_csv(PROCESSED_DIR / f"{name}_zs_rag12.csv")
    # each dataset has its own classes (RAF-DB has no contempt)
    classes = sorted(df["true_label"].unique())
    n_gated = int((df["route"] == "framework").sum())
    # the retriever-as-classifier predicts the label of the top-1 retrieved example
    rows.append([display_name, len(df), n_gated,
                 *scores(df["true_label"], df["prediction"], classes),
                 *scores(df["true_label"], df["top_label_1"], classes)])

print(f"\n{TITLE}\n{pd.DataFrame(rows, columns=COLUMNS).to_string(index=False)}")

fig, ax = plt.subplots(figsize=(12, 0.6 * len(rows) + 2))
ax.axis("off")
ax.set_title(TITLE)
table = ax.table(cellText=rows, colLabels=COLUMNS, loc="center", cellLoc="left", colLoc="left")
table.auto_set_font_size(False)
table.set_fontsize(TEXT_SIZE)
table.auto_set_column_width(col=list(range(len(COLUMNS))))
table.scale(1, 3)
for (row, column), cell in table.get_celld().items():
    # only horizontal lines between rows, like the other tables of the experiments
    cell.visible_edges = "BT" if row == 0 else "B"
    cell.set_edgecolor("#d9d9d9")
    cell.PAD = 0.08

FIGURES_DIR.mkdir(exist_ok=True)
out_path = FIGURES_DIR / f"{TITLE}.pdf"
fig.savefig(out_path, bbox_inches="tight", pad_inches=0.05)
plt.close(fig)
print(f"Saved: {out_path}")
