"""
Accuracy and macro F1 of every ablation run on the validation set (one results csv per folder under runs/).
Saves the table to figures/.

Run from the project root:
    PYTHONPATH=src python experiments/ablation_val_set/results_analysis.py
"""

from pathlib import Path

import matplotlib
# the table is only saved to a file; the default Qt backend crashes the local env when a figure is created
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

from fer_rag.evaluation.analysis import TEXT_SIZE
from fer_rag.evaluation.vis_results import validate_results

EXP_DIR = Path(__file__).resolve().parent
RUNS_DIR = EXP_DIR / "runs"
FIGURES_DIR = EXP_DIR / "figures"
COLUMNS = ["Run", "Samples", "Accuracy (%)", "Macro F1 (%)"]
TITLE = "Ablation on the validation set - accuracy and macro F1"

rows = []
first_paths = None
for results_path in sorted(RUNS_DIR.glob("*/*.csv")):
    run = results_path.parent.name
    print(f"\n=================== {run} ===================")
    # validate_results rewrites "anger" -> "angry" in the predictions and warns on anything that breaks the metrics
    df = validate_results(pd.read_csv(results_path))

    # every run must be scored over the same samples, or the rows of the table are not comparable
    if first_paths is None:
        first_paths = set(df["file_path"])
    elif set(df["file_path"]) != first_paths:
        raise ValueError(f"{run} does not hold the same samples as the other runs")

    classes = sorted(df["true_label"].unique())
    accuracy = accuracy_score(df["true_label"], df["prediction"]) * 100
    macro_f1 = f1_score(df["true_label"], df["prediction"], labels=classes, average="macro", zero_division=0) * 100
    rows.append([run, len(df), f"{accuracy:.2f}", f"{macro_f1:.2f}"])

print(f"\n{TITLE}\n{pd.DataFrame(rows, columns=COLUMNS).to_string(index=False)}")

fig, ax = plt.subplots(figsize=(12, 0.6 * len(rows) + 2))
ax.axis("off")
ax.set_title(TITLE)
table = ax.table(cellText=rows, colLabels=COLUMNS, loc="center", cellLoc="left", colLoc="left")
table.auto_set_font_size(False)
table.set_fontsize(TEXT_SIZE)
table.auto_set_column_width(col=list(range(len(COLUMNS))))
table.scale(1, 2.4)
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
