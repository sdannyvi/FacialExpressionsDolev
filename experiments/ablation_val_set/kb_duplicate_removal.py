"""
The FER+ knowledge base before and after duplicate removal (the KB samples that also appear in the test set,
see ablation/cleaned_kb_sets/fer_plus_kb_50%.log). Saves two tables to figures/:
    the class distribution of each knowledge base, and
    the accuracy and macro F1 of the retriever-as-classifier (1-NN) and of RAG with each knowledge base.

Run from the project root:
    PYTHONPATH=src python experiments/ablation_val_set/kb_duplicate_removal.py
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
PROJECT_ROOT = EXP_DIR.parents[1]
FIGURES_DIR = EXP_DIR / "figures"
KB_BEFORE = PROJECT_ROOT / "rag_thresholds" / "train_test_sets" / "kb_50%.csv"
KB_AFTER = PROJECT_ROOT / "ablation" / "cleaned_kb_sets" / "fer_plus_kb_50%.csv"
# RAG runs on the same test set, the first with the original knowledge base, the second with the cleaned one
RESULTS_BEFORE = EXP_DIR / "runs" / "clip_lda_top2" / "clip_lda_top2_10054.csv"
RESULTS_AFTER = PROJECT_ROOT / "experiments" / "generator_comparison" / "runs" / "llava_next_34b" / "rag_llava_next_34b_8704.csv"
# the order of the class columns in the table
CLASSES = ["angry", "contempt", "disgust", "fear", "happy", "neutral", "sad", "surprise"]


def save_table(rows, columns, figures_dir, title, width=16):
    """print the table and save it as <figures_dir>/<title>.pdf. returns: the table as a dataframe."""
    table_df = pd.DataFrame(rows, columns=columns)
    print(f"\n{title}\n{table_df.to_string(index=False)}")

    fig, ax = plt.subplots(figsize=(width, 0.6 * len(rows) + 1.5))
    ax.axis("off")
    ax.set_title(title)
    table = ax.table(cellText=rows, colLabels=columns, loc="center", cellLoc="left", colLoc="left")
    table.auto_set_font_size(False)
    table.set_fontsize(TEXT_SIZE)
    table.auto_set_column_width(col=list(range(len(columns))))
    table.scale(1, 2.4)
    for (row, column), cell in table.get_celld().items():
        # only horizontal lines between rows, like the other tables of the experiments
        cell.visible_edges = "BT" if row == 0 else "B"
        cell.set_edgecolor("#d9d9d9")
        cell.PAD = 0.08

    figures_dir.mkdir(exist_ok=True)
    out_path = figures_dir / f"{title}.pdf"
    fig.savefig(out_path, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)
    print(f"Saved: {out_path}")
    return table_df


def table_kb_duplicate_removal(kb_sets, classes, figures_dir, title):
    """
    kb_sets: {row name: knowledge base dataframe}, e.g. {"Before": ..., "After": ...}.
    classes: the class columns, in the order they are shown.
    One row per knowledge base: every class cell is 'count (percentage of that knowledge base)', then the total.
    Saved as <figures_dir>/<title>.pdf. returns: the table as a dataframe.
    """
    # a class missing from the list would silently drop its samples from the class cells
    for name, df in kb_sets.items():
        missing = set(df["true_label"].unique()) - set(classes)
        if missing:
            raise ValueError(f"the '{name}' knowledge base has classes that are not in the table: {missing}")

    columns = ["Duplicate removal"] + classes + ["Total"]

    rows = []
    for name, df in kb_sets.items():
        counts = df["true_label"].value_counts()
        total = len(df)
        rows.append([name] + [f"{counts.get(c, 0):,} ({100 * counts.get(c, 0) / total:.1f}%)" for c in classes]
                    + [f"{total:,}"])
    return save_table(rows, columns, figures_dir, title)


def table_performance_duplicate_removal(results, classes, figures_dir, title):
    """
    results: {row name: RAG results dataframe, validated with validate_results}, e.g. {"Before": ..., "After": ...}.
             All must hold the same test samples.
    classes: the classes macro F1 averages over.
    One row per results file: accuracy and macro F1 of the retriever-as-classifier (the label of the top-1
    retrieved example) and of RAG. Saved as <figures_dir>/<title>.pdf. returns: the table as a dataframe.
    """
    # the rows are compared with each other, so they must be scored over the same samples
    paths = [set(df["file_path"]) for df in results.values()]
    if any(p != paths[0] for p in paths):
        raise ValueError("the results files do not hold the same test samples")

    def scores(true, pred):
        accuracy = accuracy_score(true, pred) * 100
        macro_f1 = f1_score(true, pred, labels=classes, average="macro", zero_division=0) * 100
        return [f"{accuracy:.2f}", f"{macro_f1:.2f}"]

    columns = ["Duplicate removal", "Retriever-as-classifier\naccuracy (%)", "Retriever-as-classifier\nmacro F1 (%)",
               "RAG\naccuracy (%)", "RAG\nmacro F1 (%)"]
    rows = [[name] + scores(df["true_label"], df["top_label_1"]) + scores(df["true_label"], df["prediction"])
            for name, df in results.items()]
    return save_table(rows, columns, figures_dir, title, width=14)


table_kb_duplicate_removal({"Before": pd.read_csv(KB_BEFORE), "After": pd.read_csv(KB_AFTER)}, CLASSES, FIGURES_DIR,
                           title="FER+ knowledge base class distribution before and after duplicate removal")

# validate_results rewrites "anger" -> "angry" in the predictions and warns on anything that breaks the metrics
table_performance_duplicate_removal(
    {"Before": validate_results(pd.read_csv(RESULTS_BEFORE)), "After": validate_results(pd.read_csv(RESULTS_AFTER))},
    CLASSES, FIGURES_DIR,
    title="Retriever-as-classifier and RAG before and after knowledge base duplicate removal")
