"""
Recomputes the decision rules of the gated frameworks from the branches' class distributions and writes
one processed results csv per framework to processed_res_csv/.

The two runs hold three frameworks: zs_rag12 (zs + rag_top12), and from the zs_rag1_rag2 run both
rag1_rag2 (rag_top1 + rag_top2) and zs_rag1_rag2 (all three branches).
A branch's confidence is max(prob) of its class distribution, and its vote is the class of that max.

Rules (framework rows only; vanilla RAG rows keep the run's "prediction" in every prediction column):
    pred_sum_class_dist: the class with the highest sum of probabilities across the branches
    pred_max_conf:       the vote of the most confident branch
    pred_majority_vote:  the most voted class, a tie goes to the most confident branch (3 branches only)

Run from the project root:
    python experiments/gated_framework_comparison/process_results.py
"""

from pathlib import Path

import pandas as pd

EXP_DIR = Path(__file__).resolve().parent
IN_DIR = EXP_DIR / "full_val_set_results"
OUT_DIR = EXP_DIR / "processed_res_csv"

# name of the output csv -> (source csv, branches)
FRAMEWORKS = {
    "zs_rag12": ("ferplus_rules_direct_zs_rag12.csv", ["zs", "rag_top12"]),
    "rag1_rag2": ("ferplus_rules_direct_zs_rag1_rag2.csv", ["rag_top1", "rag_top2"]),
    "zs_rag1_rag2": ("ferplus_rules_direct_zs_rag1_rag2.csv", ["zs", "rag_top1", "rag_top2"]),
}


def prob_columns(branch, classes):
    return [f"{branch}__prob__{c}" for c in classes]


def majority_vote(votes, confs):
    """votes, confs: one row each, indexed by branch. The most voted class; on a tie, the most confident branch's vote."""
    counts = votes.value_counts()
    if (counts == counts.iloc[0]).sum() == 1:
        return counts.index[0]
    return votes[confs.idxmax()]


OUT_DIR.mkdir(exist_ok=True)

for name, (src, branches) in FRAMEWORKS.items():
    # round_trip reads the stored probabilities back exactly
    df = pd.read_csv(IN_DIR / src, float_precision="round_trip")
    fw = df["route"] == "framework"
    fw_df = df[fw]
    # every class appears as a true label of the validation set
    classes = sorted(df["true_label"].unique())

    out = df[["file_path", "true_label", "coded_true_label", "route"]
             + [col for b in branches for col in prob_columns(b, classes)]].copy()

    # each branch's class distribution, with the bare class names as columns
    probs = {b: fw_df[prob_columns(b, classes)].set_axis(classes, axis=1) for b in branches}
    votes = pd.DataFrame({b: probs[b].idxmax(axis=1) for b in branches})
    confs = pd.DataFrame({b: probs[b].max(axis=1) for b in branches})

    predictions = {
        "pred_sum_class_dist": sum(probs.values()).idxmax(axis=1),
        "pred_max_conf": pd.Series([votes.loc[i, confs.loc[i].idxmax()] for i in fw_df.index], index=fw_df.index),
    }
    if len(branches) == 3:
        predictions["pred_majority_vote"] = pd.Series(
            [majority_vote(votes.loc[i], confs.loc[i]) for i in fw_df.index], index=fw_df.index)

    # vanilla RAG rows keep the run's prediction
    for col, pred in predictions.items():
        out[col] = df["prediction"]
        out.loc[fw, col] = pred

    out_path = OUT_DIR / f"ferplus_{name}.csv"
    out.to_csv(out_path, index=False)
    print(f"{name}: {fw.sum()} framework + {(~fw).sum()} vanilla RAG rows -> {out_path}")
