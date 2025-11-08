# plot_roc_pr_mammo.py
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, precision_recall_curve, auc, average_precision_score
from detectors import OptIForest
import pathlib

DATA_NAME = "mammography"   # uses data/mammography.csv
HAS_HEADER = True           # we saved mammography.csv with a header row

def load_xy(name):
    df = pd.read_csv(f"data/{name}.csv", header=0 if HAS_HEADER else None)
    X = df.iloc[:, :-1].to_numpy()
    y = df.iloc[:, -1].astype(int).to_numpy()
    return X, y

def main():
    out_dir = pathlib.Path("results")
    out_dir.mkdir(exist_ok=True)

    X, y = load_xy(DATA_NAME)

    # Train OptIForest once (same settings as report)
    model = OptIForest("L2OPT", num_ensemblers=100, threshold=403, branch=0)
    model.fit(X)

    # IMPORTANT: use "higher = more anomalous" scores for curves
    scores = -model.decision_function(X)

    # --- ROC ---
    fpr, tpr, _ = roc_curve(y, scores)          # positive class is y==1 (anomaly)
    roc_auc = auc(fpr, tpr)

    plt.figure(figsize=(6,5))
    plt.plot(fpr, tpr, lw=2, label=f"ROC curve (AUROC = {roc_auc:.3f})")
    plt.plot([0,1], [0,1], "--", lw=1, label="Chance")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate (Recall)")
    plt.title("OptIForest ROC – Mammography")
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(out_dir / "roc_mammography.png", dpi=160)
    plt.close()

    # Save ROC points (optional, useful for appendix)
    pd.DataFrame({"fpr": fpr, "tpr": tpr}).to_csv(out_dir / "roc_mammography_points.csv", index=False)

    # --- Precision–Recall ---
    precision, recall, _ = precision_recall_curve(y, scores)
    ap = average_precision_score(y, scores)

    # class prevalence baseline
    prevalence = y.mean()

    plt.figure(figsize=(6,5))
    plt.plot(recall, precision, lw=2, label=f"PR curve (AUPRC = {ap:.3f})")
    plt.hlines(prevalence, 0, 1, colors="gray", linestyles="--", label=f"Baseline = {prevalence:.3f}")
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("OptIForest Precision–Recall – Mammography")
    plt.xlim(0,1); plt.ylim(0,1.05)
    plt.legend(loc="lower left")
    plt.tight_layout()
    plt.savefig(out_dir / "pr_mammography.png", dpi=160)
    plt.close()

    # Save PR points (optional)
    pd.DataFrame({"recall": recall, "precision": precision}).to_csv(out_dir / "pr_mammography_points.csv", index=False)

    print("Wrote: results/roc_mammography.png, results/pr_mammography.png")
    print("      + CSV points in results/ (optional for appendix)")

if __name__ == "__main__":
    main()
