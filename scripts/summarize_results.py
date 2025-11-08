import pandas as pd, numpy as np, pathlib, re

def parse_log(path):
    auc, pr, tr, te = [], [], [], []
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            if "AUC score:" in line:   auc.append(float(line.split()[-1]))
            elif "PR score:" in line:  pr.append(float(line.split()[-1]))
            elif "Training time:" in line: tr.append(float(line.split()[-1]))
            elif "Testing time:" in line:  te.append(float(line.split()[-1]))
    return pd.DataFrame({"AUROC": auc, "AUPRC": pr, "Train_s": tr, "Test_s": te})

out = []
for name, file in [("mammography","results/mammography_runs.txt"),
                   ("synth_gauss","results/synth_runs.txt")]:
    df = parse_log(file)
    df["dataset"] = name
    out.append(df)

all_df = pd.concat(out, ignore_index=True)
summary = all_df.groupby("dataset").agg(["mean","std","count"]).round(6)
summary.to_csv("results/summary_mean_std.csv")

# also write a small Markdown table for the report
def pm(mean, std): 
    return f"{mean:.4f} ± {std:.4f}"

md_lines = ["| Dataset | AUROC (mean±sd) | AUPRC (mean±sd) | n |",
            "|---|---:|---:|---:|"]
for ds, sub in summary.iterrows():
    md_lines.append(f"| {ds} | {pm(sub['AUROC']['mean'], sub['AUROC']['std'])} | {pm(sub['AUPRC']['mean'], sub['AUPRC']['std'])} | {int(sub['AUROC']['count'])} |")
pathlib.Path("results/metrics_table.md").write_text("\n".join(md_lines), encoding="utf-8")

print("Wrote: results/summary_mean_std.csv and results/metrics_table.md")
