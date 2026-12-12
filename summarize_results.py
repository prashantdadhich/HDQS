"""Aggregate per-run results into the paper's tables."""
import pandas as pd
R = "results/"
b = pd.read_csv(R + "baseline_runs.csv")
print("Table 5 - Baseline comparison (mean, sd)\n", b.groupby(["prev", "method"])[["P", "R", "F1", "FPR"]].agg(["mean", "std"]).round(3).to_string())
a = pd.read_csv(R + "ablation_runs.csv")
print("\nTable 6 - Ablation\n", a.groupby("config", sort=False)[["P", "R", "F1", "FPR"]].agg(["mean", "std"]).round(3).to_string())
print("\nRetroactive eligibility correctness\n", pd.read_csv(R + "retro_eligibility.csv").mean().round(3).to_string())
print("\nRecall by defect class (10%)\n", pd.read_csv(R + "recall_by_category.csv").groupby(["category", "method"]).recall.mean().unstack().round(3).to_string())
print("\nTable 7 - Scalability\n", pd.read_csv(R + "scalability.csv").to_string(index=False))
