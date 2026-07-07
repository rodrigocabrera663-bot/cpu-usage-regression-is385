# -*- coding: utf-8 -*-
"""
Additional methodological analyses for Assignment 01 (IS-385):
  1. VIF (variance inflation factor) to diagnose multicollinearity
  2. Statistical significance test between models (paired t-test + Wilcoxon)
     on the R2 of the same 10 folds
  3. Logarithmic transformation of freeswap in the MLR (given its strong skew)

Everything is saved to results/ so the report can cite it without manual transcription.
"""
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import KFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, FunctionTransformer
from statsmodels.stats.outliers_influence import variance_inflation_factor

warnings.filterwarnings("ignore")
SEED = 42
BASE = Path(__file__).resolve().parents[1]
RES = BASE / "results"

df = pd.read_csv(BASE / "data" / "cpu_act.csv")
predictors = [c for c in df.columns if c != "usr"]
X = df[predictors].to_numpy(dtype=float)
y = df["usr"].to_numpy(dtype=float)

previous_results = json.loads((RES / "results.json").read_text(encoding="utf-8"))

# ============================================================
# 1. VIF (variance inflation factor)
# ============================================================
Xc = df[predictors].copy()
Xc.insert(0, "const", 1.0)  # VIF requires an intercept column
vif = pd.DataFrame({
    "variable": predictors,
    "VIF": [variance_inflation_factor(Xc.values, i + 1) for i in range(len(predictors))],
}).sort_values("VIF", ascending=False)
vif.to_csv(RES / "vif_predictors.csv", index=False)
print("=== VIF (top 8) ===")
print(vif.head(8).to_string(index=False))
n_vif_high = int((vif["VIF"] > 10).sum())
print(f"Predictors with VIF > 10: {n_vif_high} out of {len(predictors)}")

# ============================================================
# 2. Statistical significance test between models (same 10 folds)
# ============================================================
fold_data = previous_results["metrics_by_fold"]
names = list(fold_data.keys())
pairs = [(names[0], names[1]), (names[0], names[2]), (names[1], names[2])]

sig_rows = []
for a, b in pairs:
    for metric in ("r2", "rmse", "mae"):
        va = np.array(fold_data[a][metric])
        vb = np.array(fold_data[b][metric])
        t_stat, t_p = stats.ttest_rel(va, vb)
        try:
            w_stat, w_p = stats.wilcoxon(va, vb)
        except ValueError:
            w_stat, w_p = np.nan, np.nan
        sig_rows.append({
            "model_a": a, "model_b": b, "metric": metric,
            "mean_difference": float(np.mean(va - vb)),
            "t_stat": float(t_stat), "t_p_value": float(t_p),
            "wilcoxon_stat": float(w_stat), "wilcoxon_p_value": float(w_p),
        })
sig_df = pd.DataFrame(sig_rows)
sig_df.to_csv(RES / "statistical_significance.csv", index=False)
print("\n=== Statistical significance (R2, paired t-test) ===")
print(sig_df[sig_df["metric"] == "r2"][["model_a", "model_b", "mean_difference",
                                       "t_stat", "t_p_value"]].to_string(index=False))

# ============================================================
# 3. Logarithmic transformation of freeswap in the MLR
# ============================================================
cv = KFold(n_splits=10, shuffle=True, random_state=SEED)
scoring = {"r2": "r2", "rmse": "neg_root_mean_squared_error", "mae": "neg_mean_absolute_error"}

idx_freeswap = predictors.index("freeswap")


def log_freeswap(Xarr):
    Xarr = Xarr.copy()
    Xarr[:, idx_freeswap] = np.log1p(Xarr[:, idx_freeswap])
    return Xarr


mlr_log = Pipeline([
    ("log_freeswap", FunctionTransformer(log_freeswap)),
    ("model", LinearRegression()),
])
cv_log = cross_validate(mlr_log, X, y, cv=cv, scoring=scoring, n_jobs=-1)

mlr_original = previous_results["comparison_cv"]["Multiple linear regression"]
log_result = {
    "r2_mean": float(cv_log["test_r2"].mean()), "r2_sd": float(cv_log["test_r2"].std()),
    "rmse_mean": float(-cv_log["test_rmse"].mean()), "rmse_sd": float(cv_log["test_rmse"].std()),
    "mae_mean": float(-cv_log["test_mae"].mean()), "mae_sd": float(cv_log["test_mae"].std()),
}
print("\n=== MLR with log(freeswap) vs original MLR ===")
print(f"Original      : R2={mlr_original['r2_mean']:.4f} | RMSE={mlr_original['rmse_mean']:.3f}")
print(f"Log(freeswap) : R2={log_result['r2_mean']:.4f} | RMSE={log_result['rmse_mean']:.3f}")

with open(RES / "mlr_log_freeswap_by_fold.json", "w", encoding="utf-8") as f:
    json.dump({
        "r2_by_fold": cv_log["test_r2"].tolist(),
        "rmse_by_fold": (-cv_log["test_rmse"]).tolist(),
        "mae_by_fold": (-cv_log["test_mae"]).tolist(),
    }, f, indent=2)

# ============================================================
# Save consolidated summary
# ============================================================
summary = {
    "vif": {
        "n_predictors_vif_over_10": n_vif_high,
        "top5": vif.head(5).set_index("variable")["VIF"].round(2).to_dict(),
    },
    "significance": sig_df[sig_df["metric"] == "r2"].to_dict(orient="records"),
    "log_transform_freeswap": {
        "mlr_original": {"r2_mean": mlr_original["r2_mean"], "rmse_mean": mlr_original["rmse_mean"]},
        "mlr_log_freeswap": log_result,
        "r2_improvement": log_result["r2_mean"] - mlr_original["r2_mean"],
    },
}
with open(RES / "extra_analyses.json", "w", encoding="utf-8") as f:
    json.dump(summary, f, indent=2, ensure_ascii=False)
print("\nSaved: results/vif_predictors.csv, statistical_significance.csv, "
      "extra_analyses.json, mlr_log_freeswap_by_fold.json")
