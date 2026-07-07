# -*- coding: utf-8 -*-
"""
Generates the 4 figures for the extra methodological analyses (VIF,
log-transform, significance, R replication). Uses the data/results already
computed by analysis.py and extra_analyses.py, without recomputing anything
beyond what is strictly needed for plotting.
"""
import csv
import json
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score

warnings.filterwarnings("ignore")
SEED = 42
BASE = Path(__file__).resolve().parents[1]
FIG = BASE / "figures"
RES = BASE / "results"
plt.rcParams.update({"figure.dpi": 150, "font.size": 9, "axes.titlesize": 10,
                     "axes.labelsize": 9, "figure.autolayout": True})

# ============================================================
# FIG 10: MLR with log(freeswap) - predicted vs actual, and residuals
# ============================================================
df = pd.read_csv(BASE / "data" / "cpu_act.csv")
predictors = [c for c in df.columns if c != "usr"]
X = df[predictors].to_numpy(float)
y = df["usr"].to_numpy(float)
idx_fs = predictors.index("freeswap")

X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=SEED)
X_tr_log, X_te_log = X_tr.copy(), X_te.copy()
X_tr_log[:, idx_fs] = np.log1p(X_tr_log[:, idx_fs])
X_te_log[:, idx_fs] = np.log1p(X_te_log[:, idx_fs])

m_log = LinearRegression().fit(X_tr_log, y_tr)
y_pred_log = m_log.predict(X_te_log)

fig, axes = plt.subplots(1, 2, figsize=(10, 4))
axes[0].scatter(y_te, y_pred_log, s=6, alpha=0.35, color="#1b7837")
axes[0].plot([0, 100], [0, 100], "r--", lw=1)
axes[0].set_xlabel("Actual usr"); axes[0].set_ylabel("Predicted usr")
axes[0].set_title(f"MLR log(freeswap): predicted vs actual  R2={r2_score(y_te, y_pred_log):.3f}")
resid = y_te - y_pred_log
axes[1].scatter(y_pred_log, resid, s=6, alpha=0.35, color="#762a83")
axes[1].axhline(0, color="r", ls="--", lw=1)
axes[1].set_xlabel("Predicted usr"); axes[1].set_ylabel("Residual (actual - predicted)")
axes[1].set_title("MLR log(freeswap): residuals (no negative values)")
fig.savefig(FIG / "fig10_mlrlog_pred_residuals.png", bbox_inches="tight")
plt.close(fig)
print("[10] Saved: fig10_mlrlog_pred_residuals.png")

# ============================================================
# FIG 11: VIF (horizontal bars, all predictors)
# ============================================================
vif = pd.read_csv(RES / "vif_predictors.csv").sort_values("VIF")
fig, ax = plt.subplots(figsize=(7, 6))
colors = ["#b2182b" if v > 10 else "#2166ac" for v in vif["VIF"]]
ax.barh(vif["variable"], vif["VIF"], color=colors)
ax.axvline(10, color="k", ls="--", lw=1, label="VIF threshold = 10")
ax.set_xlabel("Variance Inflation Factor (VIF)")
ax.set_title("VIF of the 21 predictors (red: significant multicollinearity)")
ax.legend(loc="lower right")
fig.savefig(FIG / "fig11_vif.png", bbox_inches="tight")
plt.close(fig)
print("[11] Saved: fig11_vif.png")

# ============================================================
# FIG 12: Boxplot of R2 by fold, 4 models (MLR, MLR-log, Tree, kNN)
# ============================================================
results = json.loads((RES / "results.json").read_text(encoding="utf-8"))
mlr_log_data = json.loads((RES / "mlr_log_freeswap_by_fold.json").read_text(encoding="utf-8"))
fold_data = results["metrics_by_fold"]
name_mlr = "Multiple linear regression"
name_tree = [k for k in fold_data if "tree" in k.lower()][0]
name_knn = [k for k in fold_data if "k-NN" in k][0]

box_data = [fold_data[name_mlr]["r2"], mlr_log_data["r2_by_fold"],
            fold_data[name_tree]["r2"], fold_data[name_knn]["r2"]]
labels = ["MLR\n(original)", "MLR\nlog(freeswap)", "Tree\n(d=10)", "k-NN\n(k=5)"]
box_colors = ["#2166ac", "#1b7837", "#1b7837", "#b2182b"]

fig, ax = plt.subplots(figsize=(7.5, 4.5))
bp = ax.boxplot(box_data, tick_labels=labels, patch_artist=True, widths=0.55)
for patch, color in zip(bp["boxes"], box_colors):
    patch.set_facecolor(color); patch.set_alpha(0.55)
for i, data in enumerate(box_data, start=1):
    ax.scatter([i] * len(data), data, color="black", s=12, zorder=3, alpha=0.6)
ax.set_ylabel("R2 (10-fold CV)")
ax.set_title("R2 distribution by fold: MLR, MLR log(freeswap), Tree and kNN")
fig.savefig(FIG / "fig12_boxplot_r2_4models.png", bbox_inches="tight")
plt.close(fig)
print("[12] Saved: fig12_boxplot_r2_4models.png")

# ============================================================
# FIG 13: Python vs R comparison (grouped bars)
# ============================================================
repl = {}
with open(RES / "r_replication_summary.csv", encoding="utf-8") as f:
    for row in csv.DictReader(f):
        repl[row["model"]] = row

cmp_ = results["comparison_cv"]
model_map = {"MLR": name_mlr, "Tree_d10": name_tree, "kNN_k5": name_knn}
short_names = ["MLR", "Tree (d=10)", "k-NN (k=5)"]
r2_py = [cmp_[model_map[k]]["r2_mean"] for k in ["MLR", "Tree_d10", "kNN_k5"]]
r2_r = [float(repl[k]["r2_mean"]) for k in ["MLR", "Tree_d10", "kNN_k5"]]
rmse_py = [cmp_[model_map[k]]["rmse_mean"] for k in ["MLR", "Tree_d10", "kNN_k5"]]
rmse_r = [float(repl[k]["rmse_mean"]) for k in ["MLR", "Tree_d10", "kNN_k5"]]

x = np.arange(3)
w = 0.35
fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
axes[0].bar(x - w/2, r2_py, w, label="Python (scikit-learn)", color="#2166ac")
axes[0].bar(x + w/2, r2_r, w, label="R (lm/rpart/custom kNN)", color="#b2182b")
axes[0].set_xticks(x); axes[0].set_xticklabels(short_names)
axes[0].set_ylabel("R2"); axes[0].set_title("R2 by language"); axes[0].legend()
axes[1].bar(x - w/2, rmse_py, w, label="Python", color="#2166ac")
axes[1].bar(x + w/2, rmse_r, w, label="R", color="#b2182b")
axes[1].set_xticks(x); axes[1].set_xticklabels(short_names)
axes[1].set_ylabel("RMSE"); axes[1].set_title("RMSE by language"); axes[1].legend()
fig.suptitle("Independent verification: Python vs R (equivalent 10-fold CV protocol)")
fig.savefig(FIG / "fig13_python_r_comparison.png", bbox_inches="tight")
plt.close(fig)
print("[13] Saved: fig13_python_r_comparison.png")

print("\nDone: 4 new figures in", FIG)
