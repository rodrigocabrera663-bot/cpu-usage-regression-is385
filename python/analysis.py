# -*- coding: utf-8 -*-
"""
Assignment 01 - IS-385 Numerical Methods (UNSCH)
Regression model analysis on the Computer Activity dataset (DELVE).
Goal: predict `usr` (% of CPU time spent in user mode) from 21 attributes.

This script runs the FULL analysis and saves:
  - figures/ (PNG, 150 dpi, ready for the report)
  - results/ (CSV tables and results.json with every number used in the report)
The final deliverable notebook is generated afterwards from these same steps.
"""
import json
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import (KFold, GridSearchCV, cross_validate,
                                     cross_val_score, train_test_split)
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeRegressor, plot_tree
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error

warnings.filterwarnings("ignore")
SEED = 42
np.random.seed(SEED)

BASE = Path(__file__).resolve().parents[1]
FIG = BASE / "figures"
RES = BASE / "results"
FIG.mkdir(exist_ok=True)
RES.mkdir(exist_ok=True)

plt.rcParams.update({"figure.dpi": 150, "font.size": 9, "axes.titlesize": 10,
                     "axes.labelsize": 9, "figure.autolayout": True})

results = {}

# ============================================================
# 1. LOAD AND VALIDATE
# ============================================================
df = pd.read_csv(BASE / "data" / "cpu_act.csv")
assert df.shape == (8192, 22), f"Unexpected shape: {df.shape}"
assert df.isna().sum().sum() == 0, "Missing values found"
predictors = [c for c in df.columns if c != "usr"]
X = df[predictors].to_numpy(dtype=float)
y = df["usr"].to_numpy(dtype=float)
results["dataset"] = {"rows": int(df.shape[0]), "columns": int(df.shape[1]),
                      "predictors": predictors, "missing": 0}
print(f"[1] Dataset OK: {df.shape[0]} rows x {df.shape[1]} columns, no missing values")

# ============================================================
# 2. DATA EXPLORATION
# ============================================================
# 2.1 Descriptive statistics
desc = df.describe().T
desc["cv_pct"] = 100 * desc["std"] / desc["mean"].abs()  # coefficient of variation
desc.round(3).to_csv(RES / "descriptive_statistics.csv")
results["usr_stats"] = {k: round(float(v), 4) for k, v in
                        df["usr"].describe().to_dict().items()}

# 2.2 Covariance matrix (full matrix to CSV; the report shows an excerpt)
cov = df.cov()
cov.round(2).to_csv(RES / "covariance_matrix.csv")

# 2.3 Correlation matrix + heatmap
corr = df.corr()
corr.round(3).to_csv(RES / "correlation_matrix.csv")
fig, ax = plt.subplots(figsize=(11, 9))
sns.heatmap(corr, cmap="RdBu_r", center=0, vmin=-1, vmax=1, square=True,
            linewidths=0.3, cbar_kws={"shrink": 0.8, "label": "Pearson correlation"},
            ax=ax)
ax.set_title("Correlation matrix - Computer Activity (22 variables)")
fig.savefig(FIG / "fig02_correlation_heatmap.png", bbox_inches="tight")
plt.close(fig)

# 2.4 Distribution of usr
fig, ax = plt.subplots(figsize=(7, 4))
ax.hist(y, bins=50, color="#2166ac", edgecolor="white")
ax.axvline(y.mean(), color="crimson", ls="--", lw=1.2,
           label=f"Mean = {y.mean():.2f}")
ax.axvline(np.median(y), color="darkorange", ls=":", lw=1.2,
           label=f"Median = {np.median(y):.2f}")
ax.set_xlabel("usr (% of CPU time in user mode)")
ax.set_ylabel("Frequency")
ax.set_title("Distribution of the target variable usr")
ax.legend()
fig.savefig(FIG / "fig01_hist_usr.png", bbox_inches="tight")
plt.close(fig)

# 2.5 Correlation of each predictor with usr
corr_usr = corr["usr"].drop("usr").sort_values()
corr_usr.round(4).to_csv(RES / "correlation_with_usr.csv")
fig, ax = plt.subplots(figsize=(7, 6))
colors = ["#b2182b" if v < 0 else "#2166ac" for v in corr_usr]
ax.barh(corr_usr.index, corr_usr.values, color=colors)
ax.axvline(0, color="k", lw=0.8)
ax.set_xlabel("Pearson correlation with usr")
ax.set_title("Correlation of each predictor with the target variable")
fig.savefig(FIG / "fig03_corr_with_usr.png", bbox_inches="tight")
plt.close(fig)
results["top_corr_usr"] = {k: round(float(v), 4)
                           for k, v in corr_usr.abs().sort_values(ascending=False)
                           .head(6).to_dict().items()}
print("[2] Exploration complete: descriptives, covariance, correlation, figures 1-3")

# ============================================================
# 3. SHARED VALIDATION PROTOCOL
# ============================================================
cv = KFold(n_splits=10, shuffle=True, random_state=SEED)
scoring = {"r2": "r2", "rmse": "neg_root_mean_squared_error",
           "mae": "neg_mean_absolute_error"}
# 80/20 split used ONLY for illustrative figures
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=SEED)

# ============================================================
# 4. MODEL A: MULTIPLE LINEAR REGRESSION
# ============================================================
# 4.1 sklearn fit on the full dataset (coefficients of the global model)
mlr = LinearRegression().fit(X, y)

# 4.2 NUMERICAL VERIFICATION with normal equations (X^T X) a = X^T y
Xa = np.hstack([np.ones((X.shape[0], 1)), X])       # column of ones (intercept)
XtX = Xa.T @ Xa
Xty = Xa.T @ y
coef_normal_eq = np.linalg.solve(XtX, Xty)           # linear system (course topic)
coef_sklearn = np.concatenate([[mlr.intercept_], mlr.coef_])
max_diff = float(np.max(np.abs(coef_sklearn - coef_normal_eq)))
kappa = float(np.linalg.cond(XtX))                    # condition number (course: week 07)
results["mlr"] = {
    "intercept": round(float(mlr.intercept_), 6),
    "coefficients": {p: round(float(c), 6) for p, c in zip(predictors, mlr.coef_)},
    "max_diff_sklearn_vs_normal_eq": max_diff,
    "condition_number_XtX": kappa,
    "r2_global_training": round(float(mlr.score(X, y)), 4),
}
pd.DataFrame({"variable": ["intercept"] + predictors,
              "coef_sklearn": coef_sklearn,
              "coef_normal_equations": coef_normal_eq}
             ).to_csv(RES / "mlr_coefficients_python.csv", index=False)
print(f"[4] MLR: global R2={mlr.score(X, y):.4f} | diff sklearn vs normal eq. = {max_diff:.2e} | cond(XtX)={kappa:.3e}")

# 4.3 Illustrative figures with the 80/20 split
mlr_te = LinearRegression().fit(X_tr, y_tr)
y_pred_mlr = mlr_te.predict(X_te)
fig, axes = plt.subplots(1, 2, figsize=(10, 4))
axes[0].scatter(y_te, y_pred_mlr, s=6, alpha=0.35, color="#2166ac")
lims = [min(y_te.min(), y_pred_mlr.min()), 100]
axes[0].plot(lims, lims, "r--", lw=1)
axes[0].set_xlabel("actual usr"); axes[0].set_ylabel("predicted usr")
axes[0].set_title(f"MLR: predicted vs actual (20% test)  R2={r2_score(y_te, y_pred_mlr):.3f}")
resid = y_te - y_pred_mlr
axes[1].scatter(y_pred_mlr, resid, s=6, alpha=0.35, color="#762a83")
axes[1].axhline(0, color="r", ls="--", lw=1)
axes[1].set_xlabel("predicted usr"); axes[1].set_ylabel("Residual (actual - predicted)")
axes[1].set_title("MLR: residuals (non-random pattern = non-linearity)")
fig.savefig(FIG / "fig04_mlr_pred_residuals.png", bbox_inches="tight")
plt.close(fig)

# ============================================================
# 5. MODEL B: DECISION TREE
# ============================================================
# 5.1 Overfitting demonstration: unrestricted tree
tree_full = DecisionTreeRegressor(random_state=SEED).fit(X_tr, y_tr)
r2_train_full = float(tree_full.score(X_tr, y_tr))
r2_test_full = float(tree_full.score(X_te, y_te))

# 5.2 Depth selection by CV (grid 4..20, same folds)
grid = GridSearchCV(DecisionTreeRegressor(random_state=SEED),
                    {"max_depth": list(range(4, 21))},
                    cv=cv, scoring="r2", n_jobs=-1)
grid.fit(X, y)
best_depth = int(grid.best_params_["max_depth"])
results["tree"] = {
    "r2_train_unrestricted": round(r2_train_full, 4),
    "r2_test_unrestricted": round(r2_test_full, 4),
    "optimal_depth_cv": best_depth,
    "r2_cv_optimal_depth": round(float(grid.best_score_), 4),
}
print(f"[5] Tree: overfit train R2={r2_train_full:.4f} vs test {r2_test_full:.4f} | best max_depth={best_depth} (CV R2={grid.best_score_:.4f})")

tree_opt = DecisionTreeRegressor(max_depth=best_depth, random_state=SEED)

# 5.3 Figure: first levels of the tree + feature importances
tree_fig = DecisionTreeRegressor(max_depth=3, random_state=SEED).fit(X, y)
fig, ax = plt.subplots(figsize=(13, 5.5))
plot_tree(tree_fig, feature_names=predictors, filled=True, rounded=True,
          fontsize=7, ax=ax, impurity=False, precision=1)
ax.set_title("Decision tree: first 3 levels (illustrative)")
fig.savefig(FIG / "fig05_tree_levels.png", bbox_inches="tight")
plt.close(fig)

tree_imp = DecisionTreeRegressor(max_depth=best_depth, random_state=SEED).fit(X, y)
imp = pd.Series(tree_imp.feature_importances_, index=predictors).sort_values()
imp.round(4).to_csv(RES / "tree_feature_importances.csv")
fig, ax = plt.subplots(figsize=(7, 6))
ax.barh(imp.index, imp.values, color="#1b7837")
ax.set_xlabel("Importance (normalized MSE reduction)")
ax.set_title(f"Feature importance - Tree (max_depth={best_depth})")
fig.savefig(FIG / "fig06_tree_importances.png", bbox_inches="tight")
plt.close(fig)
results["tree"]["top_importances"] = {k: round(float(v), 4)
                                      for k, v in imp.sort_values(ascending=False)
                                      .head(6).to_dict().items()}

# ============================================================
# 6. MODEL C: k-NN (k=5, required by the assignment)
# ============================================================
knn5 = Pipeline([("scaler", StandardScaler()),
                 ("knn", KNeighborsRegressor(n_neighbors=5))])

# 6.1 Justifying standardization: compare with/without scaling (quick CV)
r2_knn_unscaled = cross_val_score(KNeighborsRegressor(n_neighbors=5), X, y,
                                  cv=cv, scoring="r2", n_jobs=-1)
r2_knn_scaled = cross_val_score(knn5, X, y, cv=cv, scoring="r2", n_jobs=-1)
results["knn"] = {
    "r2_cv_unscaled": round(float(r2_knn_unscaled.mean()), 4),
    "r2_cv_scaled": round(float(r2_knn_scaled.mean()), 4),
}
print(f"[6] kNN k=5: CV R2 unscaled={r2_knn_unscaled.mean():.4f} vs scaled={r2_knn_scaled.mean():.4f}")

# 6.2 R2 vs k curve (checking that k=5 is reasonable; the deliverable uses k=5)
ks = list(range(1, 26))
r2_by_k = []
for k in ks:
    pipe_k = Pipeline([("scaler", StandardScaler()),
                       ("knn", KNeighborsRegressor(n_neighbors=k))])
    r2_by_k.append(float(cross_val_score(pipe_k, X, y, cv=cv, scoring="r2",
                                         n_jobs=-1).mean()))
fig, ax = plt.subplots(figsize=(7, 4))
ax.plot(ks, r2_by_k, "o-", color="#2166ac", ms=4)
ax.axvline(5, color="crimson", ls="--", lw=1.2, label="k=5 (assignment)")
ax.set_xlabel("k (number of neighbors)")
ax.set_ylabel("Average R2 (10-fold CV)")
ax.set_title("k-NN: sensitivity of performance to the value of k")
ax.legend()
fig.savefig(FIG / "fig07_k_curve_knn.png", bbox_inches="tight")
plt.close(fig)
results["knn"]["k_curve"] = {str(k): round(v, 4) for k, v in zip(ks, r2_by_k)}
results["knn"]["best_k_curve"] = int(ks[int(np.argmax(r2_by_k))])

# ============================================================
# 7. FINAL COMPARISON: SHARED 10-FOLD CV
# ============================================================
models = {
    "Multiple linear regression": Pipeline([("scaler", StandardScaler()),
                                            ("model", LinearRegression())]),
    f"Decision tree (max_depth={best_depth})": tree_opt,
    "k-NN (k=5, standardized)": knn5,
}
table = []
by_fold = {}
for name, model in models.items():
    cvres = cross_validate(model, X, y, cv=cv, scoring=scoring, n_jobs=-1)
    row = {
        "model": name,
        "r2_mean": float(cvres["test_r2"].mean()),
        "r2_sd": float(cvres["test_r2"].std()),
        "rmse_mean": float(-cvres["test_rmse"].mean()),
        "rmse_sd": float(cvres["test_rmse"].std()),
        "mae_mean": float(-cvres["test_mae"].mean()),
        "mae_sd": float(cvres["test_mae"].std()),
    }
    table.append(row)
    by_fold[name] = {"r2": [round(float(v), 4) for v in cvres["test_r2"]],
                     "rmse": [round(float(-v), 4) for v in cvres["test_rmse"]],
                     "mae": [round(float(-v), 4) for v in cvres["test_mae"]]}
    print(f"[7] {name}: R2={row['r2_mean']:.4f}+-{row['r2_sd']:.4f} | RMSE={row['rmse_mean']:.3f} | MAE={row['mae_mean']:.3f}")

table_df = pd.DataFrame(table).set_index("model")
table_df.round(4).to_csv(RES / "model_comparison_cv.csv")
results["comparison_cv"] = table_df.round(4).to_dict(orient="index")
results["metrics_by_fold"] = by_fold
best = table_df["r2_mean"].idxmax()
results["best_model"] = best

# 7.1 Comparison figure
fig, axes = plt.subplots(1, 3, figsize=(12, 4))
short_names = ["MLR", f"Tree (d={best_depth})", "k-NN (k=5)"]
colors3 = ["#2166ac", "#1b7837", "#b2182b"]
for ax, met, title in zip(axes, ["r2", "rmse", "mae"],
                          ["R2 (higher is better)", "RMSE (lower is better)",
                           "MAE (lower is better)"]):
    means = table_df[f"{met}_mean"].values
    sds = table_df[f"{met}_sd"].values
    ax.bar(short_names, means, yerr=sds, capsize=4, color=colors3)
    ax.set_title(title)
    for i, v in enumerate(means):
        ax.text(i, v, f"{v:.3f}", ha="center", va="bottom", fontsize=8)
fig.suptitle("Model comparison - 10-fold cross-validation (same folds)")
fig.savefig(FIG / "fig08_cv_comparison.png", bbox_inches="tight")
plt.close(fig)

# 7.2 Predicted vs actual scatter for the 3 models (illustrative 80/20 split)
fig, axes = plt.subplots(1, 3, figsize=(13, 4.2))
for ax, (name, model), short, color in zip(axes, models.items(),
                                           short_names, colors3):
    model.fit(X_tr, y_tr)
    yp = model.predict(X_te)
    ax.scatter(y_te, yp, s=5, alpha=0.3, color=color)
    ax.plot([0, 100], [0, 100], "k--", lw=1)
    ax.set_xlabel("actual usr"); ax.set_ylabel("predicted usr")
    ax.set_title(f"{short}  test R2={r2_score(y_te, yp):.3f}")
fig.suptitle("Predicted vs actual on the test set (illustrative 80/20 split)")
fig.savefig(FIG / "fig09_scatter_3models.png", bbox_inches="tight")
plt.close(fig)

# ============================================================
# 8. SAVE RESULTS
# ============================================================
with open(RES / "results.json", "w", encoding="utf-8") as f:
    json.dump(results, f, indent=2, ensure_ascii=False)
print(f"\n[8] DONE. Best model according to 10-fold CV R2: {best}")
print(f"    Figures in: {FIG}")
print(f"    Tables and results.json in: {RES}")
