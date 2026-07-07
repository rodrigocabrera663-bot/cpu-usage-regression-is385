# Computer Activity Regression (IS-385 Numerical Methods, UNSCH)

Code companion for Assignment 01 of the Numerical Methods course (IS-385,
Universidad Nacional de San Cristobal de Huamanga). The task: predict `usr`
(percentage of CPU time spent in user mode) from the 21 attributes of the
[Computer Activity dataset](https://www.dcc.fc.up.pt/~ltorgo/Regression/cpu_act.html)
(DELVE project) using three models:

1. Multiple linear regression
2. Decision tree regression
3. k-Nearest Neighbors regression (k = 5)

All three models are evaluated under the same 10-fold cross-validation
protocol and compared on R2, RMSE, and MAE. This repository only contains
the analysis code (per the assignment's submission rules); the written
report, dataset, and generated figures/results are submitted separately.

## Contents

```
python/
  analysis.py         Main pipeline: EDA, the 3 required models, shared 10-fold CV, comparison
  extra_analyses.py   VIF (multicollinearity), paired significance tests, log(freeswap) experiment
  extra_figures.py    Extra figures for the analyses above

r/
  replication.R       Independent replication of the 3 models in R (base packages + custom kNN)
  tree_figure.R        Decision tree figure fitted directly in R (rpart)

matlab/
  mlr_least_squares.m  Multiple linear regression via the normal equations / backslash operator
```

## Notes

- Python scripts expect the dataset at `data/cpu_act.csv` (relative to the
  repo root) and write figures to `figures/` and tables/JSON to `results/`.
- The R scripts expect the same `data/cpu_act.csv` and write to `results/`
  and `figures/` as well.
- The R replication does not use `caret` or `FNN`; k-NN regression is
  implemented from scratch with a vectorized distance computation, since
  `class::knn` only supports classification.
- The MATLAB script uses the backslash operator (`X\y`), which solves the
  least-squares system via QR factorization, as a numerical cross-check of
  the Python results.

Dependencies (Python): `numpy`, `pandas`, `scikit-learn`, `scipy`,
`statsmodels`, `matplotlib`, `seaborn`.
Dependencies (R): `rpart` (base R plus this single package).
