# replication.R
# Assignment 01 - IS-385 Numerical Methods (UNSCH)
#
# INDEPENDENT verification in R of the 3 models required by the assignment,
# as additional triangulation against the Python/scikit-learn results.
# Does not use caret (not installed) nor FNN: implements the protocol with
# R base packages (rpart for the tree, and a custom vectorized regression
# k-NN implementation, since class::knn only does classification).
#
# NOTE: due to differences between R's and Python's random number generators,
# the 10 folds are NOT bit-identical to Python's even with the same seed (42)
# and the same procedure (shuffle and split into 10). This is an INDEPENDENT
# replication under an equivalent protocol, not an identical fold-by-fold
# comparison.

set.seed(42)

base_dir <- dirname(dirname(normalizePath(sub("--file=", "", grep("--file=", commandArgs(), value = TRUE)))))
data <- read.csv(file.path(base_dir, "data", "cpu_act.csv"))
cat(sprintf("Data loaded: %d rows x %d columns\n", nrow(data), ncol(data)))

predictors <- setdiff(names(data), "usr")
X <- as.matrix(data[, predictors])
y <- data$usr
n <- nrow(X)

# --- 10-fold CV (shuffled, seed 42) ---------------------------------------
k_folds <- 10
order_idx <- sample(n)
folds <- cut(seq_along(order_idx), breaks = k_folds, labels = FALSE)

r2_score <- function(y_true, y_pred) 1 - sum((y_true - y_pred)^2) / sum((y_true - mean(y_true))^2)
rmse_score <- function(y_true, y_pred) sqrt(mean((y_true - y_pred)^2))
mae_score <- function(y_true, y_pred) mean(abs(y_true - y_pred))

# Vectorized regression k-NN (class::knn does not support regression)
knn_reg <- function(train_X, train_y, test_X, k = 5) {
  train_sq <- rowSums(train_X^2)
  test_sq <- rowSums(test_X^2)
  cross <- train_X %*% t(test_X)
  d2 <- outer(train_sq, test_sq, "+") - 2 * cross   # n_train x n_test
  apply(d2, 2, function(col) mean(train_y[order(col)[1:k]]))
}

results <- data.frame()
suppressMessages(library(rpart))

for (fold_i in 1:k_folds) {
  idx_test <- order_idx[folds == fold_i]
  idx_train <- setdiff(order_idx, idx_test)

  Xtr <- X[idx_train, ]; ytr <- y[idx_train]
  Xte <- X[idx_test, ]; yte <- y[idx_test]

  # --- 1. Multiple linear regression ---
  df_tr <- as.data.frame(Xtr); df_tr$usr <- ytr
  df_te <- as.data.frame(Xte)
  m_lm <- lm(usr ~ ., data = df_tr)
  pred_lm <- predict(m_lm, newdata = df_te)

  # --- 2. Decision tree (rpart), depth equivalent to max_depth=10 ---
  m_tree <- rpart(usr ~ ., data = df_tr, method = "anova",
                   control = rpart.control(maxdepth = 10, cp = 0.0001, minsplit = 20))
  pred_tree <- predict(m_tree, newdata = df_te)

  # --- 3. k-NN (k=5) with predictors standardized using train mean/sd ---
  means <- colMeans(Xtr); sds <- apply(Xtr, 2, sd)
  Xtr_s <- scale(Xtr, center = means, scale = sds)
  Xte_s <- scale(Xte, center = means, scale = sds)
  pred_knn <- knn_reg(Xtr_s, ytr, Xte_s, k = 5)

  results <- rbind(results, data.frame(
    fold = fold_i,
    model = c("MLR", "Tree_d10", "kNN_k5"),
    r2 = c(r2_score(yte, pred_lm), r2_score(yte, pred_tree), r2_score(yte, pred_knn)),
    rmse = c(rmse_score(yte, pred_lm), rmse_score(yte, pred_tree), rmse_score(yte, pred_knn)),
    mae = c(mae_score(yte, pred_lm), mae_score(yte, pred_tree), mae_score(yte, pred_knn))
  ))
  cat(sprintf("Fold %2d done\n", fold_i))
}

summary_df <- aggregate(cbind(r2, rmse, mae) ~ model, data = results,
                         FUN = function(v) c(mean = mean(v), sd = sd(v)))
cat("\n=== Summary (10-fold CV, R) ===\n")
print(summary_df)

write.csv(results, file.path(base_dir, "results", "r_replication_by_fold.csv"), row.names = FALSE)

summary_flat <- data.frame(
  model = summary_df$model,
  r2_mean = summary_df$r2[, "mean"], r2_sd = summary_df$r2[, "sd"],
  rmse_mean = summary_df$rmse[, "mean"], rmse_sd = summary_df$rmse[, "sd"],
  mae_mean = summary_df$mae[, "mean"], mae_sd = summary_df$mae[, "sd"]
)
write.csv(summary_flat, file.path(base_dir, "results", "r_replication_summary.csv"), row.names = FALSE)
cat("\nSaved: results/r_replication_by_fold.csv and r_replication_summary.csv\n")
