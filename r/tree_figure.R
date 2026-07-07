# tree_figure.R
# Generates a figure of the decision tree fitted directly in R (rpart, base
# graphics), as visual evidence of the independent verification in R.
# Parallel to Figure 7 (sklearn tree in Python).

set.seed(42)
suppressMessages(library(rpart))

base_dir <- dirname(dirname(normalizePath(sub("--file=", "",
              grep("--file=", commandArgs(), value = TRUE)))))
data <- read.csv(file.path(base_dir, "data", "cpu_act.csv"))

# Regression tree; limited to 3 levels so the figure stays legible
# (same illustrative depth as Figure 7 in Python).
model <- rpart(usr ~ ., data = data, method = "anova",
                control = rpart.control(maxdepth = 3, cp = 0.001, minsplit = 20))

png(file.path(base_dir, "figures", "fig14_tree_R.png"),
    width = 1500, height = 950, res = 150)
par(mar = c(1, 1, 3, 1), xpd = NA)
plot(model, uniform = TRUE, branch = 0.6, margin = 0.08,
     main = "Regression decision tree fitted in R (rpart, first 3 levels)")
text(model, use.n = TRUE, all = FALSE, cex = 0.8, digits = 3)
dev.off()

cat("R tree figure saved: figures/fig14_tree_R.png\n")
cat("Root node rule:\n")
print(model$frame[1, c("var", "n")])
