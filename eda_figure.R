# Builds the two-panel EDA figure for the report (results/eda_figure.png).
#   (a) Training windows on PC1/PC2, one panel per activity.
#   (b) PC1 density within each activity, one line per training participant.
# Uses the same data loading, palette and PCA as eda.Rmd.
# Run from the recognition_proj folder: Rscript eda_figure.R

library(ggplot2)
library(patchwork)

activities <- c("Walking", "Upstairs", "Downstairs", "Sitting", "Standing", "Lying")
activity_cols <- setNames(
  c("#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"),
  activities
)

theme_set(
  theme_minimal(base_size = 9) +
    theme(panel.grid.minor = element_blank(),
          panel.grid.major = element_line(colour = "grey92", linewidth = 0.3),
          strip.text = element_text(face = "bold", hjust = 0),
          plot.title.position = "plot",
          plot.tag = element_text(face = "bold"))
)

# ---- Load training data (the dataset must already be in data/) ----
root <- file.path("data", "UCI HAR Dataset")
feature_names <- make.unique(
  read.table(file.path(root, "features.txt"), stringsAsFactors = FALSE)[[2]]
)
x <- matrix(scan(file.path(root, "train", "X_train.txt"), quiet = TRUE),
            ncol = 561, byrow = TRUE, dimnames = list(NULL, feature_names))
y <- factor(activities[scan(file.path(root, "train", "y_train.txt"),
                            what = integer(), quiet = TRUE)],
            levels = activities)
subject <- scan(file.path(root, "train", "subject_train.txt"),
                what = integer(), quiet = TRUE)

# ---- PCA on standardized training features (as in eda.Rmd) ----
pca <- prcomp(x, center = TRUE, scale. = TRUE)
var_exp <- pca$sdev^2 / sum(pca$sdev^2)
scores <- data.frame(PC1 = pca$x[, 1], PC2 = pca$x[, 2],
                     activity = y, subject = factor(subject))

# ---- (a) PC1 vs PC2, each panel highlights one activity over all windows ----
background <- scores[, c("PC1", "PC2")]
p_scatter <- ggplot(scores, aes(PC1, PC2)) +
  geom_point(data = background, colour = "grey88", size = 0.3) +
  geom_point(aes(colour = activity), size = 0.4, alpha = 0.6) +
  facet_wrap(~ activity, ncol = 2, dir = "v") +
  scale_colour_manual(values = activity_cols, guide = "none") +
  labs(title = "First two principal components",
       x = sprintf("PC1 (%.0f%% of variance)", 100 * var_exp[1]),
       y = sprintf("PC2 (%.0f%% of variance)", 100 * var_exp[2]))

# ---- (b) PC1 density per participant within each activity ----
p_subject <- ggplot(scores, aes(PC1, group = subject)) +
  geom_density(colour = "#257de0", linewidth = 0.3) +
  facet_wrap(~ activity, ncol = 2, dir = "v", scales = "free") +
  scale_x_continuous(breaks = scales::breaks_pretty(n = 3)) +
  labs(title = "PC1 by participant (one line each)",
       x = "PC1 score", y = NULL) +
  theme(axis.text.y = element_blank(), panel.grid.major.y = element_blank())

fig <- (p_scatter | p_subject) + plot_annotation(tag_levels = "a")

dir.create("results", showWarnings = FALSE)
ggsave(file.path("results", "eda_figure.png"), fig,
       width = 6.5, height = 4.6, dpi = 300, bg = "white")
