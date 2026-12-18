# Confidence-gated smartphone activity recognition for unseen participants  
Di Wu and Clara Bowman · Biostat 625 Final Project

## Research question

How many smartphone sensor windows can a classifier recognize using only five principal components while keeping validation macro-F1 within **1 percentage point** of an always-on, 50-component specialist ensemble? How well does the selected rule perform on nine unseen participants?

The project uses **0.01 on the 0–1 macro-F1 scale** as a predefined tolerance for selecting a routing rule. The official test set provides an independent estimate of the performance difference and its uncertainty.

## Getting started

The project requires R 4.3 or later. Install the dependencies in R or RStudio:

```r
install.packages(c("glmnet", "ggplot2", "patchwork", "scales", "rmarkdown"))
```

The whole analysis is in `har_analysis.Rmd`: exploratory analysis, grouped validation, routing, test evaluation, bootstrap, and timing. From the project directory, knit it in RStudio or run:

```bash
Rscript -e 'rmarkdown::render("har_analysis.Rmd")'
```

If `data/UCI HAR Dataset` is missing, the notebook downloads the official dataset. Its settings are in the `params` block at the top of the file (`data_path`, `download`, `output_dir`, `max_f1_drop`, `seed`, `bootstrap`, `timing_repeats`). To change one without editing the file:

```bash
Rscript -e 'rmarkdown::render("har_analysis.Rmd", params = list(output_dir = "results"))'
```

The notebook limits BLAS and OpenMP to one thread so that CPU timings are comparable across runs.

The report figures and PDF are built from the saved outputs in `results/`:

- `eda_figure.R` creates `results/eda_figure.png` (report Figure 1). It needs the dataset in `data/`, so run the notebook first: `Rscript eda_figure.R`
- `report.Rmd` is the final report. Knitting it to PDF requires a LaTeX installation, for example `tinytex::install_tinytex()`.

## Dataset

The [UCI Human Activity Recognition Using Smartphones dataset](https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones) provides 561 precomputed features per sensor window, an activity label, and a participant ID. The six activities are walking, walking upstairs, walking downstairs, sitting, standing, and lying down.

The project retains the official split. The training set contains **7,352 windows from 21 participants**. The test set contains **2,947 windows from nine different participants**.

## How the pipeline works

Each step names the section of `har_analysis.Rmd` that implements it.

### 1. Load and check the official split (Data)

The loader reads the feature matrix, activity labels, and participant IDs for each partition. It checks the expected window and participant counts and verifies that the training and test participant IDs are disjoint.

Windows from the same participant can share movement patterns. Keeping each participant in a single partition lets the test set measure performance on new people.

### 2. Build grouped validation folds and fit PCA (Participant-grouped validation)

The code assigns each training participant to exactly one validation fold and balances the total number of windows across folds. Within each fold, it estimates feature means and standard deviations from the fold's training windows, standardizes those windows, and fits PCA with `prcomp()`. It applies the same scaling parameters and PCA loadings to the held-out fold.

PCA learns its directions from the data. Fitting it inside each fold keeps the validation participants out of both preprocessing and classifier training. The 5-PC and 50-PC models share the same PCA basis, so the first five scores can be reused when a window is deferred.

### 3. Fit and tune the ridge classifiers (Model and metric definitions; Participant-grouped validation)

The code uses `glmnet(alpha = 0)` to fit three model configurations.

| Configuration | How it works | What it tests |
|---|---|---|
| **5-PC multinomial logistic regression** | Predicts all six activities from the first five PCs. | How much the lightweight screener can recognize on its own. |
| **50-PC multinomial logistic regression** | Predicts all six activities with one model using the first 50 PCs. | How well a single multiclass classifier uses the richer representation. |
| **50-PC one-vs-rest ensemble** | Fits six binary models on all training windows, one per activity. The highest specialist score determines the prediction. | The performance and inference cost of always using the specialist stage. |

Each configuration selects its ridge penalty `lambda` using macro-F1 from out-of-fold predictions. Macro-F1 assigns equal weight to each activity. The six binary models share one `lambda`, which keeps the search small.

### 4. Choose when to defer a prediction (Routing rule selection)

The code compares two signals from the 5-PC screener.

- **Maximum probability.** Accept the prediction when the highest predicted class probability meets the threshold.
- **Top-two margin.** Accept the prediction when the gap between the two highest class probabilities meets the threshold.

For each rule, the code builds candidate thresholds from quantiles of the out-of-fold confidence scores. It also evaluates both endpoints, accepting every window and deferring every window. Each candidate combines the screener's predictions for accepted windows with the specialists' predictions for deferred windows.

The code keeps candidates whose validation macro-F1 is at most **0.01 below** the always-on specialist ensemble. Among those candidates, it selects the one with the highest early-exit rate.

### 5. Refit and run inference on unseen participants (Predictions on held-out participants)

The notebook refits preprocessing and all classifiers on the full training partition using the selected penalties. It then applies the frozen routing rule and threshold to the official test set.

For each test window, the cascade standardizes the 561 features and computes five PC scores. If the screener's confidence meets the threshold, the cascade returns its prediction. Otherwise, it reuses the first five scores, computes the remaining 45, and runs all six specialists.

If the early-exit rate is `e`, the cascade computes an average of `5 + 45 * (1 - e)` PC scores and `6 * (1 - e)` specialist scores per window. These counts quantify how much work the router skips. The CPU benchmark measures how those savings affect inference time.

### 6. Evaluate routing and inspect errors (Test metrics and activity errors; Participant bootstrap; Matched-budget random routing)

The test evaluation reports macro-F1, accuracy, and per-activity recall. It also includes a **matched-budget random routing** comparison. In each of 100 repetitions, random routing defers exactly as many test windows as confidence routing. Comparing the scores tests whether the confidence rule identifies windows that benefit from specialist inference.

The activity-level analysis reports which activities are deferred and compares the screener and specialist predictions on those same windows. It counts **corrected errors**, where the screener was wrong and the specialists were right, and **introduced errors**, where the screener was right and the specialists were wrong.

A paired bootstrap resamples the nine test participants, keeping all windows from each sampled participant together. It estimates an interval for the test macro-F1 difference between the cascade and the always-on specialists. With nine test participants, the interval describes uncertainty on this benchmark.

### 7. Benchmark CPU inference (Test metrics and activity errors; Matched-budget random routing and batch timing)

The notebook extracts the fitted coefficients and uses matrix operations for prediction. Timing starts from the precomputed features and includes standardization, PCA projection, routing where applicable, and classification.

- **Batch size 1** uses the same 384 evenly spaced test windows for every model.
- **Batch size 256** processes the full test set in batches.

These settings show how the cascade behaves for individual windows and for groups of windows. The cascade still performs screening and routing, so a reduction in specialist calls can coexist with similar or higher latency.

## Output files

`har_analysis.Rmd` writes these files to `output_dir`, which is `results_combined/` by default. The report reads a saved copy of the outputs from `results/`.

| File | Contents |
|---|---|
| `validation_curve.png`, `validation_curve.csv` | Validation macro-F1 across early-exit rates and routing thresholds. |
| `chosen_rule.csv`, `chosen_lambdas.csv` | The selected routing rule and threshold, and the selected ridge penalties. |
| `cv_participants.csv`, `cv_regularization.csv` | Participant fold assignments and validation results for the ridge penalties. |
| `test_metrics.csv` | Test macro-F1, accuracy, early-exit rate, average PC scores, average specialist calls, and median full-batch CPU time. |
| `activity_analysis.csv`, `confusion_*.csv` | Per-activity recall, deferrals, corrected errors, and introduced errors, plus a confusion matrix for each model. |
| `paired_bootstrap.csv` | Participant bootstrap intervals for the cascade's macro-F1 difference from OvR50 and LR50. |
| `test_predictions.csv`, `test_random_routing.csv` | Window-level predictions and routing scores, plus the matched-budget random routing results. |
| `test_timing.csv` | CPU timings for batch sizes 1 and 256. |
| `summary.txt`, `session_info.txt` | Selected rule, tolerance, penalties, test metrics, bootstrap and timing results, and R session information. |

`eda_figure.R` also writes `results/eda_figure.png`.

The main experiment fixes the screener at **5 PCs** and the specialist stage at **50 PCs**. A follow-up experiment can compare 10, 50, and 100 specialist PCs using participant-grouped validation, with the official test set reserved for final evaluation.
