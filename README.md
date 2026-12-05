# Confidence-gated smartphone activity recognition for unseen participants**  
Di Wu · Biostat 625 Final Project

## Research question

How many smartphone sensor windows can a classifier recognize using only five principal components while keeping validation macro-F1 within **0.5 percentage points** of an always-on, 50-component specialist ensemble? How well does the selected rule perform on nine unseen participants?

The project uses **0.005 on the 0–1 macro-F1 scale** as a predefined tolerance for selecting a routing rule. The official test set provides an independent estimate of the performance difference and its uncertainty.

## Getting started

The project requires R 4.3 or later. Install the dependency in R or RStudio:

```r
install.packages("glmnet")
```

From the project directory, download the official dataset and run the experiment:

```bash
Rscript run.R --download
```

To use an existing dataset, point `--data` to the official ZIP archive or the extracted dataset directory:

```bash
Rscript run.R --data "path/to/UCI HAR Dataset" --out results
```

For comparable CPU timing across repeated runs on macOS or Linux, launch R with the thread limits supported by your numerical libraries:

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
VECLIB_MAXIMUM_THREADS=1 Rscript run.R --download
```

## Dataset

The [UCI Human Activity Recognition Using Smartphones dataset](https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones) provides 561 precomputed features per sensor window, an activity label, and a participant ID. The six activities are walking, walking upstairs, walking downstairs, sitting, standing, and lying down.

The project retains the official split. The training set contains **7,352 windows from 21 participants**. The test set contains **2,947 windows from nine different participants**.

## How the pipeline works

### 1. Load and check the official split (`data.R`)

The loader reads the feature matrix, activity labels, and participant IDs for each partition. It checks the expected window and participant counts and verifies that the training and test participant IDs are disjoint.

Windows from the same participant can share movement patterns. Keeping each participant in a single partition lets the test set measure performance on new people.

### 2. Build grouped validation folds and fit PCA (`models.R`)

The code assigns each training participant to exactly one validation fold and balances the total number of windows across folds. Within each fold, it estimates feature means and standard deviations from the fold's training windows, standardizes those windows, and fits PCA with `prcomp()`. It applies the same scaling parameters and PCA loadings to the held-out fold.

PCA learns its directions from the data. Fitting it inside each fold keeps the validation participants out of both preprocessing and classifier training. The 5-PC and 50-PC models share the same PCA basis, so the first five scores can be reused when a window is deferred.

### 3. Fit and tune the ridge classifiers (`models.R`)

The code uses `glmnet(alpha = 0)` to fit three model configurations.

| Configuration | How it works | What it tests |
|---|---|---|
| **5-PC multinomial logistic regression** | Predicts all six activities from the first five PCs. | How much the lightweight screener can recognize on its own. |
| **50-PC multinomial logistic regression** | Predicts all six activities with one model using the first 50 PCs. | How well a single multiclass classifier uses the richer representation. |
| **50-PC one-vs-rest ensemble** | Fits six binary models on all training windows, one per activity. The highest specialist score determines the prediction. | The performance and inference cost of always using the specialist stage. |

Each configuration selects its ridge penalty `lambda` using macro-F1 from out-of-fold predictions. Macro-F1 assigns equal weight to each activity. The six binary models share one `lambda`, which keeps the search small.

### 4. Choose when to defer a prediction (`evaluate.R`)

The code compares two signals from the 5-PC screener.

- **Maximum probability.** Accept the prediction when the highest predicted class probability meets the threshold.
- **Top-two margin.** Accept the prediction when the gap between the two highest class probabilities meets the threshold.

For each rule, the code builds candidate thresholds from quantiles of the out-of-fold confidence scores. It also evaluates both endpoints, accepting every window and deferring every window. Each candidate combines the screener's predictions for accepted windows with the specialists' predictions for deferred windows.

The code keeps candidates whose validation macro-F1 is at most **0.005 below** the always-on specialist ensemble. Among those candidates, it selects the one with the highest early-exit rate.

### 5. Refit and run inference on unseen participants (`run.R`)

The runner refits preprocessing and all classifiers on the full training partition using the selected penalties. It then applies the frozen routing rule and threshold to the official test set.

For each test window, the cascade standardizes the 561 features and computes five PC scores. If the screener's confidence meets the threshold, the cascade returns its prediction. Otherwise, it reuses the first five scores, computes the remaining 45, and runs all six specialists.

If the early-exit rate is `e`, the cascade computes an average of `5 + 45 * (1 - e)` PC scores and `6 * (1 - e)` specialist scores per window. These counts quantify how much work the router skips. The CPU benchmark measures how those savings affect inference time.

### 6. Evaluate routing and inspect errors (`evaluate.R`)

The test evaluation reports macro-F1, accuracy, and per-activity recall. It also includes a **matched-budget random routing** comparison. In each of 100 repetitions, random routing defers exactly as many test windows as confidence routing. Comparing the scores tests whether the confidence rule identifies windows that benefit from specialist inference.

The activity-level analysis reports which activities are deferred and compares the screener and specialist predictions on those same windows. It counts **corrected errors**, where the screener was wrong and the specialists were right, and **introduced errors**, where the screener was right and the specialists were wrong.

A paired bootstrap resamples the nine test participants, keeping all windows from each sampled participant together. It estimates an interval for the test macro-F1 difference between the cascade and the always-on specialists. With nine test participants, the interval describes uncertainty on this benchmark.

### 7. Benchmark CPU inference (`run.R`)

The runner extracts the fitted coefficients and uses matrix operations for prediction. Timing starts from the precomputed features and includes standardization, PCA projection, routing where applicable, and classification.

- **Batch size 1** uses the same 384 evenly spaced test windows for every model.
- **Batch size 256** processes the full test set in batches.

These settings show how the cascade behaves for individual windows and for groups of windows. The cascade still performs screening and routing, so a reduction in specialist calls can coexist with similar or higher latency.

## Output files

| File | Contents |
|---|---|
| `cv_routing.png`, `cv_routing.csv` | Validation macro-F1 across early-exit rates and routing thresholds. |
| `cv_participants.csv`, `cv_regularization.csv` | Participant assignments and validation results for the ridge penalties. |
| `test_metrics.csv` | Test macro-F1, accuracy, early-exit rate, average PC scores, and average specialist calls. |
| `test_per_activity.csv`, `confusion_*.csv` | Per-activity recall, deferrals, corrected errors, and introduced errors. |
| `test_predictions.csv`, `test_random_routing.csv` | Window-level predictions and routing scores, plus the matched-budget random routing results. |
| `test_timing.csv`, `summary.txt` | CPU timings, the selected rule, the participant bootstrap interval, and R session information. |

The main experiment fixes the screener at **5 PCs** and the specialist stage at **50 PCs**. A follow-up experiment can compare 10, 50, and 100 specialist PCs using participant-grouped validation, with the official test set reserved for final evaluation.
)---"
