# Usage: Rscript run.R --download
script <- grep("^--file=", commandArgs(trailingOnly = FALSE), value = TRUE)
root <- dirname(normalizePath(sub("^--file=", "", script[[1L]]), mustWork = TRUE))
for (file in c("data.R", "models.R", "evaluate.R")) source(file.path(root, file))

parse_options <- function(args) {
  options <- list(data = file.path(root, "data", "uci_har.zip"),
                  out = file.path(root, "results"), download = FALSE,
                  max_f1_drop = 0.005, seed = 42L, bootstrap = 2000L, timing_repeats = 7L)
  if ("--help" %in% args) {
    cat(paste(
      "Rscript run.R [--download] [--data PATH] [--out PATH]",
      "             [--max-f1-drop 0.005] [--seed 42]",
      "             [--bootstrap 2000] [--timing-repeats 7]\n", sep = "\n"
    ))
    quit(save = "no")
  }
  i <- 1L
  while (i <= length(args)) {
    flag <- args[i]
    key <- gsub("-", "_", sub("^--", "", flag))
    if (!startsWith(flag, "--") || !key %in% names(options)) stop("Unknown argument: ", flag)
    if (key == "download") {
      options$download <- TRUE
      i <- i + 1L
    } else {
      if (i == length(args) || startsWith(args[i + 1L], "--")) stop("Missing value for ", flag)
      value <- args[i + 1L]
      options[[key]] <- if (key %in% c("data", "out")) value else suppressWarnings(as.numeric(value))
      i <- i + 2L
    }
  }
  if (!is.finite(options$max_f1_drop) || options$max_f1_drop < 0 || options$max_f1_drop > 1) {
    stop("--max-f1-drop must be between 0 and 1.")
  }
  for (key in c("seed", "bootstrap", "timing_repeats")) {
    value <- options[[key]]
    minimum <- if (key == "seed") 0 else 1
    if (!is.finite(value) || value < minimum || value > .Machine$integer.max || value != floor(value)) {
      stop(key, " must be an integer greater than or equal to ", minimum, ".")
    }
    options[[key]] <- as.integer(value)
  }
  options
}

main <- function(options) {
  if (!requireNamespace("glmnet", quietly = TRUE)) {
    stop('Install the required package with install.packages("glmnet").')
  }
  if (options$download && !file.exists(options$data)) download_uci(options$data)
  dataset <- load_uci(options$data)
  dir.create(options$out, recursive = TRUE, showWarnings = FALSE)
  output <- function(name) file.path(options$out, name)
  write_csv <- function(data, name) utils::write.csv(data, output(name), row.names = FALSE)

  cv <- grouped_predictions(dataset$train)
  tuning <- choose_router(dataset$train$y, cv$oof, options$max_f1_drop)
  folds <- unique(data.frame(participant = dataset$train$subjects, fold = cv$folds))
  write_csv(folds[order(folds$participant), ], "cv_participants.csv")
  write_csv(cv$tuning, "cv_regularization.csv")
  write_csv(tuning$curve, "cv_routing.csv")
  plot_tradeoff(tuning, output("cv_routing.png"))

  models <- fit_final(dataset$train, cv$lambdas)
  test <- dataset$test
  predictors <- setNames(lapply(MODEL_NAMES, function(name) {
    force(name)
    function(x) predict_baseline(models, x, name)
  }), MODEL_NAMES)
  predictions <- lapply(predictors, function(predict) predict(test$x))
  cascade <- predict_cascade(models, test$x, tuning$router)
  expected <- ifelse(cascade$deferred, predictions$ovr_50pc, predictions$screen_5pc)
  stopifnot(all(cascade$prediction == expected))
  predictions$cascade <- cascade$prediction
  predictors$cascade <- function(x) predict_cascade(models, x, tuning$router)$prediction

  metrics <- test_metrics(test$y, predictions, cascade$deferred)
  write_csv(metrics, "test_metrics.csv")
  write_csv(activity_metrics(test$y, predictions, cascade$deferred), "test_per_activity.csv")
  write_csv(
    data.frame(participant = test$subjects, true_label = test$y,
               deferred = cascade$deferred, routing_score = cascade$scores, predictions),
    "test_predictions.csv"
  )
  for (name in names(predictions)) {
    counts <- as.data.frame(confusion(test$y, predictions[[name]]))
    names(counts) <- ACTIVITIES
    write_csv(data.frame(true_activity = ACTIVITIES, counts, check.names = FALSE),
              paste0("confusion_", name, ".csv"))
  }

  random <- random_routing(test$y, predictions$screen_5pc, predictions$ovr_50pc,
                           sum(cascade$deferred), options$seed)
  write_csv(random, "test_random_routing.csv")
  interval <- paired_subject_interval(test$y, test$subjects, cascade$prediction, predictions$ovr_50pc,
                                      options$bootstrap, options$seed)
  write_csv(benchmark(test$x, predictors, options$timing_repeats), "test_timing.csv")

  capture.output(
    {
      cat("Selected ridge penalties\n")
      print(cv$lambdas)
      cat("\nFrozen routing rule\n")
      print(tuning$best, row.names = FALSE)
      cat("\nValidation maximum F1 drop:", options$max_f1_drop)
      cat("\nValidation always-on specialist macro-F1:", tuning$specialist_f1)
      cat("\nValidation macro-F1 target:", tuning$target)
      cat("\n\nTest cascade minus always-on specialist macro-F1\n")
      print(interval)
      cat("\nTest random-routing mean macro-F1:", mean(random$macro_f1))
      cat("\nRandom-routing 5th and 95th percentiles:\n")
      print(stats::quantile(random$macro_f1, c(0.05, 0.95)))
      cat("\nSeed:", options$seed, "\n")
      cat("\nRequested thread environment\n")
      print(Sys.getenv(c("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
                         "VECLIB_MAXIMUM_THREADS"), unset = "<default>"))
      print(utils::sessionInfo())
    },
    file = output("summary.txt")
  )
  print(metrics, row.names = FALSE)
  cat("Results saved to", normalizePath(options$out), "\n")
}

main(parse_options(commandArgs(trailingOnly = TRUE)))
