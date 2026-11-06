# The integrated calibration index and E90 with the authors' own code.
#
# Austin and Steyerberg 2019 https://doi.org/10.1002/sim.8281 give their R code in the appendix (p. 4065):
#   loess.calibrate <- loess(Y ~ P)
#   P.calibrate <- predict(loess.calibrate, newdata = P)
#   ICI <- mean(abs(P.calibrate - P))
#   E90 <- quantile(abs(P.calibrate - P), probs = 0.9)
# The function below runs exactly these lines. Everything else only reads the inputs and writes the outputs.
#
# Usage: Rscript calibration_ici.R <input.json> <output.json>
# The input names float64 files: the outcome (n), the predictions (repeats x n, row-major) and optionally the
# patient positions of each resample (resamples x n, 0-based, row-major). Without positions the output holds one
# ICI and E90 per repeat. With positions it holds one per resample and repeat.
library(jsonlite)

calibration_errors <- function(Y, P) {
  # Austin and Steyerberg's appendix code, unchanged except for returning the two numbers. Predictions with too
  # few distinct values leave loess no curve to smooth, so the measure is undefined there and returns NA; the
  # output counts these sets.
  tryCatch({
    loess.calibrate <- loess(Y ~ P)
    P.calibrate <- predict(loess.calibrate, newdata = P)
    if (any(!is.finite(P.calibrate))) stop("loess gave no curve")
    c(ICI = mean(abs(P.calibrate - P)), E90 = unname(quantile(abs(P.calibrate - P), probs = 0.9)))
  }, error = function(e) c(ICI = NA_real_, E90 = NA_real_))
}

arguments <- commandArgs(trailingOnly = TRUE)
spec <- fromJSON(arguments[1])
read_matrix <- function(path, rows, cols) {
  matrix(readBin(path, "double", n = rows * cols, size = 8), nrow = rows, ncol = cols, byrow = TRUE)
}
n <- spec$patients
outcome <- readBin(spec$outcome, "double", n = n, size = 8)
predictions <- read_matrix(spec$predictions, spec$repeats, n)
if (is.null(spec$positions)) {
  sets <- lapply(seq_len(spec$repeats), function(r) calibration_errors(outcome, predictions[r, ]))
} else {
  positions <- read_matrix(spec$positions, spec$resamples, n) + 1
  sets <- list()
  for (s in seq_len(spec$resamples)) {
    rows <- positions[s, ]
    for (r in seq_len(spec$repeats)) sets[[length(sets) + 1]] <- calibration_errors(outcome[rows], predictions[r, rows])
  }
}
errors <- do.call(rbind, sets)
write_json(list(ici = errors[, "ICI"], e90 = errors[, "E90"], undefined = sum(is.na(errors[, "ICI"])),
                r_version = R.version.string), arguments[2], digits = NA, na = "null")
