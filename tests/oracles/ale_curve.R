# Accumulated local effects with the author's own package ALEPlot (Apley; Apley and Zhu 2020
# https://doi.org/10.1111/rssb.12377, Eq. 15 and 16).
#
# The fitted models live in Python. Python therefore predicts every training row at every answer of a predictor
# beforehand (the answer curves). ALEPlot receives the observed answers of one predictor and a row number that
# it never varies. Its prediction function looks each requested row and answer up in the answer curves. ALEPlot's
# own code forms the bins, the differences, the accumulation and the centring. ALEPlot places its bin edges at
# quantiles of the answers. K equals the number of rows, so every given answer is an edge and the bins are the answers.
#
# Usage: Rscript ale_curve.R <input.json> <output.json>
# The input lists the predictors, each with its grid, the 0-based rows that answered it, their answers and the
# file of its answer curves (rows x grid, float64, row-major).
library(jsonlite)
library(ALEPlot)

arguments <- commandArgs(trailingOnly = TRUE)
spec <- fromJSON(arguments[1], simplifyVector = FALSE)
results <- lapply(spec$predictors, function(predictor) {
  grid <- unlist(predictor$grid)
  answers <- unlist(predictor$answers)
  rows <- length(answers)
  curves <- matrix(readBin(predictor$curves, "double", n = rows * length(grid), size = 8),
                   nrow = rows, ncol = length(grid), byrow = TRUE)
  X <- data.frame(answer = answers, row = seq_len(rows))
  lookup <- function(X.model, newdata) curves[cbind(newdata$row, match(newdata$answer, grid))]
  pdf(NULL)
  ale <- ALEPlot(X, NULL, lookup, J = 1, K = rows)
  invisible(dev.off())
  list(column = predictor$column, x = ale$x.values, f = ale$f.values)
})
write_json(list(predictors = results, aleplot_version = as.character(packageVersion("ALEPlot")),
                r_version = R.version.string), arguments[2], digits = NA, auto_unbox = TRUE)
