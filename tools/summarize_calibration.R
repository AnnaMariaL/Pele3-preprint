#!/usr/bin/env Rscript
# -----------------------------------------------------------------------------
# summarize_calibration.R
#
# The full calibration results (10^7 parameter combinations per model, ~1.5 GB
# of parquet files) are too large for GitHub. This script reduces them to the
# small files that analysis/figures.Rmd needs:
#
#   results/calibration/<model>/calibration_top1000.tsv.gz
#       union of the 1,000 best parameter combinations for the hot and for the
#       cold regime (lowest sum_NRMSE_hot / sum_NRMSE_cold). Sufficient for
#       Fig. 5B, Table 2 and the Wilcoxon tests, which use the top 100.
#   results/calibration/FigS2_NRMSE_histogram.tsv
#       histogram counts of log10(NRMSE_sum) over all 10^7 combinations (Fig. S2)
#   results/calibration/FigS3_paramutation_binned.tsv
#       minimum NRMSE_sum per f_paramuts x alpha bin, paramutation model (Fig. S3)
#
# The full parquet files are only READ; nothing is changed.
#
# Usage (from the root of this repository):
#   Rscript tools/summarize_calibration.R /path/to/Pele3
# Requires the R packages arrow, dplyr, tidyr, ggplot2, purrr.
# -----------------------------------------------------------------------------
suppressPackageStartupMessages({
  library(arrow)
  library(dplyr)
  library(tidyr)
  library(ggplot2)
  library(purrr)
})

args <- commandArgs(trailingOnly = TRUE)
if (length(args) != 1) stop("Usage: Rscript tools/summarize_calibration.R /path/to/Pele3")
SRC <- args[1]

CALIBRATION_PATHS <- c(
  basic        = "results/calibration/default/genomeDK_20260525_090819/calibration_results.parquet",
  excision     = "results/calibration/excision/genomeDK_20260525_092304/calibration_results.parquet",
  paramutation = "results/calibration/paramutations/genomeDK_20260525_093918/calibration_results.parquet")

PARAMS <- c("trans_prob", "sel_alpha", "sel_beta", "p_in_PI", "p_te", "p_exc", "p_para")
STATS  <- c("sum_NRMSE_hot", "sum_NRMSE_cold")
TOP_N  <- 1000
OUT    <- "results/calibration"

# ---- Fig. S3 binning: identical to plot_min_deviation_heatmap() in the
#      original figures script (quantile bins, minimum NRMSE per bin) -------------
bin_min_deviation <- function(df, param1, param2, nbins) {
  stat_cols <- c(hot = "sum_NRMSE_hot", cold = "sum_NRMSE_cold")
  df_binned <- df %>%
    mutate(
      param1_bin = cut(.data[[param1]],
                        breaks = quantile(.data[[param1]], probs = seq(0, 1, length.out = nbins + 1), na.rm = TRUE),
                        include.lowest = TRUE),
      param2_bin = cut(.data[[param2]],
                        breaks = quantile(.data[[param2]], probs = seq(0, 1, length.out = nbins + 1), na.rm = TRUE),
                        include.lowest = TRUE)
    ) %>%
    group_by(param1_bin, param2_bin) %>%
    summarise(
      across(all_of(unname(stat_cols)), ~ min(.x, na.rm = TRUE), .names = "min_{.col}"),
      .groups = "drop"
    ) %>%
    pivot_longer(
      cols = starts_with("min_sum_NRMSE_"),
      names_to = "condition",
      names_prefix = "min_sum_NRMSE_",
      values_to = "min_stat"
    )
  df_binned %>%
    mutate(param1_bin_index = as.integer(param1_bin),
           param2_bin_index = as.integer(param2_bin),
           param1_bin = as.character(param1_bin),
           param2_bin = as.character(param2_bin))
}

dir.create(OUT, showWarnings = FALSE, recursive = TRUE)
nrmse_list <- list()

for (model in names(CALIBRATION_PATHS)) {
  path <- file.path(SRC, CALIBRATION_PATHS[[model]])
  message("Reading ", path)
  df <- read_parquet(path, col_select = any_of(c(PARAMS, STATS)))
  message("  ", format(nrow(df), big.mark = ","), " parameter combinations")

  # top-ranked combinations for both regimes
  top <- bind_rows(
    df %>% slice_min(sum_NRMSE_hot,  n = TOP_N),
    df %>% slice_min(sum_NRMSE_cold, n = TOP_N)
  ) %>% distinct()
  out_top <- file.path(OUT, model, "calibration_top1000.tsv.gz")
  dir.create(dirname(out_top), showWarnings = FALSE, recursive = TRUE)
  write.table(top, gzfile(out_top), sep = "\t", quote = FALSE, row.names = FALSE)
  message("  wrote ", out_top, " (", nrow(top), " rows)")

  if (model == "paramutation") {
    binned <- bin_min_deviation(df, "p_para", "sel_alpha", 25)
    write.table(binned, file.path(OUT, "FigS3_paramutation_binned.tsv"),
                sep = "\t", quote = FALSE, row.names = FALSE)
    message("  wrote Fig. S3 bins")
  }

  nrmse_list[[model]] <- df %>% select(all_of(STATS))
  rm(df); invisible(gc())
}

# ---- Fig. S2: same histogram as plot_NRMSE_range() in the original figures
#      script (100 bins over the log10 NRMSE range of all models and regimes;
#      ymin/ymax are the stacked bar limits drawn by geom_histogram) ----
message("Binning NRMSE distributions for Fig. S2")
df_long <- purrr::imap_dfr(nrmse_list, function(df, name) {
  df %>%
    pivot_longer(cols = c(sum_NRMSE_hot, sum_NRMSE_cold), names_to = "cage", values_to = "NRMSE") %>%
    mutate(cage = gsub("sum_NRMSE_", "", cage), dataset = name, NRMSE_plot = log10(NRMSE))
})
df_long$dataset <- factor(df_long$dataset, levels = names(nrmse_list))
g <- ggplot(df_long, aes(x = NRMSE_plot, col = cage)) +
  geom_histogram(bins = 100, fill = "transparent") +
  facet_wrap(~ dataset, nrow = 1)
b <- ggplot_build(g)
cage_levels <- levels(factor(df_long$cage))  # ggplot groups follow sorted factor levels
hist_df <- b$data[[1]] %>%
  left_join(b$layout$layout %>% select(PANEL, dataset), by = "PANEL") %>%
  transmute(dataset = as.character(dataset), cage = cage_levels[group], xmin, xmax, ymin, ymax, count)
write.table(hist_df, file.path(OUT, "FigS2_NRMSE_histogram.tsv"),
            sep = "\t", quote = FALSE, row.names = FALSE)
message("Done.")
