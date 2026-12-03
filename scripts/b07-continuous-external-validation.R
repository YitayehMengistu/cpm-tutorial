# External validation and updating for continuous outcomes
# Input: data/cpm_pregnancy_cohort.csv. Output: module tables in outputs/.
# R 4.5.0 for the core worked examples. Run from the Quarto project folder.
# Timing: seconds for tables, several minutes for resampling or tuning.
source("scripts/cpm-course.R")
arguments <- commandArgs(trailingOnly = TRUE)
outcome <- if (length(arguments) >= 1L) arguments[1] else NULL
repetitions <- if (length(arguments) >= 2L) as.integer(arguments[2]) else 500L
course_run("b07", outcome = outcome, reps = repetitions)
