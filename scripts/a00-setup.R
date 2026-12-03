# Load and check the simulated teaching cohort. Run from the project folder.
# Input: data/cpm_pregnancy_cohort.csv.
# Outputs: outputs/a00-outcomes-r.csv, outputs/a00-variables-r.csv,
# and outputs/a00-session-r.txt.
# Tested with base R 4.5.0. Expected runtime: a few seconds.

# Step A0.1. Load the CSV and confirm that there is one row per simulated person.
cohort_file <- "data/cpm_pregnancy_cohort.csv"
if (!file.exists(cohort_file)) {
  stop("Open R in cpm-tutorial, the folder containing _quarto.yml.")
}

dir.create("outputs", showWarnings = FALSE)
d <- read.csv(cohort_file, stringsAsFactors = FALSE)
records <- nrow(d)
columns <- ncol(d)
if (records != 10000L || columns != 27L) {
  stop("Expected 10,000 rows and 27 columns. Check the input CSV.")
}
if (anyNA(d$id) || anyDuplicated(d$id) > 0L) {
  stop("Each row must have a different, non-missing id.")
}
cat(sprintf("Step A0.1 finished. Loaded %d rows and %d columns.\n", records, columns))

# Step A0.2. Count each outcome and use all records as the denominator.
expected <- c(gdm = 1658L, preeclampsia = 285L, gdm_adips2025 = 845L)
events <- integer(length(expected))
names(events) <- names(expected)
for (outcome in names(expected)) {
  # This check also catches missing outcome values.
  if (any(!d[[outcome]] %in% c(0L, 1L))) {
    stop(sprintf("%s must contain only 0 and 1.", outcome))
  }
  events[outcome] <- sum(d[[outcome]])
  if (events[outcome] != expected[outcome]) {
    stop(sprintf("%s: expected %d, found %d.", outcome, expected[outcome], events[outcome]))
  }
}

outcomes <- data.frame(
  outcome = names(events),
  records = records,
  events = unname(events),
  percent = 100 * unname(events) / records
)
write.csv(outcomes, "outputs/a00-outcomes-r.csv", row.names = FALSE)
print(outcomes, row.names = FALSE)
cat("Step A0.2 finished.\n")

# Step A0.3. Classify columns by storage type and count empty values.
numeric_column <- vapply(d, is.numeric, logical(1))
kind <- ifelse(numeric_column, "numeric", "text")
missing <- colSums(is.na(d))
variables <- data.frame(
  variable = names(d),
  kind = unname(kind),
  missing = unname(missing),
  percent_missing = 100 * unname(missing) / records
)
write.csv(variables, "outputs/a00-variables-r.csv", row.names = FALSE)
print(variables, row.names = FALSE)
cat("Step A0.3 finished.\n")

# Step A0.4. Keep a record of the versions that produced the tables.
versions <- capture.output(sessionInfo())
writeLines(versions, "outputs/a00-session-r.txt")
cat(versions, sep = "\n")
cat("Step A0.4 finished.\n")
