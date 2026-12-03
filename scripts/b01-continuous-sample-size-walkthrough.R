# Run from the course folder containing _quarto.yml.

# Step 1. Enter the assumptions for continuous glucose
# Set the anticipated mean 2-hour glucose in mmol/L.
mean_glucose <- 6.22
# Set the anticipated outcome standard deviation in mmol/L.
sd_glucose <- 1.45
# Count all the proposed regression terms apart from the intercept.
parameters <- 14
# Set the anticipated fraction of outcome variance explained.
expected_r2 <- 0.25

# Step 2. Calculate the minimum and try a lower R²
# Run the criteria for a continuous outcome at two plausible R-squared values.
for (assumed_r2 in c(expected_r2, 0.20)) {
  # Request at least 0.90 shrinkage and an SD precision target of 1.10.
  minimum <- pmsampsize::pmsampsize(type = "c", rsquared = assumed_r2,
    parameters = parameters, intercept = mean_glucose, sd = sd_glucose,
    shrinkage = 0.90, mmoe = 1.10)
  # Read the sample size required to meet all the criteria.
  print(minimum)
}
