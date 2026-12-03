# Run from the course folder containing _quarto.yml.

# Step 1. Plan the validation sample size
# Assume 30% of glucose variance is explained and calibration slope is 1.
r2 <- 0.30
# Use an anticipated marginal glucose SD of 1.45 mmol/L.
outcome_sd <- 1.45
# Target this R-squared precision (equation 7).
n_r2 <- ceiling(4 * r2 * (1 - r2)^2 / 0.0255^2)
# Target an approximate mean error half-width of 0.10 mmol/L (equation 10).
n_mean <- ceiling(outcome_sd^2 * (1 - r2) / (0.10 / 1.96)^2)
# Target an approximate slope half-width of 0.10 (equation 13).
n_slope <- ceiling((1 - r2) / (r2 * 0.051^2) + 1)
# Start at two residual degrees of freedom.
df_residual <- 2L
# Increase the degrees of freedom until the required margin is met (equation 14).
while (sqrt(max(qchisq(.975, df_residual) / df_residual, df_residual / qchisq(.025, df_residual))) > 1.10) {
  # Try the next larger validation sample size.
  df_residual <- df_residual + 1L
}
# Account for the intercept and slope when converting degrees of freedom to n.
n_variance <- df_residual + 2
# Take the largest requirement so that all four criteria are met.
print(c(minimum_validation_N = max(n_r2, n_mean, n_slope, n_variance)))

# Step 2. Load the teaching cohort
# Store the CSV as a data frame called df. Each row is one pregnancy.
df <- read.csv("data/cpm_pregnancy_cohort.csv")

# Step 3. Choose the outcome and predictors
# Use measured 2-hour glucose in mmol/L as the continuous outcome.
outcome <- "ogtt_2h"
# Use three measurements available at booking as predictors.
predictors <- c("age", "bmi", "fpg_booking")

# Identify the columns required for this complete-case example.
needed <- c(outcome, predictors, "booking_year")
# Keep only rows with complete values for those columns.
df <- df[complete.cases(df[needed]), ]
# Build the model formula from the outcome and predictor names.
formula <- reformulate(predictors, response = outcome)

# Step 4. Fit the model in the earlier years
# Select early bookings as the development data.
train <- df[df$booking_year <= 2022, ]
# Reserve all 2023–2024 rows for evaluating the locked model.
test <- df[df$booking_year >= 2023, ]

# Fit ordinary least squares using only the development data.
model <- lm(formula, data = train)

# Step 5. Use 2023 to update the mean, slope and residual spread
# Keep the mean predictions from the original model for the later patients.
test$locked <- predict(model, newdata = test)
# Make the 2023 records the update sample.
update <- test[test$booking_year == 2023, ]
# Keep 2024 for the final comparison.
final <- test[test$booking_year == 2024, ]
# Estimate a new intercept, slope and residual SD in the update sample only.
recalibrated <- lm(reformulate("locked", response = outcome), data = update)
# Compare the original residual SD with the one learned in 2023.
print(c(original_SD = sigma(model), updated_SD = sigma(recalibrated)))

# Step 6. Compare both versions on the reserved 2024 patients
# Read the 2024 outcomes that will be used to evaluate both models.
observed <- final[[outcome]]
# Predict the final-year means and intervals using the original fit.
original <- predict(model, newdata = final, interval = "prediction")
# Predict the final-year means and intervals using the 2023 update.
revised <- predict(recalibrated, newdata = final, interval = "prediction")
# Walk through the original and updated predictions.
for (results in list(original, revised)) {
  # Compute the root mean squared error on the original glucose scale.
  rmse <- sqrt(mean((observed - results[, "fit"])^2))
  # Check whether the individual intervals contain each patient's glucose.
  covered <- observed >= results[, "lwr"] & observed <= results[, "upr"]
  # Read the two metrics on the same held-out sample.
  print(c(RMSE = rmse, coverage = mean(covered)))
}
