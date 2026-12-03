# Run from the course folder containing _quarto.yml.

# Step 1. Load the teaching cohort
# Store the CSV as a data frame called df. Each row is one pregnancy.
df <- read.csv("data/cpm_pregnancy_cohort.csv")

# Step 2. Choose the outcome and predictors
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

# Step 3. Fit the model in the earlier years
# Select early bookings as the development data.
train <- df[df$booking_year <= 2022, ]
# Reserve all 2023–2024 rows for evaluating the locked model.
test <- df[df$booking_year >= 2023, ]

# Fit ordinary least squares using only the development data.
model <- lm(formula, data = train)

# Step 4. Measure calibration, error and interval coverage
# Get individual prediction intervals for the held-out patients.
estimates <- predict(model, newdata = test, interval = "prediction", level = 0.95)
# Store the fitted mean for each patient.
test$predicted <- estimates[, "fit"]
# Read the recorded 2-hour glucose values for the same rows.
observed <- test[[outcome]]
# Subtract predicted from observed glucose to calculate signed errors.
error <- observed - test$predicted
# Report mean error, RMSE and MAE in mmol/L.
print(c(mean_error = mean(error), RMSE = sqrt(mean(error^2)), MAE = mean(abs(error))))
# Compare squared prediction error with squared error of the held-out mean.
r2 <- 1 - sum(error^2) / sum((observed - mean(observed))^2)
# Read the held-out coefficient of determination.
print(c(R_squared = r2))
# Regress observed glucose on predicted glucose to check calibration.
calibration <- lm(reformulate("predicted", response = outcome), data = test)
# Compare the estimated slope with the ideal value of one.
print(coef(calibration)["predicted"])
# Mark patients whose glucose measurements lie inside their 95% intervals.
covered <- observed >= estimates[, "lwr"] & observed <= estimates[, "upr"]
# Read the coverage percentage.
print(100 * mean(covered))

# Step 5. Turn glucose predictions into threshold-specific decisions
# Use the residual SD from the development fit.
residual_sd <- sigma(model)
# Set a 10% teaching threshold for the probability of exceeding the glucose limit.
threshold <- 0.10
# Choose two limits in mmol/L to demonstrate the calculation.
for (limit in c(8.5, 9.0)) {
  # Get the upper-tail probability using each patient's fitted mean.
  probability <- pnorm(limit, mean = test$predicted, sd = residual_sd, lower.tail = FALSE)
  # Record whether each patient actually reached that glucose limit.
  exceeded <- observed >= limit
  # Flag a decision to act when predicted probability reaches the threshold.
  act <- probability >= threshold
  # Weight false positive decisions according to the probability threshold.
  weight <- threshold / (1 - threshold)
  # Compute the model's net benefit on the evaluated patients.
  net_benefit <- mean(act & exceeded) - mean(act & !exceeded) * weight
  # Compute the comparison strategy of acting on everyone.
  all_benefit <- mean(exceeded) - (1 - mean(exceeded)) * weight
  # Report both values. Acting on no one gives zero.
  print(c(limit = limit, model = net_benefit, all = all_benefit, none = 0))
}
