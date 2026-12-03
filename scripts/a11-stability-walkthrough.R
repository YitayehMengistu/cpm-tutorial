# Run from the course folder containing _quarto.yml.

# Step 1. Load the teaching cohort
# Store the CSV as a data frame called df. Each row is one pregnancy.
df <- read.csv("data/cpm_pregnancy_cohort.csv")

# Step 2. Choose the outcome and predictors
# Use GDM status as the outcome. A value of 1 is an event and 0 is no event.
outcome <- "gdm"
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
# Fit a logistic model using only the development data.
model <- glm(formula, data = train, family = binomial())

# Step 4. Define one example patient
# Create a table with one invented patient's booking measurements.
patient <- data.frame(age = 34, bmi = 32, fpg_booking = 4.9)
# Predict the patient's GDM probability using the original model.
risk <- predict(model, newdata = patient, type = "response")
# Convert the probability to a percentage for the reader.
print(100 * risk)

# Step 5. Refit on bootstrap samples and compare the patient's risks
# Fix the random draws for reproducibility.
set.seed(2026)
# Reserve one cell per bootstrap prediction.
risks <- numeric(50)
# Run 50 resamples for the walkthrough.
for (i in seq_along(risks)) {
  # Sample the training rows with replacement.
  index <- sample.int(nrow(train), replace = TRUE)
  # Fit the same logistic model on the resampled patients.
  refit <- glm(formula, data = train[index, ], family = binomial())
  # Make a fresh prediction for the unchanged example patient.
  risks[i] <- predict(refit, newdata = patient, type = "response")
}
# Report the central 95% range of the bootstrap predictions.
print(quantile(risks, c(0.025, 0.975)))
# Report how often the model crosses a teaching threshold of 10% risk.
print(mean(risks >= 0.10))
