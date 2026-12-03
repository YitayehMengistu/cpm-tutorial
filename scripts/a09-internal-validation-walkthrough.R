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

# Step 4. Measure apparent Brier score on the development rows
# Apply the fitted model to the records it was trained on.
train_prediction <- predict(model, newdata = train, type = "response")
# Calculate apparent Brier score. It can look optimistic because these are training rows.
apparent <- mean((train[[outcome]] - train_prediction)^2)
# Read the starting value before adjusting for overfitting.
print(apparent)

# Step 5. Resample patients, refit and estimate optimism
# Fix the seed so the row draws are reproducible.
set.seed(2026)
# Start with 50 refits for a quick run. Increase this to 500 for practice.
reps <- 50
# Reserve space for the change in Brier score from each refit.
penalties <- numeric(reps)
# Repeat the sample, refit and comparison for each cell in the vector.
for (i in seq_along(penalties)) {
  # Draw development rows with replacement.
  index <- sample.int(nrow(train), replace = TRUE)
  # Use the drawn rows as this repeat's training data.
  sample_rows <- train[index, ]
  # Refit logistic regression on the sample.
  refit <- glm(formula, data = sample_rows, family = binomial())
  # Predict in the bootstrap sample used for this fit.
  boot_prediction <- predict(refit, newdata = sample_rows, type = "response")
  # Predict the original development rows with the same fit.
  original_prediction <- predict(refit, newdata = train, type = "response")
  # Calculate this fit's error on its bootstrap sample.
  boot_error <- mean((sample_rows[[outcome]] - boot_prediction)^2)
  # Calculate this fit's error on the original records.
  original_error <- mean((train[[outcome]] - original_prediction)^2)
  # Save the increase in error from this repeat.
  penalties[i] <- original_error - boot_error
}
# Add the average increase to apparent error for optimism correction.
corrected <- apparent + mean(penalties)
# Compare the starting and corrected values.
print(c(apparent = apparent, corrected = corrected))

# Step 6. Hold one hospital out of model fitting
# Choose the first available hospital label as a demonstration.
site <- sort(unique(train$site))[1]
# Keep that hospital's rows for evaluation.
held_site <- train[train$site == site, ]
# Keep all other hospitals for fitting.
other_sites <- train[train$site != site, ]
# Learn the model from those other hospitals.
site_model <- glm(formula, data = other_sites, family = binomial())
# Apply it to the hospital that was left out.
site_prediction <- predict(site_model, newdata = held_site, type = "response")
# Report that hospital's Brier score.
print(mean((held_site[[outcome]] - site_prediction)^2))
