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

# Step 3. Inspect the distribution and check that values are positive
# Read the outcome values from the complete records.
glucose <- df[[outcome]]
# Summarise the median, mean and range in mmol/L.
print(summary(glucose))
# Check the domain before taking a logarithm.
stopifnot(all(glucose > 0))
# Plot the glucose distribution in its original units.
hist(glucose, breaks = 30, xlab = "2-hour glucose (mmol/L)", main = "")

# Step 4. Fit on the log scale and back-transform the mean
# Save the log of the observed 2-hour glucose as a separate column.
df$log_glucose <- log(df[[outcome]])
# Use bookings through 2022 to learn the equation.
train <- df[df$booking_year <= 2022, ]
# Keep 2023–2024 separate for applying it.
test <- df[df$booking_year >= 2023, ]
# Fit a linear model with log glucose as the response.
model <- lm(log_glucose ~ age + bmi + fpg_booking, data = train)
# Average exponentiated training residuals to obtain Duan's smearing factor.
smear <- mean(exp(residuals(model)))
# Exponentiate the predictions and rescale to estimate the conditional mean.
test$predicted_glucose <- exp(predict(model, newdata = test)) * smear
# Show five predictions next to the observed 2-hour measurements.
print(head(test[c("id", outcome, "predicted_glucose")], 5))
