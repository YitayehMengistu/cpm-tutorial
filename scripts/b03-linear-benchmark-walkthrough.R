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

# Step 4. Predict glucose and an interval for a future observation
# Display fitted coefficients so the equation can be transcribed.
print(coef(model))
# The residual SD measures the remaining spread in glucose around the mean.
print(sigma(model))
# Request 95% prediction intervals for individual future measurements.
estimates <- predict(model, newdata = test, interval = "prediction", level = 0.95)
# Print five fitted means and their lower and upper bounds in mmol/L.
print(head(estimates, 5))

# Step 5. Check residuals and try a curved BMI term
# Plot residuals against the fitted means to inspect changes in spread.
plot(fitted(model), residuals(model), xlab = "Fitted glucose", ylab = "Residual")
# Add a horizontal line where the residual is zero.
abline(h = 0)
# Allow BMI to bend, using the three knots from A6.
spline_formula <- ogtt_2h ~ age + splines::ns(bmi, knots = 27, Boundary.knots = c(20, 38)) + fpg_booking
# Fit the same outcome on the same earlier records.
spline_model <- lm(spline_formula, data = train)
# Compare predictions from the spline on the later rows.
print(head(predict(spline_model, newdata = test)))
