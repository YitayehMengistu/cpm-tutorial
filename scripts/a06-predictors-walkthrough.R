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

# Step 3. Compare linear BMI with a restricted cubic spline
# Restrict this modelling exercise to the development years.
train <- df[df$booking_year <= 2022, ]
# Fit a logistic model with one linear term for BMI.
linear <- glm(formula, data = train, family = binomial())
# Write a natural cubic spline with one interior knot and two boundary knots.
spline_formula <- gdm ~ age + splines::ns(bmi, knots = 27, Boundary.knots = c(20, 38)) + fpg_booking
# Fit the spline model on the same rows as the linear model.
spline <- glm(spline_formula, data = train, family = binomial())
# Compare how many predictor coefficients the two fits have.
print(c(linear = length(coef(linear)) - 1, spline = length(coef(spline)) - 1))

# Step 4. Inspect predictions at different BMI values
# Give three invented patients the same age and glucose but different BMIs.
profiles <- data.frame(age = 30, bmi = c(20, 27, 38), fpg_booking = 4.8)
# Apply the spline model to the example profiles.
profiles$risk <- predict(spline, newdata = profiles, type = "response")
# Print the BMI values and corresponding predicted probabilities.
print(profiles[c("bmi", "risk")])
