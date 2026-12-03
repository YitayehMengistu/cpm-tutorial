# Run from the course folder containing _quarto.yml.

# Step 1. Load the teaching cohort
# Store the CSV as a data frame called df. Each row is one pregnancy.
df <- read.csv("data/cpm_pregnancy_cohort.csv")

# Step 2. Choose the outcome and predictors
# Use GDM status as the outcome. A value of 1 is an event and 0 is no event.
outcome <- "gdm"
# Use three measurements available at booking as predictors.
predictors <- c("age", "bmi", "fpg_booking")

# Step 3. Calculate replacements using the development years
# Retain records with an observed outcome, age and booking year for this example.
df <- df[complete.cases(df[c(outcome, "age", "booking_year")]), ]
# Put the earlier years in the training data.
train <- df[df$booking_year <= 2022, ]
# Reserve later years for evaluation.
test <- df[df$booking_year >= 2023, ]
# Name the measurements whose gaps we will fill.
to_fill <- c("bmi", "fpg_booking")
# Count missing measurements in the training data.
print(colSums(is.na(train[to_fill])))
# Compute one replacement value per measurement using training rows only.
medians <- vapply(train[to_fill], median, numeric(1), na.rm = TRUE)
# View the two values that a future prediction could use.
print(medians)

# Step 4. Fill the gaps and predict with the same rule
# Apply each training median to the corresponding column in both sets.
for (column in to_fill) {
  # Replace missing training measurements.
  train[[column]][is.na(train[[column]])] <- medians[[column]]
  # Replace missing held-out measurements with the same median.
  test[[column]][is.na(test[[column]])] <- medians[[column]]
}
# Confirm the relevant columns are now complete in the held-out set.
print(colSums(is.na(test[to_fill])))
# Build the formula using booking predictors as inputs.
formula <- reformulate(predictors, response = outcome)
# Estimate coefficients using the imputed training rows.
model <- glm(formula, data = train, family = binomial())
# Predict the held-out probability of GDM for each record.
test$risk <- predict(model, newdata = test, type = "response")
# Inspect five individual predictions.
print(head(test[c("id", outcome, "risk")], 5))

# Step 5. Try multiple imputation of BMI during development
# Start from unfilled training records and select the columns for this exercise.
mi_train <- df[df$booking_year <= 2022, c(outcome, predictors)]
# Require the outcome, age and fasting glucose to be observed.
mi_train <- mi_train[complete.cases(mi_train[c(outcome, "age", "fpg_booking")]), ]
# Tell mice to use predictive mean matching for BMI only.
imputed <- mice::mice(mi_train, method = c("", "", "pmm", ""),
                     m = 5, maxit = 5, seed = 2026, printFlag = FALSE)
# Fit the logistic model in each of the five completed development datasets.
fits <- with(imputed, glm(gdm ~ age + bmi + fpg_booking, family = binomial()))
# Pool coefficients and their uncertainty across imputations.
print(summary(mice::pool(fits)))
