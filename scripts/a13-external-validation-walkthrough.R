# Run from the course folder containing _quarto.yml.

# Step 1. Plan precision for the observed-to-expected ratio
# Enter a planned prevalence of 16.6% for GDM. Use 0.029 for a pre-eclampsia scenario.
prevalence <- 0.166
# Target a confidence-interval half-width of 0.20 on the log O/E scale.
half_width <- 0.20
# Calculate the binomial approximation for O/E precision alone.
n_oe <- ceiling(1.96^2 * (1 - prevalence) / (prevalence * half_width^2))
# This is one requirement. A full design also plans slope, discrimination and utility.
print(c(n_for_oe_only = n_oe))

# Step 2. Load the teaching cohort
# Store the CSV as a data frame called df. Each row is one pregnancy.
df <- read.csv("data/cpm_pregnancy_cohort.csv")

# Step 3. Choose the outcome and predictors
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

# Step 4. Fit the model in the earlier years
# Select early bookings as the development data.
train <- df[df$booking_year <= 2022, ]
# Reserve all 2023–2024 rows for evaluating the locked model.
test <- df[df$booking_year >= 2023, ]

# Fit a logistic model using only the development data.
model <- glm(formula, data = train, family = binomial())

# Step 5. Generate the old model's predictions for 2023 and 2024
# Predict the old model's log-odds once for all held-out rows.
test$lp <- predict(model, newdata = test, type = "link")
# Save its predicted probabilities before updating anything.
test$locked_risk <- predict(model, newdata = test, type = "response")
# Use only 2023 records to estimate the update.
update <- test[test$booking_year == 2023, ]
# Hold out all 2024 records for evaluation after updating.
final <- test[test$booking_year == 2024, ]

# Step 6. Estimate updates in 2023 and compare predictions in 2024
# Offset leaves the old slope at 1 and estimates one new intercept in 2023.
offset_formula <- as.formula(paste(outcome, "~ offset(lp)"))
# Fit that mean-only adjustment to the update year.
intercept_only <- glm(offset_formula, data = update, family = binomial())
# Apply the fitted intercept change to the 2024 records.
final$intercept_risk <- predict(intercept_only, newdata = final, type = "response")
# Estimate both a new intercept and a slope in 2023.
revise <- glm(reformulate("lp", response = outcome), data = update, family = binomial())
# Apply the 2023 intercept and slope to the 2024 predictions.
final$recalibrated_risk <- predict(revise, newdata = final, type = "response")
# Select the columns for the three sets of predictions.
risks <- c("locked_risk", "intercept_risk", "recalibrated_risk")
# Compare observed and predicted risk in the final year.
print(colMeans(final[c(outcome, risks)]))
# Compare Brier scores for all versions on the same records.
print(colMeans((final[risks] - final[[outcome]])^2))
