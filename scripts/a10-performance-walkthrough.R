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
# Reserve all 2023–2024 rows for evaluating the locked model.
test <- df[df$booking_year >= 2023, ]

# Fit a logistic model using only the development data.
model <- glm(formula, data = train, family = binomial())

# Step 4. Measure discrimination and calibration on held-out patients
# Predict each held-out patient's probability using the development fit.
test$risk <- predict(model, newdata = test, type = "response")
# Read the observed binary outcome for the same patients.
y <- test[[outcome]]
# Flag the patients who experienced the event.
events <- y == 1
# Count the cases and non-cases needed for the rank-based AUROC.
n_event <- sum(events)
# Count the patients available for comparison with cases.
n_nonevent <- sum(!events)
# Sum the ranks of the cases, averaging tied predicted values.
event_ranks <- sum(rank(test$risk)[events])
# Convert the rank sum to the fraction of concordant case/non-case pairs.
auc <- (event_ranks - n_event * (n_event + 1) / 2) / (n_event * n_nonevent)
# Report discrimination with 0.5 as the chance reference.
print(c(AUROC = auc))
# Calculate average squared error of the predicted probabilities.
print(c(Brier = mean((y - test$risk)^2)))
# Compare the total observed event count with the expected count.
print(c(observed_expected = sum(y) / sum(test$risk)))
# Obtain the model's log-odds before applying the logistic transformation.
test$lp <- predict(model, newdata = test, type = "link")
# Fit an intercept and slope to the old linear predictor in the test data.
recalibration <- glm(reformulate("lp", outcome), data = test, family = binomial())
# Report the calibration slope, with 1 as the reference value.
print(coef(recalibration)["lp"])
# Specify an offset model that keeps the old log-odds slope at one.
offset_formula <- as.formula(paste(outcome, "~ offset(lp)"))
# Estimate only the calibration intercept for the held-out records.
calibration_in_large <- glm(offset_formula, data = test, family = binomial())
# Compare the calibration intercept with its reference value of zero.
print(coef(calibration_in_large))

# Step 5. Calculate net benefit at a teaching threshold
# Use a 10% predicted-risk threshold as a teaching input.
threshold <- 0.10
# Flag patients who would receive the action under this rule.
act <- test$risk >= threshold
# Count true positive decisions as a proportion of all evaluated patients.
tp <- mean(act & y == 1)
# Count false positive decisions on the same denominator.
fp <- mean(act & y == 0)
# Translate the threshold into the weight for a false positive decision.
weight <- threshold / (1 - threshold)
# Compare this model with acting on everyone or no one.
print(c(model = tp - fp * weight, all = mean(y) - (1 - mean(y)) * weight, none = 0))

# Step 6. Plot observed against predicted risk
# Find risk cut-offs that put similar numbers of records in each band.
breaks <- unique(quantile(test$risk, probs = seq(0, 1, by = 0.1)))
# Assign each held-out patient to a risk band.
band <- cut(test$risk, breaks = breaks, include.lowest = TRUE)
# Average the predicted risks and observed outcomes within each band.
points <- aggregate(test[c("risk", outcome)], list(band = band), mean)
# Plot the observed proportion against mean predicted risk.
plot(points$risk, points[[outcome]], xlim = c(0, 1), ylim = c(0, 1),
  xlab = "Mean predicted risk", ylab = "Observed event proportion")
# Add the line of equal observed and predicted risk.
abline(0, 1, col = "grey")
