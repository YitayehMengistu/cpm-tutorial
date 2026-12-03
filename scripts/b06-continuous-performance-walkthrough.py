# Run from the course folder containing _quarto.yml.

# Step 1. Load the teaching cohort
# Load pandas so Python can work with a table of patient records.
import pandas as pd
# Store the CSV as a data frame called df. Each row is one pregnancy.
df = pd.read_csv("data/cpm_pregnancy_cohort.csv")

# Step 2. Choose the outcome and predictors
# Use measured 2-hour glucose in mmol/L as the continuous outcome.
outcome = "ogtt_2h"
# Use three measurements available at booking as predictors.
predictors = ["age", "bmi", "fpg_booking"]

# Keep rows with the outcome, all three inputs and a known booking year.
df = df.dropna(subset=[outcome, *predictors, "booking_year"]).copy()
# Write the model formula as outcome ~ predictor + predictor + predictor.
formula = f"{outcome} ~ {' + '.join(predictors)}"

# Step 3. Fit the model in the earlier years
# Import the formula interface for fitting regression models.
import statsmodels.formula.api as smf
# Select early bookings as the development data.
train = df.loc[df["booking_year"] <= 2022].copy()
# Reserve all 2023–2024 rows for evaluating the locked model.
test = df.loc[df["booking_year"] >= 2023].copy()

# Fit ordinary least squares using only the development data.
model = smf.ols(formula, data=train).fit()

# Step 4. Measure calibration, error and interval coverage
# Import numerical functions for the error summaries.
import numpy as np
# Import R-squared to compare squared error with predicting the held-out mean.
from sklearn.metrics import r2_score
# Predict from the locked model and keep the held-out row labels for matching.
estimates = model.get_prediction(test, row_labels=test.index).summary_frame(alpha=0.05)
# Store the fitted mean for each patient.
test["predicted"] = estimates["mean"]
# Read the recorded 2-hour glucose values for the same rows.
observed = test[outcome]
# Subtract predicted from observed glucose to calculate signed errors.
error = observed - test["predicted"]
# Summarise the mean error, where zero is the calibration reference.
print("Mean error:", error.mean())
# Convert the average squared error back to mmol/L.
print("RMSE:", np.sqrt(np.mean(error**2)))
# Summarise the typical absolute error without squaring it.
print("MAE:", np.mean(np.abs(error)))
# Measure R-squared in the later records.
print("R²:", r2_score(observed, test["predicted"]))
# Check the slope when observed glucose is regressed on predicted glucose.
calibration = smf.ols(f"{outcome} ~ predicted", data=test).fit()
# Compare the slope with the ideal value of one.
print("Calibration slope:", calibration.params["predicted"])
# Give every patient a True/False indicator of whether the interval contains their outcome.
covered = observed.between(estimates["obs_ci_lower"], estimates["obs_ci_upper"])
# Read the percentage of patients inside their nominal 95% interval.
print("Coverage (%):", 100 * covered.mean())

# Step 5. Turn glucose predictions into threshold-specific decisions
# Import the normal distribution to calculate right-tail probabilities.
from scipy.stats import norm
# Use the residual SD from the development fit.
residual_sd = np.sqrt(model.mse_resid)
# Set a 10% teaching threshold for the probability of exceeding the glucose limit.
threshold = 0.10
# Choose two limits in mmol/L to demonstrate the calculation.
for limit in [8.5, 9.0]:
    # Get the probability of an individual outcome at or above this limit.
    probability = norm.sf(limit, loc=test["predicted"], scale=residual_sd)
    # Record whether each patient actually reached that glucose limit.
    exceeded = observed >= limit
    # Flag a decision to act when predicted probability reaches the threshold.
    act = probability >= threshold
    # Compare true and false positive decisions on the same denominator.
    net_benefit = np.mean(act & exceeded) - np.mean(act & ~exceeded) * threshold / (1 - threshold)
    # Calculate the comparison strategy of acting on everyone.
    all_benefit = exceeded.mean() - (1 - exceeded.mean()) * threshold / (1 - threshold)
    # Report both values. Acting on no one gives zero.
    print(limit, "model:", net_benefit, "act on all:", all_benefit)
