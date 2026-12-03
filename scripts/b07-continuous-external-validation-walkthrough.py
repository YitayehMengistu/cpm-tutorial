# Run from the course folder containing _quarto.yml.

# Step 1. Plan the validation sample size
# Import rounding and chi-square tools for Archer's four equations.
from math import ceil, sqrt
# The variance precision calculation uses chi-square quantiles.
from scipy.stats import chi2
# Assume 30% of glucose variance is explained and calibration slope is 1.
r2 = 0.30
# Use an anticipated marginal glucose SD of 1.45 mmol/L.
outcome_sd = 1.45
# Target this R-squared precision (equation 7).
n_r2 = ceil(4 * r2 * (1 - r2)**2 / 0.0255**2)
# Target an approximate mean error half-width of 0.10 mmol/L (equation 10).
n_mean = ceil(outcome_sd**2 * (1 - r2) / (0.10 / 1.96)**2)
# Target an approximate slope half-width of 0.10 (equation 13).
n_slope = ceil((1 - r2) / (r2 * 0.051**2) + 1)
# Start at two residual degrees of freedom for the precision calculation.
df_residual = 2
# Increase the degrees of freedom until the required margin is met (equation 14).
while sqrt(max(chi2.ppf(0.975, df_residual) / df_residual, df_residual / chi2.ppf(0.025, df_residual))) > 1.10:
    # Try the next larger validation sample size.
    df_residual += 1
# Account for the intercept and slope when converting degrees of freedom to n.
n_variance = df_residual + 2
# Take the largest requirement so that all four criteria are met.
print("Minimum validation N:", max(n_r2, n_mean, n_slope, n_variance))

# Step 2. Load the teaching cohort
# Load pandas so Python can work with a table of patient records.
import pandas as pd
# Store the CSV as a data frame called df. Each row is one pregnancy.
df = pd.read_csv("data/cpm_pregnancy_cohort.csv")

# Step 3. Choose the outcome and predictors
# Use measured 2-hour glucose in mmol/L as the continuous outcome.
outcome = "ogtt_2h"
# Use three measurements available at booking as predictors.
predictors = ["age", "bmi", "fpg_booking"]

# Keep rows with the outcome, all three inputs and a known booking year.
df = df.dropna(subset=[outcome, *predictors, "booking_year"]).copy()
# Write the model formula as outcome ~ predictor + predictor + predictor.
formula = f"{outcome} ~ {' + '.join(predictors)}"

# Step 4. Fit the model in the earlier years
# Import the formula interface for fitting regression models.
import statsmodels.formula.api as smf
# Select early bookings as the development data.
train = df.loc[df["booking_year"] <= 2022].copy()
# Reserve all 2023–2024 rows for evaluating the locked model.
test = df.loc[df["booking_year"] >= 2023].copy()

# Fit ordinary least squares using only the development data.
model = smf.ols(formula, data=train).fit()

# Step 5. Use 2023 to update the mean, slope and residual spread
# Keep the mean predictions from the original model for the later patients.
test["locked"] = model.predict(test)
# Make the 2023 records the update sample.
update = test.loc[test["booking_year"] == 2023]
# Keep 2024 for the final comparison.
final = test.loc[test["booking_year"] == 2024].copy()
# Estimate a new intercept, slope and residual SD in the update sample only.
recalibrated = smf.ols(f"{outcome} ~ locked", data=update).fit()
# Compare the residual SD from the original fit with the one learned in 2023.
print("Residual SDs:", model.mse_resid**0.5, recalibrated.mse_resid**0.5)

# Step 6. Compare both versions on the reserved 2024 patients
# Import NumPy for the prediction error calculations.
import numpy as np
# Read the 2024 outcomes that will be used to evaluate both models.
observed = final[outcome]
# Get original-model intervals labelled with the matching 2024 row IDs.
original = model.get_prediction(final, row_labels=final.index).summary_frame(alpha=0.05)
# Get updated-model intervals labelled with the same 2024 row IDs.
revised = recalibrated.get_prediction(final, row_labels=final.index).summary_frame(alpha=0.05)
# Compare both sets of predictions against the same outcomes.
for label, results in [("Original", original), ("Updated", revised)]:
    # Report the root mean squared error.
    rmse = np.sqrt(np.mean((observed - results["mean"])**2))
    # Report coverage of the individual prediction intervals.
    coverage = observed.between(results["obs_ci_lower"], results["obs_ci_upper"]).mean()
    # Display both metrics for this version.
    print(label, "RMSE:", rmse, "coverage:", coverage)
