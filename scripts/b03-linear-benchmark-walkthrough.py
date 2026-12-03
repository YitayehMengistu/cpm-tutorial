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

# Step 4. Predict glucose and an interval for a future observation
# Display fitted coefficients so the equation can be transcribed.
print(model.params)
# The residual SD measures the remaining spread in glucose around the mean.
print("Residual SD in mmol/L:", model.mse_resid**0.5)
# Compute fitted means and both kinds of intervals for later patients.
estimates = model.get_prediction(test).summary_frame(alpha=0.05)
# Select the mean and the two bounds of the individual prediction interval.
columns = ["mean", "obs_ci_lower", "obs_ci_upper"]
# Print five predictions in mmol/L.
print(estimates[columns].head())

# Step 5. Check residuals and try a curved BMI term
# Import a plotting tool to inspect the residual pattern.
import matplotlib.pyplot as plt
# Compare residual error and fitted mean in the development data.
plt.scatter(model.fittedvalues, model.resid, alpha=0.2)
# Draw a reference where the residual is zero.
plt.axhline(0, color="black")
# Label the two axes in mmol/L.
plt.xlabel("Fitted glucose (mmol/L)")
# Label the signed prediction errors.
plt.ylabel("Residual (mmol/L)")
# View the plot before fitting the curved alternative.
plt.show()
# Allow BMI to bend, using the three knots from A6.
spline_formula = "ogtt_2h ~ age + cr(bmi, knots=[27], lower_bound=20, upper_bound=38, constraints='center') + fpg_booking"
# Fit the same outcome on the same earlier records.
spline_model = smf.ols(spline_formula, data=train).fit()
# Compare predictions from the spline on the later rows.
print(spline_model.predict(test).head())
