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

# Step 3. Inspect the distribution and check that values are positive
# Import plotting functions.
import matplotlib.pyplot as plt
# Read this outcome column without missing values since the previous step kept complete cases.
glucose = df[outcome]
# Summarise its spread, median and range in mmol/L.
print(glucose.describe())
# Report whether the distribution is asymmetric.
print("Skewness:", glucose.skew())
# Check the domain before taking a logarithm.
assert glucose.gt(0).all()
# Plot counts in 30 intervals of glucose.
plt.hist(glucose, bins=30)
# Label the horizontal scale with its measurement unit.
plt.xlabel("2-hour glucose (mmol/L)")
# Show the plot.
plt.show()

# Step 4. Fit on the log scale and back-transform the mean
# Import log and exponential operations.
import numpy as np
# Import the formula interface for linear regression.
import statsmodels.formula.api as smf
# Save the log of the observed 2-hour glucose as a separate column.
df["log_glucose"] = np.log(df[outcome])
# Use bookings through 2022 to learn the equation.
train = df.loc[df["booking_year"] <= 2022]
# Keep 2023–2024 separate for applying it.
test = df.loc[df["booking_year"] >= 2023].copy()
# Fit a linear model with log glucose as the response.
model = smf.ols("log_glucose ~ age + bmi + fpg_booking", data=train).fit()
# Average exponentiated training residuals to obtain Duan's smearing factor.
smear = np.exp(model.resid).mean()
# Exponentiate the predicted log values and adjust them to estimate the original-scale mean.
test["predicted_glucose"] = np.exp(model.predict(test)) * smear
# Show five predictions next to the observed 2-hour measurements.
print(test[["id", outcome, "predicted_glucose"]].head())
