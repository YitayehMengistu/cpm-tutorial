# Run from the course folder containing _quarto.yml.

# Step 1. Plan precision for the observed-to-expected ratio
# Import rounding so we can calculate a whole number of participants.
from math import ceil
# Enter a planned prevalence of 16.6% for GDM. Use 0.029 for a pre-eclampsia scenario.
prevalence = 0.166
# Target a confidence-interval half-width of 0.20 on the log O/E scale.
half_width = 0.20
# Calculate the binomial approximation for O/E precision alone.
n_oe = ceil(1.96**2 * (1 - prevalence) / (prevalence * half_width**2))
# This is one requirement. A full design also plans slope, discrimination and utility.
print("N for O/E only:", n_oe)

# Step 2. Load the teaching cohort
# Load pandas so Python can work with a table of patient records.
import pandas as pd
# Store the CSV as a data frame called df. Each row is one pregnancy.
df = pd.read_csv("data/cpm_pregnancy_cohort.csv")

# Step 3. Choose the outcome and predictors
# Use GDM status as the outcome. A value of 1 is an event and 0 is no event.
outcome = "gdm"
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

# Fit a logistic model using only the development data.
model = smf.logit(formula, data=train).fit(disp=False)

# Step 5. Generate the old model's predictions for 2023 and 2024
# Predict the old model's log-odds once for all held-out rows.
test["lp"] = model.predict(test, which="linear")
# Save its predicted probabilities before updating anything.
test["locked_risk"] = model.predict(test)
# Use only 2023 records to estimate the update.
update = test.loc[test["booking_year"] == 2023].copy()
# Hold out all 2024 records for evaluation after updating.
final = test.loc[test["booking_year"] == 2024].copy()

# Step 6. Estimate updates in 2023 and compare predictions in 2024
# Import the binomial family for the intercept-only calibration model.
import statsmodels.api as sm
# Offset leaves the old slope at 1 and estimates one new intercept in 2023.
intercept_only = smf.glm(f"{outcome} ~ 1", data=update,
                         family=sm.families.Binomial(), offset=update["lp"]).fit()
# Apply that mean adjustment to the original 2024 log-odds.
final["intercept_risk"] = intercept_only.predict(final, offset=final["lp"])
# Estimate both a new intercept and a slope from the 2023 log-odds and outcomes.
revise = smf.logit(f"{outcome} ~ lp", data=update).fit(disp=False)
# Apply the 2023 intercept and slope to the 2024 predictions.
final["recalibrated_risk"] = revise.predict(final)
# Read the mean outcome and compare it with mean predicted risk.
print(final[[outcome, "locked_risk", "intercept_risk", "recalibrated_risk"]].mean())
# Compute Brier scores for all versions on the same 2024 rows.
for column in ["locked_risk", "intercept_risk", "recalibrated_risk"]:
    # Compare each probability with the recorded outcome.
    print(column, ((final[outcome] - final[column]) ** 2).mean())
