# Run from the course folder containing _quarto.yml.

# Step 1. Load the teaching cohort
# Load pandas so Python can work with a table of patient records.
import pandas as pd
# Store the CSV as a data frame called df. Each row is one pregnancy.
df = pd.read_csv("data/cpm_pregnancy_cohort.csv")

# Step 2. Choose the outcome and predictors
# Use GDM status as the outcome. A value of 1 is an event and 0 is no event.
outcome = "gdm"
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

# Fit a logistic model using only the development data.
model = smf.logit(formula, data=train).fit(disp=False)

# Step 4. Predict risk for the later years
# Apply the fitted coefficients to the held-out rows to get GDM probabilities.
test["risk"] = model.predict(test)
# Display five IDs with observed outcomes and predicted risks.
print(test[["id", outcome, "risk"]].head())
