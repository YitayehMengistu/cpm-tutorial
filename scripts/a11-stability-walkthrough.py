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
# Fit a logistic model using only the development data.
model = smf.logit(formula, data=train).fit(disp=False)

# Step 4. Define one example patient
# Create a table with one invented patient's booking measurements.
patient = pd.DataFrame({"age": [34], "bmi": [32], "fpg_booking": [4.9]})
# Predict the patient's GDM probability using the original model.
risk = model.predict(patient).iloc[0]
# Convert the probability to a percentage for the reader.
print(f"Original predicted risk: {100 * risk:.1f}%")

# Step 5. Refit on bootstrap samples and compare the patient's risks
# Import NumPy so we can describe the bootstrap distribution.
import numpy as np
# Keep a list of one prediction for each bootstrap refit.
risks = []
# Run 50 resamples for the walkthrough.
for repeat in range(50):
    # Sample the training rows with replacement and a reproducible seed.
    sample = train.sample(n=len(train), replace=True, random_state=2026 + repeat)
    # Fit the same logistic model on the resampled patients.
    refit = smf.logit(formula, data=sample).fit(disp=False)
    # Make a fresh prediction for the unchanged example patient.
    risks.append(refit.predict(patient).iloc[0])
# Convert the predictions to an array for the next two calculations.
risks = np.array(risks)
# Report the central 95% range of the bootstrap predictions.
print("Bootstrap risk percentiles:", np.quantile(risks, [0.025, 0.975]))
# Report how often the model crosses a teaching threshold of 10% risk.
print("Fraction at or above 10%:", np.mean(risks >= 0.10))
