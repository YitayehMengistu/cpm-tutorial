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

# Step 4. Measure apparent Brier score on the development rows
# Import NumPy to average squared prediction errors.
import numpy as np
# Apply the fitted model to the records it was trained on.
train_prediction = model.predict(train)
# Calculate apparent Brier score. It can look optimistic because these are training rows.
apparent = np.mean((train[outcome] - train_prediction) ** 2)
# Read the starting value before adjusting for overfitting.
print("Apparent Brier score:", apparent)

# Step 5. Resample patients, refit and estimate optimism
# Start with 50 refits for a quick run. Increase this to 500 for practice.
reps = 50
# Start with an empty list of differences in Brier score.
penalties = []
# Use a different reproducible seed each time.
for repeat in range(reps):
    # Draw the same number of records with replacement from development.
    sample = train.sample(n=len(train), replace=True, random_state=2026 + repeat)
    # Refit logistic regression on this bootstrap sample.
    refit = smf.logit(formula, data=sample).fit(disp=False)
    # Measure how well the refit predicts its own bootstrap sample.
    boot_error = np.mean((sample[outcome] - refit.predict(sample)) ** 2)
    # Measure the same refit on the original development records.
    original_error = np.mean((train[outcome] - refit.predict(train)) ** 2)
    # Record the increase in error when moving back to the original records.
    penalties.append(original_error - boot_error)
# Add the average increase to apparent error for optimism correction.
corrected = apparent + np.mean(penalties)
# Compare the starting and corrected values.
print("Optimism-corrected Brier score:", corrected)

# Step 6. Hold one hospital out of model fitting
# Choose the first available hospital label as a demonstration.
site = sorted(train["site"].unique())[0]
# Keep that hospital's rows for evaluation.
held_site = train.loc[train["site"] == site]
# Keep all other hospitals for fitting.
other_sites = train.loc[train["site"] != site]
# Learn the model from those other hospitals.
site_model = smf.logit(formula, data=other_sites).fit(disp=False)
# Predict and measure Brier score at the hospital that was left out.
print(site, np.mean((held_site[outcome] - site_model.predict(held_site)) ** 2))
