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

# Step 4. Measure discrimination and calibration on held-out patients
# Import NumPy for numerical operations.
import numpy as np
# Import the metric that compares how the model ranks cases and non-cases.
from sklearn.metrics import roc_auc_score
# Predict each held-out patient's probability using the development fit.
test["risk"] = model.predict(test)
# Read the observed binary outcome for the same patients.
y = test[outcome]
# Keep the predicted probabilities in a short variable for the metrics.
risk = test["risk"]
# Inspect rank discrimination, with 0.5 as the chance reference.
print("AUROC:", roc_auc_score(y, risk))
# Calculate average squared error of the predicted probabilities.
print("Brier score:", np.mean((y - risk) ** 2))
# Compare the total observed event count with the expected count.
print("Observed/expected:", y.sum() / risk.sum())
# Obtain the model's log-odds before applying the logistic transformation.
test["lp"] = model.predict(test, which="linear")
# Fit an intercept and slope to the old linear predictor in the test data.
recalibration = smf.logit(f"{outcome} ~ lp", data=test).fit(disp=False)
# Report the calibration slope. Values below one indicate predictions that vary too much.
print("Calibration slope:", recalibration.params["lp"])
# Import the binomial family for a calibration model with slope fixed at one.
import statsmodels.api as sm
# Offset leaves the old prediction slope fixed and estimates a mean calibration adjustment.
calibration_in_large = smf.glm(f"{outcome} ~ 1", data=test,
                              family=sm.families.Binomial(), offset=test["lp"]).fit()
# Compare the calibration intercept with its reference value of zero.
print("Calibration intercept:", calibration_in_large.params["Intercept"])

# Step 5. Calculate net benefit at a teaching threshold
# Use a 10% predicted-risk threshold as a teaching input.
threshold = 0.10
# Flag patients who would receive the action under this rule.
act = risk >= threshold
# Count true positive decisions as a proportion of all evaluated patients.
tp = np.mean(act & (y == 1))
# Count false positive decisions on the same denominator.
fp = np.mean(act & (y == 0))
# Translate the threshold into the weight for a false positive decision.
weight = threshold / (1 - threshold)
# Subtract weighted false positives from the true-positive proportion.
print("Model net benefit:", tp - fp * weight)
# Print the net benefit for acting on everyone. Acting on no one gives zero.
print("Act on all:", y.mean() - (1 - y.mean()) * weight)

# Step 6. Plot observed against predicted risk
# Import the plotting functions.
import matplotlib.pyplot as plt
# Group held-out patients into ten bands ordered by predicted probability.
groups = pd.qcut(test["risk"], q=10, duplicates="drop")
# Calculate the observed and predicted mean risk in each band.
points = test.groupby(groups, observed=True)[[outcome, "risk"]].mean()
# Put mean predicted probability on x and the observed event proportion on y.
plt.scatter(points["risk"], points[outcome])
# Draw equal observed and predicted risk as a reference.
plt.plot([0, 1], [0, 1], color="grey")
# Label both axes so each point can be interpreted.
plt.xlabel("Mean predicted risk")
# Label the observed proportion axis.
plt.ylabel("Observed event proportion")
# View the grouped calibration plot.
plt.show()
