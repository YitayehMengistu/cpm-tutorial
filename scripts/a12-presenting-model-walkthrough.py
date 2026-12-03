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

# Step 4. Read the coefficients and calculate the linear predictor
# Read the fitted intercept and slopes by their column names.
beta = model.params
# Print all the terms needed to reproduce a prediction.
print(beta)
# Define the patient's age, BMI and fasting glucose at booking.
patient = pd.DataFrame({"age": [34], "bmi": [32], "fpg_booking": [4.9]})
# Start the linear predictor at the fitted intercept.
lp = beta["Intercept"]
# Add each predictor multiplied by its own coefficient.
for name in predictors:
    # Read the patient's value for this predictor from row zero.
    lp = lp + beta[name] * patient.loc[0, name]
# Print the result on the log-odds scale.
print("Linear predictor:", lp)

# Step 5. Turn log-odds into a probability
# Import the exponential function.
from math import exp
# Apply the inverse logistic transformation to obtain a probability.
risk = 1 / (1 + exp(-lp))
# Confirm that the calculation matches the software's predict method.
assert abs(risk - model.predict(patient).iloc[0]) < 1e-10
# Report the predicted GDM risk as a percentage.
print(f"Predicted risk: {100 * risk:.1f}%")
