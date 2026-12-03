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

# Step 3. Compare linear BMI with a restricted cubic spline
# Import the regression formula interface.
import statsmodels.formula.api as smf
# Restrict this modelling exercise to the development years.
train = df.loc[df["booking_year"] <= 2022].copy()
# Fit a logistic model with one linear term for BMI.
linear = smf.logit(formula, data=train).fit(disp=False)
# Write a natural cubic spline with one interior knot and two boundary knots.
spline_formula = "gdm ~ age + cr(bmi, knots=[27], lower_bound=20, upper_bound=38, constraints='center') + fpg_booking"
# Fit the spline model on the same rows as the linear model.
spline = smf.logit(spline_formula, data=train).fit(disp=False)
# Compare how many predictor coefficients the two fits have.
print("Parameters excluding intercept:", len(linear.params) - 1, len(spline.params) - 1)

# Step 4. Inspect predictions at different BMI values
# Give three invented patients the same age and glucose but different BMIs.
profiles = pd.DataFrame({"age": [30, 30, 30], "bmi": [20, 27, 38], "fpg_booking": [4.8, 4.8, 4.8]})
# Apply the spline model to the example profiles.
profiles["risk"] = spline.predict(profiles)
# Print the BMI values and corresponding predicted probabilities.
print(profiles[["bmi", "risk"]])
