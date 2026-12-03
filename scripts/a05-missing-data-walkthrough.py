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

# Step 3. Calculate replacements using the development years
# Retain records with an observed outcome, age and booking year for this example.
df = df.dropna(subset=[outcome, "age", "booking_year"])
# Put the earlier years in the training data.
train = df.loc[df["booking_year"] <= 2022].copy()
# Reserve later years for evaluation.
test = df.loc[df["booking_year"] >= 2023].copy()
# Name the measurements whose gaps we will fill.
to_fill = ["bmi", "fpg_booking"]
# Count missing measurements in the training data.
print(train[to_fill].isna().sum())
# Compute one replacement value per measurement using training rows only.
medians = train[to_fill].median()
# View the two values that a future prediction could use.
print(medians)

# Step 4. Fill the gaps and predict with the same rule
# Import the formula interface for logistic regression.
import statsmodels.formula.api as smf
# Fill missing training measurements with their own training medians.
train[to_fill] = train[to_fill].fillna(medians)
# Apply the already calculated medians to the held-out rows.
test[to_fill] = test[to_fill].fillna(medians)
# Confirm the two relevant columns are now complete in the held-out set.
print(test[to_fill].isna().sum())
# Build the formula using booking predictors as inputs.
formula = f"{outcome} ~ {' + '.join(predictors)}"
# Estimate coefficients using the imputed training rows.
model = smf.logit(formula, data=train).fit(disp=False)
# Predict the held-out probability of GDM for each record.
test["risk"] = model.predict(test)
# Inspect five individual predictions.
print(test[["id", outcome, "risk"]].head())

# Step 5. Try multiple imputation of BMI during development
# Import the chained-imputation tools and the binomial regression family.
from statsmodels.imputation.mice import MICE, MICEData
# Load the model class used by the imputation wrapper.
import statsmodels.api as sm
# Load NumPy to make the donor draws reproducible.
import numpy as np
# Set the seed before creating imputed datasets.
np.random.seed(2026)
# Start from unfilled training records. Here only BMI will be imputed.
mi_train = df.loc[df["booking_year"] <= 2022, [outcome, *predictors]]
# Select observed outcomes, age and fasting glucose as complete inputs to imputation.
mi_train = mi_train.dropna(subset=[outcome, "age", "fpg_booking"])
# Draw missing BMI values from five donors with similar predictions.
imputed = MICEData(mi_train, k_pmm=5)
# Fit the same logistic formula in each imputed development dataset.
analysis = MICE(formula, sm.GLM, imputed, init_kwds={"family": sm.families.Binomial()})
# Warm up the imputation chain, then fit and pool five completed analyses.
pooled = analysis.fit(n_burnin=5, n_imputations=5)
# Read pooled coefficients and their uncertainty on the log-odds scale.
print(pooled.summary())
