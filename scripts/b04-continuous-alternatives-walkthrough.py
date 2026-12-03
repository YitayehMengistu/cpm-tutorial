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

# Step 4. Tune a lasso in the development data
# Import the model and the tools for tuning and scaling.
from sklearn.linear_model import Lasso
# Cross-validation compares strengths of the lasso penalty.
from sklearn.model_selection import GridSearchCV
# A pipeline runs the same steps on every training fold.
from sklearn.pipeline import make_pipeline
# Scaling puts predictors on comparable scales within each fold.
from sklearn.preprocessing import StandardScaler
# Tell the pipeline to fit its own scaler before each lasso fit.
pipeline = make_pipeline(StandardScaler(), Lasso(max_iter=5000))
# Try four settings for the strength of regularisation.
settings = {"lasso__alpha": [0.001, 0.01, 0.1, 1.0]}
# Set up five-fold cross-validation within the development data.
lasso = GridSearchCV(pipeline, settings, scoring="neg_mean_squared_error", cv=5)
# Pick the penalty and refit on the complete development data.
lasso.fit(train[predictors], train[outcome])
# Inspect the chosen penalty setting.
print(lasso.best_params_)

# Step 5. Compare held-out RMSE
# Import NumPy for numerical operations.
import numpy as np
# Get the ordinary regression model's predictions for the later rows.
baseline = model.predict(test)
# Apply the tuned lasso to those same predictor values.
penalised = lasso.predict(test[predictors])
# Read the matching observed outcomes.
observed = test[outcome]
# Summarise mean squared prediction error on the RMSE scale.
print("Ordinary regression RMSE:", np.sqrt(np.mean((observed - baseline) ** 2)))
# Calculate the same metric for the lasso. Smaller values indicate lower error.
print("Lasso RMSE:", np.sqrt(np.mean((observed - penalised) ** 2)))
