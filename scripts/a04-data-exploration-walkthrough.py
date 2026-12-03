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

# Step 3. Check identifiers, ranges and missing values
# Verify that one identifier corresponds to one pregnancy.
assert df["id"].is_unique
# Show age, BMI and fasting glucose ranges, medians and quartiles.
print(df[predictors].describe())
# Count missing predictors and outcomes before removing any rows.
print(df[[outcome, *predictors]].isna().sum())
# Check that every recorded outcome is coded 0 or 1.
assert df[outcome].dropna().isin([0, 1]).all()

# Step 4. Compare the outcome across sites and years
# Group by hospital and calculate the number and proportion of GDM events.
by_site = df.groupby("site")[outcome].agg(n="count", events="sum", rate="mean")
# Print the hospital-level outcome table.
print(by_site)
# Show how the GDM proportion changes by booking year.
print(df.groupby("booking_year")[outcome].mean())
# Describe the predictors within each observed outcome group.
print(df.groupby(outcome)[predictors].median())
