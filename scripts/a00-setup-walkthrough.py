# Run from the course folder containing _quarto.yml.

# Step 1. Load the teaching cohort
# Load pandas so Python can work with a table of patient records.
import pandas as pd
# Store the CSV as a data frame called df. Each row is one pregnancy.
df = pd.read_csv("data/cpm_pregnancy_cohort.csv")

# Step 2. Check the rows and the identifier
# Print the number of pregnancies and variables.
print(df.shape)
# Stop if a patient ID appears more than once.
assert df["id"].is_unique
# Show five pregnancies with their hospital, year and GDM outcome.
print(df[["id", "site", "booking_year", "gdm"]].head())

# Step 3. Count outcomes and missing values
# Read the three binary outcome columns. Each event is coded 1.
outcomes = ["gdm", "gdm_adips2025", "preeclampsia"]
# Sum the ones in each column to count the events.
print(df[outcomes].sum())
# Count missing BMI and booking fasting glucose values.
print(df[["bmi", "fpg_booking"]].isna().sum())
# Summarise 2-hour glucose in its original units.
print(df["ogtt_2h"].describe())

# Step 4. Record the software version
# Import the module that describes the running Python interpreter.
import sys
# Record the Python and pandas versions for your analysis notes.
print("Python", sys.version.split()[0], "pandas", pd.__version__)
