"""Load and check the simulated teaching cohort. Run from the project folder.

Input: data/cpm_pregnancy_cohort.csv.
Outputs: outputs/a00-outcomes-python.csv, outputs/a00-variables-python.csv,
and outputs/a00-session-python.txt.
Tested with Python 3.12.16 and pandas 2.2.3. Expected runtime: a few seconds.
"""

from pathlib import Path
import sys

import pandas as pd


# Step A0.1. Load the CSV and confirm that there is one row per simulated person.
cohort_file = Path("data/cpm_pregnancy_cohort.csv")
if not cohort_file.is_file():
    raise FileNotFoundError(
        "Open a terminal in cpm-tutorial, the folder containing _quarto.yml."
    )

outputs = Path("outputs")
outputs.mkdir(exist_ok=True)
d = pd.read_csv(cohort_file)
records, columns = d.shape
if (records, columns) != (10_000, 27):
    raise ValueError("Expected 10,000 rows and 27 columns. Check the input CSV.")
if d["id"].isna().any() or not d["id"].is_unique:
    raise ValueError("Each row must have a different, non-missing id.")
print(f"Step A0.1 finished. Loaded {records:,} rows and {columns} columns.")

# Step A0.2. Count each outcome and use all records as the denominator.
expected = {"gdm": 1658, "preeclampsia": 285, "gdm_adips2025": 845}
outcome_rows = []
for outcome, expected_events in expected.items():
    # This check also catches missing outcome values.
    if not d[outcome].isin([0, 1]).all():
        raise ValueError(f"{outcome} must contain only 0 and 1.")
    events = int(d[outcome].sum())
    if events != expected_events:
        raise ValueError(f"{outcome}: expected {expected_events}, found {events}.")
    outcome_rows.append(
        {"outcome": outcome, "records": records, "events": events,
         "percent": 100 * events / records}
    )

outcomes = pd.DataFrame(outcome_rows)
outcomes.to_csv(outputs / "a00-outcomes-python.csv", index=False)
print(outcomes.to_string(index=False))
print("Step A0.2 finished.")

# Step A0.3. Classify columns by storage type and count empty values.
variable_rows = []
for variable in d.columns:
    kind = "numeric" if pd.api.types.is_numeric_dtype(d[variable]) else "text"
    missing = int(d[variable].isna().sum())
    variable_rows.append(
        {"variable": variable, "kind": kind, "missing": missing,
         "percent_missing": 100 * missing / records}
    )

variables = pd.DataFrame(variable_rows)
variables.to_csv(outputs / "a00-variables-python.csv", index=False)
print(variables.to_string(index=False))
print("Step A0.3 finished.")

# Step A0.4. Keep a record of the versions that produced the tables.
versions = f"Python {sys.version.split()[0]}\npandas {pd.__version__}\n"
(outputs / "a00-session-python.txt").write_text(versions, encoding="utf-8")
print(versions, end="")
print("Step A0.4 finished.")
