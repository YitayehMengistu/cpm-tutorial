"""External validation and updating for continuous outcomes.

Input: data/cpm_pregnancy_cohort.csv. Output: module tables in outputs/.
Python 3.12.16. Timing: seconds for tables, minutes for resampling or tuning.
Run from the Quarto project folder.
"""
from cpm_examples import main

if __name__ == "__main__":
    main("b07")
