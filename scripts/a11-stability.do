* Stability and uncertainty
* Input: data/cpm_pregnancy_cohort.csv. Output: module tables in outputs/.
* Run from the Quarto project folder. Stata 18/19 with course Python.
* Timing: seconds for tables, several minutes for resampling or tuning.
args outcome reps
do "scripts/cpm-course.do" "a11" "`outcome'" "`reps'"
