* Run from the course folder containing _quarto.yml.

* Step 1. Plan precision for the observed-to-expected ratio
* Enter a planned prevalence of 16.6% for GDM. Use .029 for a pre-eclampsia scenario.
scalar prevalence = .166
* Target a confidence-interval half-width of 0.20 on the log O/E scale.
scalar half_width = .20
* Calculate the binomial approximation for O/E precision alone.
scalar n_oe = ceil(1.96^2 * (1 - prevalence) / (prevalence * half_width^2))
* This is one requirement. A full design also plans slope, discrimination and utility.
display "N for O/E only: " n_oe

* Step 2. Load the teaching cohort
* Save any dataset open in Stata before replacing it with the teaching cohort.
import delimited using "data/cpm_pregnancy_cohort.csv", clear varnames(1) asdouble

* Step 3. Choose the outcome and predictors
* Use GDM status as the outcome. A value of 1 is an event and 0 is no event.
local outcome gdm
* Save the names of three measurements available at booking.
local predictors age bmi fpg_booking

* Count missing values across the outcome, inputs and booking year.
egen byte missing_count = rowmiss(`outcome' `predictors' booking_year)
* Keep rows where the required values are all available.
keep if missing_count == 0

* Step 4. Fit the model in the earlier years
* Fit a logistic model to bookings up to 2022.
logit `outcome' `predictors' if booking_year <= 2022

* Step 5. Generate the old model's predictions for 2023 and 2024
* Save the old model's log-odds for the held-out rows.
predict double lp if booking_year >= 2023, xb
* Save the corresponding probabilities before estimating updates.
predict double locked_risk if booking_year >= 2023, pr

* Step 6. Estimate updates in 2023 and compare predictions in 2024
* Estimate the intercept change on 2023, keeping the old log-odds slope fixed at one.
glm `outcome' if booking_year == 2023, family(binomial) link(logit) offset(lp)
* Apply the intercept change to the 2024 data.
predict double intercept_risk if booking_year == 2024, mu
* Re-estimate both intercept and slope from the 2023 outcomes and log-odds.
logit `outcome' lp if booking_year == 2023
* Apply the 2023 intercept and slope to the 2024 data.
predict double recalibrated_risk if booking_year == 2024, pr
* Compare mean observed and predicted risk on the final year.
summarize `outcome' locked_risk intercept_risk recalibrated_risk if booking_year == 2024
* Go through the three sets of probabilities one at a time.
foreach prediction in locked_risk intercept_risk recalibrated_risk {
    * Measure each version's squared error on the same untouched 2024 records.
    generate double brier_`prediction' = (`outcome' - `prediction')^2 if booking_year == 2024
}
* Read the mean squared errors for all versions.
summarize brier_locked_risk brier_intercept_risk brier_recalibrated_risk
