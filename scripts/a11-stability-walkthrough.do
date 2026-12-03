* Run from the course folder containing _quarto.yml.

* Step 1. Load the teaching cohort
* Save any dataset open in Stata before replacing it with the teaching cohort.
import delimited using "data/cpm_pregnancy_cohort.csv", clear varnames(1) asdouble

* Step 2. Choose the outcome and predictors
* Use GDM status as the outcome. A value of 1 is an event and 0 is no event.
local outcome gdm
* Save the names of three measurements available at booking.
local predictors age bmi fpg_booking

* Count missing values across the outcome, inputs and booking year.
egen byte missing_count = rowmiss(`outcome' `predictors' booking_year)
* Keep rows where the required values are all available.
keep if missing_count == 0

* Step 3. Fit the model in the earlier years
* Fit a logistic model to bookings up to 2022.
logit `outcome' `predictors' if booking_year <= 2022

* Step 4. Define one example patient
* Use age 34 years for the example patient.
scalar patient_age = 34
* Use BMI 32 kg/m^2.
scalar patient_bmi = 32
* Use booking fasting glucose 4.9 mmol/L.
scalar patient_fpg = 4.9
* Multiply each predictor by its fitted coefficient and add the intercept.
scalar patient_lp = _b[_cons] + _b[age]*patient_age + _b[bmi]*patient_bmi + _b[fpg_booking]*patient_fpg
* Convert log-odds to a percentage risk on the original fit.
display "Original predicted risk (%): " 100 * invlogit(patient_lp)

* Step 5. Refit on bootstrap samples and compare the patient's risks
* Keep only development rows before sampling with replacement.
keep if booking_year <= 2022
* Fix the random draws for reproducibility.
set seed 2026
* Allocate a matrix with 50 rows and one column for the results.
matrix risk_draw = J(50, 1, .)
* Run 50 resamples for the walkthrough.
forvalues i = 1/50 {
    * Save the original development data before drawing a sample.
    preserve
    * Sample the same number of rows with replacement.
    quietly bsample
    * Fit the same logistic model on the resampled patients.
    quietly logit gdm age bmi fpg_booking
    * Form new log-odds for the unchanged patient using this fit.
    scalar draw_lp = _b[_cons] + _b[age]*patient_age + _b[bmi]*patient_bmi + _b[fpg_booking]*patient_fpg
    * Save the predicted probability from this repeat.
    matrix risk_draw[`i', 1] = invlogit(draw_lp)
    * Restore all development rows before the next sample.
    restore
}
* Put the saved predictions into a column to inspect their distribution.
svmat double risk_draw
* Report the central 95% range of the bootstrap predictions.
centile risk_draw1, centile(2.5 97.5)
* Mark predictions at or above the teaching threshold.
generate byte above_threshold = risk_draw1 >= .10 if !missing(risk_draw1)
* Read the proportion of refits making that decision.
summarize above_threshold
