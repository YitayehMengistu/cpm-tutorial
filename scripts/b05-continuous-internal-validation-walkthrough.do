* Run from the course folder containing _quarto.yml.

* Step 1. Load the teaching cohort
* Save any dataset open in Stata before replacing it with the teaching cohort.
import delimited using "data/cpm_pregnancy_cohort.csv", clear varnames(1) asdouble

* Step 2. Choose the outcome and predictors
* Use measured 2-hour glucose in mmol/L as the continuous outcome.
local outcome ogtt_2h
* Save the names of three measurements available at booking.
local predictors age bmi fpg_booking

* Count missing values across the outcome, inputs and booking year.
egen byte missing_count = rowmiss(`outcome' `predictors' booking_year)
* Keep rows where the required values are all available.
keep if missing_count == 0

* Step 3. Fit the model in the earlier years
* Fit ordinary least squares to bookings up to 2022.
regress `outcome' `predictors' if booking_year <= 2022

* Step 4. Measure apparent RMSE on the development rows
* Retain the original development data for the bootstrap exercise.
keep if booking_year <= 2022
* Apply the fitted model to the records it was trained on.
quietly predict double train_prediction, xb
* Square the apparent prediction errors.
generate double apparent_loss = (`outcome' - train_prediction)^2
* Read the average apparent squared error.
quietly summarize apparent_loss, meanonly
* Store apparent RMSE before later commands change the returned mean.
scalar apparent = sqrt(r(mean))

* Step 5. Resample patients, refit and estimate optimism
* Fix the seed so the row draws are reproducible.
set seed 2026
* Start with 50 refits for a quick run. Change this to 500 for practice.
local reps 50
* Accumulate the error differences over repeats.
scalar total_penalty = 0
* Repeat the sample, refit and comparison the chosen number of times.
forvalues i = 1/`reps' {
    * Keep a copy of the original rows for this repeat.
    preserve
    * Draw development rows with replacement.
    quietly bsample
    * Fit ordinary least squares within this resample.
    quietly regress `outcome' `predictors'
    * Apply the refit to the bootstrap sample.
    quietly predict double boot_prediction, xb
    * Square the resample's prediction errors.
    quietly generate double boot_loss = (`outcome' - boot_prediction)^2
    * Read the average squared error within the resample.
    quietly summarize boot_loss, meanonly
    * Store the resample RMSE.
    scalar boot_error = sqrt(r(mean))
    * Restore the original records and keep the fitted coefficients.
    restore
    * Apply the same fitted coefficients to the original rows.
    quietly predict double original_prediction, xb
    * Square the prediction errors on the original rows.
    quietly generate double original_loss = (`outcome' - original_prediction)^2
    * Read their average squared error.
    quietly summarize original_loss, meanonly
    * Add the increase in RMSE to the running total.
    scalar total_penalty = total_penalty + sqrt(r(mean)) - boot_error
    * Clear the temporary prediction columns before the next repeat.
    drop original_prediction original_loss
}
* Add the average difference to the original apparent error.
display "Apparent = " apparent "    Corrected = " apparent + total_penalty / `reps'

* Step 6. Hold one hospital out of model fitting
* Encode the hospital labels as numbers for convenient filtering.
egen site_number = group(site)
* Fit across all development hospitals except number 1.
regress `outcome' `predictors' if site_number != 1
* Apply that model to the hospital left out of fitting.
predict double site_prediction if site_number == 1, xb
* Square that hospital's prediction errors.
generate double site_loss = (`outcome' - site_prediction)^2 if site_number == 1
* Read the average squared error at the held-out hospital.
quietly summarize site_loss, meanonly
* Report that hospital's RMSE.
display sqrt(r(mean))
