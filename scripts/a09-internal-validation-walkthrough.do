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

* Step 4. Measure apparent Brier score on the development rows
* Retain the original development data for the bootstrap exercise.
keep if booking_year <= 2022
* Apply the fitted model to the records it was trained on.
quietly predict double train_prediction, pr
* Square the apparent prediction errors.
generate double apparent_loss = (`outcome' - train_prediction)^2
* Read the average apparent squared error.
quietly summarize apparent_loss, meanonly
* Store apparent Brier score before later commands change the returned mean.
scalar apparent = r(mean)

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
    * Fit logistic regression within this resample.
    quietly logit `outcome' `predictors'
    * Apply the refit to the bootstrap sample.
    quietly predict double boot_prediction, pr
    * Square the resample's prediction errors.
    quietly generate double boot_loss = (`outcome' - boot_prediction)^2
    * Read the average squared error within the resample.
    quietly summarize boot_loss, meanonly
    * Store the resample Brier score.
    scalar boot_error = r(mean)
    * Restore the original records and keep the fitted coefficients.
    restore
    * Apply the same fitted coefficients to the original rows.
    quietly predict double original_prediction, pr
    * Square the prediction errors on the original rows.
    quietly generate double original_loss = (`outcome' - original_prediction)^2
    * Read their average squared error.
    quietly summarize original_loss, meanonly
    * Add the increase in Brier score to the running total.
    scalar total_penalty = total_penalty + r(mean) - boot_error
    * Clear the temporary prediction columns before the next repeat.
    drop original_prediction original_loss
}
* Add the average difference to the original apparent error.
display "Apparent = " apparent "    Corrected = " apparent + total_penalty / `reps'

* Step 6. Hold one hospital out of model fitting
* Encode the hospital labels as numbers for convenient filtering.
egen site_number = group(site)
* Fit across all development hospitals except number 1.
logit `outcome' `predictors' if site_number != 1
* Apply that model to the hospital left out of fitting.
predict double site_prediction if site_number == 1, pr
* Square that hospital's prediction errors.
generate double site_loss = (`outcome' - site_prediction)^2 if site_number == 1
* Read the average squared error at the held-out hospital.
quietly summarize site_loss, meanonly
* Report that hospital's Brier score.
display r(mean)
