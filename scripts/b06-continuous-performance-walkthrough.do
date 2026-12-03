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

* Step 4. Measure calibration, error and interval coverage
* Save the development residual SD for the probability calculation.
scalar residual_sd = e(rmse)
* Predict the mean for each held-out patient.
predict double predicted if booking_year >= 2023, xb
* Calculate the standard error of a future individual observation.
predict double se_forecast if booking_year >= 2023, stdf
* Form the half-width of the individual prediction interval.
generate double half_width = invttail(e(df_r), .025) * se_forecast if booking_year >= 2023
* Keep the 2023–2024 records for all remaining calculations.
keep if booking_year >= 2023
* Subtract predicted glucose from observed glucose.
generate double error = `outcome' - predicted
* Square the errors for RMSE and R-squared.
generate double squared_error = error^2
* Take the absolute value for MAE.
generate double absolute_error = abs(error)
* Use 1 when observed glucose falls within the patient's interval.
generate byte covered = abs(error) <= half_width
* Read mean error, MAE and mean interval coverage.
summarize error absolute_error covered
* Calculate mean squared prediction error.
quietly summarize squared_error, meanonly
* Save it before the next summary and display its square root.
scalar mse = r(mean)
* Report RMSE on the original scale.
display "RMSE = " sqrt(mse)
* Read the held-out variance for the R-squared comparison.
quietly summarize `outcome'
* Convert Stata's sample variance to mean squared deviation from the observed mean.
display "Held-out R-squared = " 1 - mse / (r(Var) * (r(N) - 1) / r(N))
* Fit the calibration line. Its slope is ideally 1.
regress `outcome' predicted

* Step 5. Turn glucose predictions into threshold-specific decisions
* Set a 10% teaching threshold for predicted probability of exceedance.
scalar threshold = .10
* Convert that threshold to the relative cost of a false positive.
scalar weight = threshold / (1 - threshold)
* Repeat the decision calculation for two limits in mmol/L.
foreach limit in 8.5 9.0 {
    * Use the upper-tail normal probability for that limit.
    generate double probability = normal((predicted - `limit') / residual_sd)
    * Mark the records that actually reached or exceeded the limit.
    generate byte exceeded = `outcome' >= `limit'
    * Flag decisions to act on a patient who exceeded the limit.
    generate byte tp = probability >= threshold & exceeded == 1
    * Flag decisions to act on a patient who did not exceed the limit.
    generate byte fp = probability >= threshold & exceeded == 0
    * Read the fraction of patients correctly selected.
    quietly summarize tp, meanonly
    * Save that fraction for the net benefit.
    scalar tp_rate = r(mean)
    * Read the fraction of patients incorrectly selected.
    quietly summarize fp, meanonly
    * Calculate net benefit under the model's rule.
    display "Limit " `limit' " model net benefit " tp_rate - r(mean) * weight
    * Read the observed proportion reaching this glucose limit.
    quietly summarize exceeded, meanonly
    * Compare with acting on everyone. Acting on no one gives zero.
    display "Act on all = " r(mean) - (1 - r(mean)) * weight
    * Clear the temporary columns before trying the next limit.
    drop probability exceeded tp fp
}
