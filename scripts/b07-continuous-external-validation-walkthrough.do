* Run from the course folder containing _quarto.yml.

* Step 1. Plan the validation sample size
* Assume 30% of glucose variance is explained and calibration slope is 1.
scalar planned_r2 = .30
* Use an anticipated marginal glucose SD of 1.45 mmol/L.
scalar outcome_sd = 1.45
* Target this R-squared precision (equation 7).
scalar n_r2 = ceil(4 * planned_r2 * (1 - planned_r2)^2 / .0255^2)
* Target an approximate mean error half-width of 0.10 mmol/L (equation 10).
scalar n_mean = ceil(outcome_sd^2 * (1 - planned_r2) / (.10 / 1.96)^2)
* Target an approximate slope half-width of 0.10 (equation 13).
scalar n_slope = ceil((1 - planned_r2) / (planned_r2 * .051^2) + 1)
* Start the residual variance calculation with two degrees of freedom.
scalar df_residual = 2
* Increase the degrees of freedom until the required margin is met (equation 14).
while sqrt(max(invchi2(df_residual,.975)/df_residual, df_residual/invchi2(df_residual,.025))) > 1.10 {
    * Try the next larger validation sample size.
    scalar df_residual = df_residual + 1
}
* Account for the intercept and slope when converting degrees of freedom to n.
scalar n_variance = df_residual + 2
* Take the largest requirement so that all four criteria are met.
display "Minimum validation N = " max(n_r2, n_mean, n_slope, n_variance)

* Step 2. Load the teaching cohort
* Save any dataset open in Stata before replacing it with the teaching cohort.
import delimited using "data/cpm_pregnancy_cohort.csv", clear varnames(1) asdouble

* Step 3. Choose the outcome and predictors
* Use measured 2-hour glucose in mmol/L as the continuous outcome.
local outcome ogtt_2h
* Save the names of three measurements available at booking.
local predictors age bmi fpg_booking

* Count missing values across the outcome, inputs and booking year.
egen byte missing_count = rowmiss(`outcome' `predictors' booking_year)
* Keep rows where the required values are all available.
keep if missing_count == 0

* Step 4. Fit the model in the earlier years
* Fit ordinary least squares to bookings up to 2022.
regress `outcome' `predictors' if booking_year <= 2022

* Step 5. Use 2023 to update the mean, slope and residual spread
* Obtain means and individual forecast errors from the earlier model.
predict double locked if booking_year >= 2023, xb
* Obtain its standard errors for individual predictions in the final year.
predict double locked_se if booking_year == 2024, stdf
* Save half-widths before replacing the earlier fit with a new one.
generate double locked_half = invttail(e(df_r), .025) * locked_se if booking_year == 2024
* Read the residual SD from the original fit.
display "Original residual SD: " e(rmse)
* Estimate a new intercept, slope and residual SD in the update sample only.
regress `outcome' locked if booking_year == 2023
* Read the residual SD from the update sample.
display "Updated residual SD: " e(rmse)

* Step 6. Compare both versions on the reserved 2024 patients
* Use the 2023 recalibration equation to adjust each 2024 prediction.
predict double revised if booking_year == 2024, xb
* Obtain standard errors for individual predictions from the calibration fit.
predict double revised_se if booking_year == 2024, stdf
* Calculate the half-width of each updated interval.
generate double revised_half = invttail(e(df_r), .025) * revised_se if booking_year == 2024
* Keep the same final-year sample for both checks.
keep if booking_year == 2024
* Go through the original and updated predictions.
foreach model in locked revised {
    * Square the prediction errors for the RMSE.
    generate double squared_error = (`outcome' - `model')^2
    * Read the average squared error.
    quietly summarize squared_error, meanonly
    * Report RMSE in mmol/L.
    display "`model' RMSE: " sqrt(r(mean))
    * Show whether each observation is within its interval.
    generate byte covered = abs(`outcome' - `model') <= `model'_half
    * Read the average coverage across final-year records.
    summarize covered
    * Clear temporary error columns before comparing the next version.
    drop squared_error covered
}
