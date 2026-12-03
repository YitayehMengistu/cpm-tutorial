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

* Step 3. Inspect the distribution and check that values are positive
* Summarise skewness, median and range in the data.
summarize `outcome', detail
* Check the domain before taking a logarithm.
assert `outcome' > 0
* Plot counts on the original glucose scale.
histogram `outcome', bin(30) frequency xtitle("2-hour glucose (mmol/L)")

* Step 4. Fit on the log scale and back-transform the mean
* Save the log of the observed 2-hour glucose as a separate column.
generate double log_glucose = log(`outcome')
* Fit the log-scale equation on bookings through 2022.
regress log_glucose `predictors' if booking_year <= 2022
* Obtain residuals for the earlier data only.
predict double residual if e(sample), residuals
* Exponentiate each training residual for the smearing calculation.
generate double exp_residual = exp(residual) if e(sample)
* Calculate the mean exponentiated residual.
quietly summarize exp_residual, meanonly
* Save that mean as the smearing factor learned in the earlier years.
scalar smear = r(mean)
* Predict log glucose for the later records.
predict double log_prediction if booking_year >= 2023, xb
* Exponentiate the prediction and rescale it to estimate the conditional mean.
generate double predicted_glucose = exp(log_prediction) * smear if booking_year >= 2023
* Retain the later records for inspection.
keep if booking_year >= 2023
* Show five predictions next to the observed 2-hour measurements.
list id `outcome' predicted_glucose in 1/5
