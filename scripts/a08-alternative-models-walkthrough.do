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

* Step 4. Tune a lasso in the development data
* Predict with the ordinary regression fit first.
predict double baseline if booking_year >= 2023, pr
* Use five development folds to choose a lasso penalty, then fit on those years.
lasso logit `outcome' `predictors' if booking_year <= 2022, selection(cv, folds(5)) rseed(2026)

* Step 5. Compare held-out Brier score
* Apply the lasso coefficients to the later years using the same prediction scale.
predict double penalised if booking_year >= 2023, pr
* Compute each ordinary regression prediction's squared error.
generate double baseline_sq = (`outcome' - baseline)^2 if booking_year >= 2023
* Compute each lasso prediction's squared error for the same patients.
generate double lasso_sq = (`outcome' - penalised)^2 if booking_year >= 2023
* Read the average squared error of the ordinary regression.
quietly summarize baseline_sq, meanonly
* Display the ordinary regression Brier score.
display "Ordinary regression Brier score = " r(mean)
* Read the average squared error of the lasso.
quietly summarize lasso_sq, meanonly
* Display the lasso Brier score on the same scale.
display "Lasso Brier score = " r(mean)
