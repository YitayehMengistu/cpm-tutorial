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

* Step 4. Predict risk for the later years
* Use pr to request probabilities for the held-out 2023–2024 patients.
predict double risk if booking_year >= 2023, pr
* Retain the held-out rows for the display.
keep if booking_year >= 2023
* Display five IDs with observed outcomes and predicted risks.
list id `outcome' risk in 1/5
