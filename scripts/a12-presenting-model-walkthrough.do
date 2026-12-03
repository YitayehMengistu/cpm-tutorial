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

* Step 4. Read the coefficients and calculate the linear predictor
* Show the intercept and coefficients in the fitted equation.
matrix list e(b)
* Give the example patient an age of 34 years.
scalar patient_age = 34
* Give the patient a BMI of 32 kg/m^2.
scalar patient_bmi = 32
* Give the patient a fasting glucose of 4.9 mmol/L.
scalar patient_fpg = 4.9
* Add the intercept to the three predictor–coefficient products.
scalar lp = _b[_cons] + _b[age]*patient_age + _b[bmi]*patient_bmi + _b[fpg_booking]*patient_fpg
* Print the result on the log-odds scale.
display "Linear predictor = " lp

* Step 5. Turn log-odds into a probability
* Apply the inverse logistic transformation to obtain a probability.
scalar risk = invlogit(lp)
* Confirm the equivalent expression gives the same answer.
assert abs(risk - 1/(1 + exp(-lp))) < 1e-10
* Report the predicted GDM risk as a percentage.
display "Predicted risk (%) = " 100 * risk
