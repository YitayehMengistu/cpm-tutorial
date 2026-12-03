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

* Step 4. Predict glucose and an interval for a future observation
* Show the fitted coefficients for transcribing the equation.
matrix list e(b)
* Display the residual SD in mmol/L.
display "Residual SD = " e(rmse)
* Predict the conditional mean for a later patient.
predict double fitted_glucose if booking_year >= 2023, xb
* Include individual residual spread and uncertainty of the estimated mean.
predict double se_forecast if booking_year >= 2023, stdf
* Use a two-sided 95% t critical value with the residual degrees of freedom.
scalar critical = invttail(e(df_r), .025)
* Find the lower bound of the prediction interval.
generate double lower = fitted_glucose - critical * se_forecast if booking_year >= 2023
* Find the upper bound of the prediction interval.
generate double upper = fitted_glucose + critical * se_forecast if booking_year >= 2023
* Sort the later years first so the list starts with held-out patients.
gsort -booking_year
* Display five fitted means and interval bounds in mmol/L.
list id fitted_glucose lower upper in 1/5

* Step 5. Check residuals and try a curved BMI term
* Plot residuals against fitted means for the development fit.
rvfplot, yline(0)
* Add two restricted cubic spline terms using the three BMI knots from A6.
mkspline bmi_spline = bmi, cubic knots(20 27 38)
* Fit the glucose outcome on the same records using the spline terms.
regress `outcome' age bmi_spline1 bmi_spline2 fpg_booking if booking_year <= 2022
* Apply the spline model to patients in later years.
predict double spline_glucose if booking_year >= 2023, xb
* Inspect predictions beside the earlier linear benchmark.
list id fitted_glucose spline_glucose in 1/5
