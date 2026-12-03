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

* Step 3. Compare linear BMI with a restricted cubic spline
* Fit a logistic model with a single linear BMI term in the development data.
logit `outcome' `predictors' if booking_year <= 2022
* The model degrees of freedom count the predictor terms.
display e(df_m)
* Create two restricted cubic spline columns using the stated knots.
mkspline bmi_spline = bmi, cubic knots(20 27 38)
* Fit the spline model on the same development records.
logit gdm age bmi_spline1 bmi_spline2 fpg_booking if booking_year <= 2022
* Confirm the spline model uses one extra predictor term.
display e(df_m)

* Step 4. Inspect predictions at different BMI values
* Save the current data so they can be restored after the demonstration.
preserve
* Select three rows to hold the three invented profiles.
keep in 1/3
* Hold age constant at 30 years.
replace age = 30
* Give the three profiles different BMI values.
replace bmi = 20 in 1
* Set the second profile at the middle knot.
replace bmi = 27 in 2
* Set the third profile at the upper knot.
replace bmi = 38 in 3
* Hold fasting glucose constant at 4.8 mmol/L.
replace fpg_booking = 4.8
* Remove the old spline columns before applying the same basis to the new BMI values.
drop bmi_spline1 bmi_spline2
* Recreate the spline columns with the original knots.
mkspline bmi_spline = bmi, cubic knots(20 27 38)
* Apply the fitted spline model to obtain one probability per profile.
predict double risk, pr
* Inspect the effect of changing only BMI on the predicted risk.
list bmi risk
* Return to the original teaching data held in memory.
restore
