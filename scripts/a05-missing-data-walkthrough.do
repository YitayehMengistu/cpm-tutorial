* Run from the course folder containing _quarto.yml.

* Step 1. Load the teaching cohort
* Save any dataset open in Stata before replacing it with the teaching cohort.
import delimited using "data/cpm_pregnancy_cohort.csv", clear varnames(1) asdouble

* Step 2. Choose the outcome and predictors
* Use GDM status as the outcome. A value of 1 is an event and 0 is no event.
local outcome gdm
* Save the names of three measurements available at booking.
local predictors age bmi fpg_booking

* Step 3. Calculate replacements using the development years
* Retain records with an observed outcome, age and booking year.
drop if missing(`outcome', age, booking_year)
* Inspect training missingness before filling values.
misstable summarize bmi fpg_booking if booking_year <= 2022
* Calculate the BMI median in the development years.
quietly summarize bmi if booking_year <= 2022, detail
* Save the median before the next command changes Stata's returned results.
scalar bmi_median = r(p50)
* Calculate and save the fasting glucose median from the same years.
quietly summarize fpg_booking if booking_year <= 2022, detail
* Keep the training glucose median for applying to all records.
scalar fpg_median = r(p50)

* Step 4. Fill the gaps and predict with the same rule
* Use the saved training BMI median wherever this measurement is absent.
replace bmi = bmi_median if missing(bmi)
* Use the saved training glucose median wherever this measurement is absent.
replace fpg_booking = fpg_median if missing(fpg_booking)
* Ensure both inputs are now available for held-out rows.
assert !missing(bmi, fpg_booking) if booking_year >= 2023
* Fit logistic regression using the imputed development rows.
logit `outcome' `predictors' if booking_year <= 2022
* Predict the held-out probability of GDM for each record.
predict double risk if booking_year >= 2023, pr
* Retain the held-out rows for the display.
keep if booking_year >= 2023
* Inspect five individual predictions.
list id `outcome' risk in 1/5

* Step 5. Try multiple imputation of BMI during development
* Reload the unfilled data for a separate development-only exercise.
import delimited using "data/cpm_pregnancy_cohort.csv", clear varnames(1) asdouble
* Keep earlier records that have the outcome, age and fasting glucose measured.
keep if booking_year <= 2022 & !missing(gdm, age, fpg_booking)
* Tell Stata to store the completed datasets in its multiple-imputation format.
mi set mlong
* Mark BMI as the only measurement to impute in this exercise.
mi register imputed bmi
* Mark the complete predictors and the observed outcome as regular columns.
mi register regular gdm age fpg_booking
* Create five completed datasets by drawing from five similar observed BMI donors.
mi impute pmm bmi = age fpg_booking gdm, knn(5) add(5) rseed(2026)
* Fit the same logistic model in each dataset and pool the results.
mi estimate: logit gdm age bmi fpg_booking
