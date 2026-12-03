* Run from the course folder containing _quarto.yml.

* Step 1. Load the teaching cohort
* Save any dataset open in Stata before replacing it with the teaching cohort.
import delimited using "data/cpm_pregnancy_cohort.csv", clear varnames(1) asdouble

* Step 2. Choose the outcome and predictors
* Use GDM status as the outcome. A value of 1 is an event and 0 is no event.
local outcome gdm
* Save the names of three measurements available at booking.
local predictors age bmi fpg_booking

* Step 3. Check identifiers, ranges and missing values
* Verify that one identifier corresponds to one pregnancy.
isid id
* Show age, BMI and fasting glucose ranges, medians and quartiles.
tabstat `predictors', statistics(n min p25 p50 p75 max)
* Count missing predictors and outcomes before removing any rows.
misstable summarize `outcome' `predictors'
* Check that every recorded outcome is coded 0 or 1.
assert inlist(`outcome', 0, 1) if !missing(`outcome')

* Step 4. Compare the outcome across sites and years
* Count patients by hospital and outcome and show each hospital's proportions.
tabulate site `outcome', row
* Show how the GDM proportion changes by booking year.
tabstat `outcome', by(booking_year) statistics(n sum mean)
* Describe the predictors within each outcome group.
tabstat `predictors', by(`outcome') statistics(p50)
