* Run from the course folder containing _quarto.yml.

* Step 1. Load the teaching cohort
* Save any dataset open in Stata before replacing it with the teaching cohort.
import delimited using "data/cpm_pregnancy_cohort.csv", clear varnames(1) asdouble

* Step 2. Check the rows and the identifier
* Display the number of pregnancies and variables.
describe, short
* Stop if ID contains duplicates or missing values.
isid id
* Show five pregnancies with their hospital, year and GDM outcome.
list id site booking_year gdm in 1/5

* Step 3. Count outcomes and missing values
* Count events separately for each of the three binary outcomes.
foreach y in gdm gdm_adips2025 preeclampsia {
    * Display the number of ones in this outcome.
    count if `y' == 1
}
* Count missing BMI and booking fasting glucose values.
misstable summarize bmi fpg_booking
* Summarise 2-hour glucose in its original units.
summarize ogtt_2h, detail

* Step 4. Record the software version
* Print the Stata version and operating system for your analysis notes.
display "Stata " c(stata_version) " on " c(os)
