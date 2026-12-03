* Load and check the simulated teaching cohort. Run from the project folder.
* Input: data/cpm_pregnancy_cohort.csv.
* Outputs: outputs/a00-outcomes-stata.csv, outputs/a00-variables-stata.csv,
* and outputs/a00-session-stata.log.
* Stata 18/19. Syntax checked against the Stata manuals, not executed.
* Expected runtime: a few seconds. Save any dataset open in Stata first.

* Step A0.1. Load the CSV and confirm one row per simulated person.
version 18.0
set more off
local cohort_file "data/cpm_pregnancy_cohort.csv"
capture confirm file "`cohort_file'"
if _rc {
    display as error "Change to cpm-tutorial, the folder containing _quarto.yml."
    exit 601
}

capture mkdir "outputs"
capture log close a00
log using "outputs/a00-session-stata.log", name(a00) text replace
import delimited using "`cohort_file'", clear varnames(1) asdouble
isid id
assert _N == 10000
quietly describe
assert r(k) == 27
local records = _N
display "Step A0.1 finished. Loaded 10,000 rows and 27 columns."

* Step A0.2. Count each outcome and use all records as the denominator.
tempname outcome_handle
tempfile outcome_table
postfile `outcome_handle' str16 outcome long records long events double percent ///
    using "`outcome_table'", replace
foreach outcome in gdm preeclampsia gdm_adips2025 {
    * This check also catches missing outcome values.
    assert inlist(`outcome', 0, 1)
    quietly count if `outcome' == 1
    local events = r(N)
    local percent = 100 * `events' / `records'
    post `outcome_handle' ("`outcome'") (`records') (`events') (`percent')
}
postclose `outcome_handle'

* Temporarily switch to the outcome table, then return to the loaded cohort.
preserve
use "`outcome_table'", clear
assert events == 1658 if outcome == "gdm"
assert events == 285 if outcome == "preeclampsia"
assert events == 845 if outcome == "gdm_adips2025"
format percent %6.2f
list, noobs clean
export delimited using "outputs/a00-outcomes-stata.csv", replace
restore
display "Step A0.2 finished."

* Step A0.3. Classify columns by storage type and count empty values.
tempname variable_handle
tempfile variable_table
postfile `variable_handle' str32 variable str7 kind long missing double percent_missing ///
    using "`variable_table'", replace
foreach variable of varlist _all {
    * A successful numeric check means the column is stored as numbers.
    capture confirm numeric variable `variable'
    local kind = cond(_rc == 0, "numeric", "text")
    quietly count if missing(`variable')
    local missing = r(N)
    local percent_missing = 100 * `missing' / `records'
    post `variable_handle' ("`variable'") ("`kind'") (`missing') (`percent_missing')
}
postclose `variable_handle'

preserve
use "`variable_table'", clear
format percent_missing %6.2f
list, noobs clean
export delimited using "outputs/a00-variables-stata.csv", replace
restore
display "Step A0.3 finished."

* Step A0.4. Keep a record of the Stata version in the log.
display "Stata " c(stata_version) " on " c(os)
display "Step A0.4 finished."
log close a00
