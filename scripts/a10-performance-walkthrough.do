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

* Step 4. Measure discrimination and calibration on held-out patients
* Obtain probabilities from the development fit.
predict double risk if booking_year >= 2023, pr
* Obtain log-odds from the same development fit.
predict double lp if booking_year >= 2023, xb
* Keep the rows available for the held-out calculation.
keep if booking_year >= 2023
* Read the AUROC for the predictions in the held-out patients.
roctab `outcome' risk
* Square the errors in each probability prediction.
generate double squared_error = (`outcome' - risk)^2
* Read the mean squared error as the Brier score.
summarize squared_error
* Read the mean observed outcome first.
quietly summarize `outcome', meanonly
* Store the observed risk before running the next summary.
scalar observed_mean = r(mean)
* Read the mean predicted probability next.
quietly summarize risk, meanonly
* Compare observed risk with mean predicted risk.
display "Observed/expected = " observed_mean / r(mean)
* Regress the held-out outcome on the old log-odds to check the calibration slope.
logit `outcome' lp
* Display the calibration slope, with 1 as the reference value.
display "Calibration slope = " _b[lp]
* Fit a calibration intercept with the old log-odds slope fixed at one.
glm `outcome', family(binomial) link(logit) offset(lp)
* Compare the calibration intercept with its reference value of zero.
display "Calibration intercept = " _b[_cons]

* Step 5. Calculate net benefit at a teaching threshold
* Set the teaching threshold for a decision based on predicted probability.
scalar threshold = .10
* Calculate the fraction of all patients correctly selected by the model.
generate byte tp = (risk >= threshold) & (`outcome' == 1)
* Calculate the fraction of all patients incorrectly selected by the model.
generate byte fp = (risk >= threshold) & (`outcome' == 0)
* Read the proportion of true positive decisions.
quietly summarize tp, meanonly
* Save it before the next summary.
scalar tp_rate = r(mean)
* Read the proportion of false positive decisions.
quietly summarize fp, meanonly
* Convert the threshold to the weight for a false positive decision.
scalar weight = threshold / (1 - threshold)
* Report the model's net benefit.
display "Model = " tp_rate - r(mean) * weight
* Report net benefit for acting on everyone and for acting on no one.
display "Act on all = " observed_mean - (1 - observed_mean) * weight "    Act on none = 0"

* Step 6. Plot observed against predicted risk
* Retain the patient-level table for use after the grouped graph.
preserve
* Divide the held-out records into ten bands by predicted probability.
xtile band = risk, nq(10)
* Compute mean observed and predicted risk for each band.
collapse (mean) observed = `outcome' expected = risk, by(band)
* Plot those points with a diagonal for equal observed and predicted probability.
twoway (scatter observed expected) (function y=x, range(0 1)), ///
    xtitle("Mean predicted risk") ytitle("Observed event proportion") legend(off)
* Return to the original held-out patient rows.
restore
