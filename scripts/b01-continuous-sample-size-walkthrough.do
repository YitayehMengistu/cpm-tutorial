* Run from the course folder containing _quarto.yml.

* Step 1. Enter the assumptions for continuous glucose
* Set the anticipated mean 2-hour glucose in mmol/L.
local mean_glucose 6.22
* Set the anticipated outcome standard deviation in mmol/L.
local sd_glucose 1.45
* Count all the proposed regression terms apart from the intercept.
local parameters 14
* Set the anticipated fraction of outcome variance explained.
local expected_r2 .25

* Step 2. Calculate the minimum and try a lower R²
* Try the planned R-squared and a lower value to see how the requirement moves.
foreach assumed_r2 in `expected_r2' .20 {
    * Calculate the minimum for this continuous outcome and report the criteria.
    pmsampsize, type(c) rsquared(`assumed_r2') parameters(`parameters') ///
        intercept(`mean_glucose') sd(`sd_glucose') shrinkage(.90)
}
