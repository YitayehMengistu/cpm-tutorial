* Run from the course folder containing _quarto.yml.

* Step 1. Enter the planning assumptions for GDM
* Specify the anticipated GDM event proportion in the target population.
local prevalence .166
* Count candidate terms, including separate terms for factors or splines.
local parameters 20
* Set the anticipated Cox–Snell R-squared from the planning scenario.
local expected_r2 .1613
* Target no more than about 10% shrinkage.
local shrinkage .90

* Step 2. Calculate the required size and try the rare outcome
* Read the minimum sample size and expected events for the GDM assumptions.
pmsampsize, type(b) csrsquared(`expected_r2') parameters(`parameters') ///
    prevalence(`prevalence') shrinkage(`shrinkage')
* Repeat with the pre-eclampsia assumptions, including its lower prevalence.
pmsampsize, type(b) csrsquared(.0316) parameters(15) prevalence(.029) shrinkage(`shrinkage')
