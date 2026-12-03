* Shared Stata entry point for the simulated pregnancy course.
* Run from the project folder after choosing the course Python executable.
* The PyStata bridge runs the published calculation and saves the same files.
* Stata 18 or 19. Syntax reviewed against the manuals.

version 18.0
set more off
args module outcome reps
if "`reps'" == "" {
    local reps 500
}
if "`module'" == "" {
    display as error "Open the individual module do-file from scripts/."
    exit 198
}

* Confirm that the analysis file is in the expected location.
capture confirm file "data/cpm_pregnancy_cohort.csv"
if _rc {
    display as error "Change the working directory to the folder with _quarto.yml."
    exit 601
}

* In the descriptive lesson, inspect the cohort in Stata before writing tables.
if "`module'" == "a04" {
    import delimited "data/cpm_pregnancy_cohort.csv", clear
    isid id
    generate map = dbp + (sbp - dbp)/3
    tabulate ethnicity, missing
    misstable summarize bmi fpg_booking hba1c_booking plgf_mom map
}

* Pass the same module, outcome and repetitions to the shared pipeline.
python:
from pathlib import Path
import sys

from sfi import Macro
from threadpoolctl import threadpool_limits

scripts = str(Path("scripts").resolve())
if scripts not in sys.path:
    sys.path.insert(0, scripts)
from cpm_examples import run

module = Macro.getLocal("module")
outcome = Macro.getLocal("outcome") or None
repetitions = int(Macro.getLocal("reps"))
with threadpool_limits(limits=1):
    run(module, outcome=outcome, reps=repetitions)
end

display "Stata " c(stata_version)
display "Step finished. See outputs/."
