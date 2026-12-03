# Simulated pregnancy cohort for teaching clinical prediction models

**Hypothetical data — no real patients.** This cohort was simulated to teach the development and validation of clinical prediction models in Stata, R and Python. Effect sizes were chosen to fall within published ranges (references below), but the numbers describe no real population and must not be used to make clinical claims.

| Item | Value |
|---|---|
| Women | 10,000 singleton pregnancies, booked before 16 weeks |
| Sites and years | 5 hospitals; booking years 2018–2024 |
| Common outcome | Gestational diabetes (`gdm`): 1,658 events (16.6%) |
| Rare outcome | Pre-eclampsia (`preeclampsia`): 285 events (2.85%) |
| Continuous outcome | 2-hour OGTT glucose (`ogtt_2h`, mmol/L), for continuous-outcome teaching |
| Random seed | 2026 (re-running the generator gives identical files) |

## Files

| File | What it is | Use it for |
|---|---|---|
| `data/cpm_pregnancy_cohort.csv` | The analysis file, **with** realistic missing data | All modelling exercises |
| `data/cpm_pregnancy_cohort_truth.csv` | True values before missingness, plus each woman's **true** risk of GDM and PE | Teaching only: comparing estimated risks with the truth. Never use it to build a model |
| `scripts/simulate_cohort.py` | Generator (Python 3.11+, numpy, pandas) | Reproducing or changing the simulation |
| `scripts/check_cohort.py` | Checks prevalences, missingness and effect sizes | Verifying the data after any change |

Stata, R and Python users all read the same CSV, so every language works on identical data.

## Variables (analysis file)

Time zero is the booking visit (before 16 weeks). Variables marked **outcome** or **after time zero** must never be used as predictors.

| Variable | Description | Values | Missing |
|---|---|---|---|
| `id` | Woman identifier | 1–10,000 | 0% |
| `site` | Hospital | 1–5 (case-mix differs by site) | 0% |
| `booking_year` | Year of booking visit | 2018–2024 | 0% |
| `age` | Maternal age (years) | 16–47 | 0% |
| `ethnicity` | Ethnic group | European 62.4%, South Asian 19.9%, East Asian 15.2%, Pacific 2.5% (deliberately sparse) | 0% |
| `parity` | Previous births | 0 = none (44.6%), 1 = one, 2 = two or more | 0% |
| `bmi` | Booking BMI (kg/m²) | 16.0–59.7; 21.1% ≥ 30 | 3.2% (completely at random) |
| `family_hx_dm` | First-degree relative with diabetes | 0/1 (20.1%) | 0% |
| `prior_gdm` | GDM in a previous pregnancy (parous women only) | 0/1 (10.2% of parous) | 0% |
| `prior_pe` | Pre-eclampsia in a previous pregnancy (parous women only) | 0/1 (3.6% of parous) | 0% |
| `pcos_pmos` | Polycystic ovary syndrome (PCOS), now renamed polyendocrine metabolic ovarian syndrome (PMOS) | 0/1 (9.1%) | 0% |
| `ivf` | Conception by assisted reproduction | 0/1 (4.5%) | 0% |
| `smoking` | Smoking at booking | 0/1 (7.4%) | 3.6% (completely at random) |
| `chronic_htn` | Chronic hypertension | 0/1 (1.3%) | 0% |
| `sbp`, `dbp` | Booking blood pressure (mmHg). Derive mean arterial pressure as `dbp + (sbp - dbp)/3` | integers | 2.1% (completely at random) |
| `fpg_booking` | Fasting plasma glucose at booking (mmol/L) | 3.4–5.9 | 8.7% (at random, depends on site and BMI) |
| `hba1c_booking` | HbA1c at booking (mmol/mol) | 22–47 | 26.5% (at random: measured more often in higher-risk women) |
| `plgf_mom` | Placental growth factor at 11–13 weeks, multiple of the median | 0.27–3.45 | 52.8% (only measured at sites 1–3 from 2020) |
| `noise1`, `noise2` | Pure noise: no true relation with any outcome | continuous; 0/1 | 0% |
| `ogtt_fasting`, `ogtt_1h`, `ogtt_2h` | 75 g OGTT glucose at 24–28 weeks (mmol/L). **After time zero** | continuous | 0% |
| `gdm` | **Outcome.** GDM by IADPSG/ADIPS 2014 criteria: fasting ≥ 5.1, 1 h ≥ 10.0 or 2 h ≥ 8.5 mmol/L | 0/1 (16.6%) | 0% |
| `gdm_adips2025` | **Outcome (alternative definition).** GDM by ADIPS 2025 criteria: fasting ≥ 5.3, 1 h ≥ 10.6 or 2 h ≥ 9.0 mmol/L | 0/1 (8.5%) | 0% |
| `preeclampsia` | **Outcome.** Pre-eclampsia | 0/1 (2.85%) | 0% |

## How the outcomes were generated (the "true models")

**GDM (common).** Each woman has a latent glycaemic score built from booking BMI (true non-linear shape: log curve, steeper above 30), age, ethnicity, family history, prior GDM, PCOS/PMOS, parity, booking fasting glucose and HbA1c, a site shift and a rising trend over calendar years. The three OGTT values are generated from this score plus measurement noise. GDM is then defined by the diagnostic thresholds, as in clinical practice. The true probability of GDM for each woman was computed by Monte Carlo integration (2,000 draws) and saved in the truth file.

**Pre-eclampsia (rare).** A logistic model on the log-odds scale: nulliparity (+1.15), prior pre-eclampsia (+2.35), chronic hypertension (+0.85), mean arterial pressure (+0.069 per mmHg), BMI (+0.033 per kg/m²), age above 35 (+0.09 per year above 35; a threshold, non-linear effect), assisted reproduction (+0.55), smoking (−0.40), PCOS/PMOS (+0.30), ethnicity (South Asian +0.20, East Asian −0.15, Pacific +0.40), log PlGF MoM (−1.30), GDM (+0.35) and a site shift. The intercept is −4.62.

**Best achievable discrimination** (AUROC of the true risks): GDM 0.86; pre-eclampsia 0.79. No model fitted to these data should do better except by chance or by leakage.

### Checks against published values

| Quantity | Simulated | Published reference value |
|---|---|---|
| GDM incidence | 16.6% overall; 14.7% (2018) rising to 18.9% (2024) | 13% (2018) to 17% (2023) in Australia [AIHW, mothers and babies]; 18% in 2023–24 [AIHW, Diabetes: Australian facts] |
| GDM by age | 9.1% (≤24 y) to 31.4% (40–47 y) | 7.4% (15–19 y) to 31.8% (45–49 y) in 2023–24 [AIHW, Diabetes: Australian facts] |
| GDM and BMI | Crude RR 4.3, obese vs normal BMI | BMI is among the risk factors with the strongest, most consistent evidence [Giannakou 2019] |
| Pre-eclampsia incidence | 2.85% | Typically 2–8% of pregnancies [O'Gorman 2016] |
| Prior pre-eclampsia | Crude RR 6.6 | Pooled RR 8.4 [Bartsch 2016] |
| Chronic hypertension | Crude RR 6.0 | Pooled RR 5.1 [Bartsch 2016] |
| BMI > 30 | Crude RR 3.1 | Pooled RR 2.8 [Bartsch 2016] |
| Assisted reproduction | Crude RR 1.85 | Pooled RR 1.8 [Bartsch 2016] |
| Nulliparity | Crude RR 1.9 | Pooled RR 2.1 [Bartsch 2016] |
| Smoking | Crude RR 0.79 | Summary RR 0.67 [Wei 2015] |
| MAP and PlGF | Strong predictors in the true model | Core first-trimester biomarkers in the FMF competing-risks model [Wright 2019; Rolnik 2017] |

Crude ratios differ from the true-model coefficients because predictors are correlated, and because 285 events give imprecise estimates.

## Built-in teaching traps

| Trap | What it teaches |
|---|---|
| `ogtt_*` are measured after time zero and define `gdm` | Never use the outcome's ingredients as predictors (leakage) |
| `gdm` is diagnosed at 24–28 weeks | Using it to predict pre-eclampsia at booking breaks the time-zero rule, though it would raise apparent performance |
| `smoking` lowers pre-eclampsia risk | Predictors are not causes; never interpret coefficients causally |
| `plgf_mom` exists for only 47% of women, by site and year | Is a predictor available where the model will be used? Missing by design, not at random within the whole cohort |
| `hba1c_booking` is measured selectively in higher-risk women | Missing at random on observed factors; multiple imputation matched to deployment |
| BMI and age have non-linear true effects | Splines or fractional polynomials beat linear terms or categories |
| `Pacific` is 2.5% of women | Sparse categories: estimation versus fairness checks |
| `noise1`, `noise2` | What data-driven selection does with pure noise |
| `gdm` vs `gdm_adips2025` | An outcome-definition change halves prevalence and miscalibrates an existing model |
| `site`, `booking_year` | Internal–external validation; temporal validation (2018–2022: 7,108 women, 1,118 GDM, 198 PE events; 2023–2024: 2,892 women, 540 GDM, 87 PE events) |
| Pre-eclampsia in the PlGF subset | 4,723 women with only 121 events: sample size limits for rare outcomes |

## Sample size check (pmsampsize, Riley criteria)

Run with the Python `pmsampsize` package (v0.1.0). Inputs assume anticipated C-statistics of 0.80 (GDM) and 0.78 (pre-eclampsia).

| Outcome | Candidate parameters | Minimum N | Minimum events | Driving criterion |
|---|---|---|---|---|
| GDM (prevalence 0.166) | 20 | 1,011 | 168 | Shrinkage ≥ 0.9 |
| Pre-eclampsia (prevalence 0.029) | 15 | 4,118 | 120 | Shrinkage ≥ 0.9 |

## Loading the data

**Stata**

```stata
import delimited "data/cpm_pregnancy_cohort.csv", clear
encode ethnicity, generate(eth)            // string -> labelled numeric
generate map = dbp + (sbp - dbp)/3         // mean arterial pressure
tabulate gdm
tabulate preeclampsia
misstable summarize
```

**R**

```r
d <- read.csv("data/cpm_pregnancy_cohort.csv")
d$ethnicity <- factor(d$ethnicity,
                      levels = c("European", "South Asian", "East Asian", "Pacific"))
d$map <- d$dbp + (d$sbp - d$dbp) / 3
table(d$gdm)
table(d$preeclampsia)
colMeans(is.na(d)) * 100
```

**Python**

```python
import pandas as pd
d = pd.read_csv("data/cpm_pregnancy_cohort.csv")
d["map"] = d["dbp"] + (d["sbp"] - d["dbp"]) / 3
print(d["gdm"].value_counts())
print(d["preeclampsia"].value_counts())
print((d.isna().mean() * 100).round(1))
```

## References

- **[AIHW, Diabetes: Australian facts]** Australian Institute of Health and Welfare. Diabetes: Australian facts — Gestational diabetes. https://www.aihw.gov.au/reports/diabetes/diabetes-australian-facts/contents/how-common-is-diabetes/gestational-diabetes
- **[AIHW, mothers and babies]** Australian Institute of Health and Welfare. Australia's mothers and babies — Diabetes during pregnancy. https://www.aihw.gov.au/reports/mothers-babies/australias-mothers-babies/contents/antenatal-period/diabetes-during-pregnancy
- **[Metzger 2010]** International Association of Diabetes and Pregnancy Study Groups Consensus Panel. IADPSG recommendations on the diagnosis and classification of hyperglycemia in pregnancy. Diabetes Care 2010;33:676–82.
- **[Sweeting 2025]** Sweeting A, Hare MJL, de Jersey SJ, et al. Australasian Diabetes in Pregnancy Society (ADIPS) 2025 consensus recommendations for the screening, diagnosis and classification of gestational diabetes. Med J Aust 2025;223(3):161–7. doi:10.5694/mja2.52696
- **[HAPO 2008]** HAPO Study Cooperative Research Group. Hyperglycemia and adverse pregnancy outcomes. N Engl J Med 2008;358:1991–2002.
- **[Giannakou 2019]** Giannakou K, Evangelou E, Yiallouros P, et al. Risk factors for gestational diabetes: an umbrella review of meta-analyses of observational studies. PLoS One 2019;14:e0215372.
- **[Bartsch 2016]** Bartsch E, Medcalf KE, Park AL, Ray JG. Clinical risk factors for pre-eclampsia determined in early pregnancy: systematic review and meta-analysis of large cohort studies. BMJ 2016;353:i1753.
- **[Wei 2015]** Wei J, Liu CX, Gong TT, Wu QJ, Wu L. Cigarette smoking during pregnancy and preeclampsia risk: a systematic review and meta-analysis of prospective studies. Oncotarget 2015. doi:10.18632/oncotarget.6190
- **[O'Gorman 2016]** O'Gorman N, Nicolaides KH, Poon LC. The use of ultrasound and other markers for early detection of preeclampsia. Womens Health (Lond) 2016;12:199–207.
- **[Wright 2019]** Wright D, Tan MY, O'Gorman N, et al. Predictive performance of the competing risk model in screening for preeclampsia. Am J Obstet Gynecol 2019;220:199.e1–13.
- **[Rolnik 2017]** Rolnik DL, Wright D, Poon LC, et al. Aspirin versus placebo in pregnancies at high risk for preterm preeclampsia (ASPRE). N Engl J Med 2017;377:613–22.
- **[Riley 2020]** Riley RD, Ensor J, Snell KIE, et al. Calculating the sample size required for developing a clinical prediction model. BMJ 2020;368:m441.
- **[Sisk 2023]** Sisk R, Sperrin M, Peek N, van Smeden M, Martin GP. Imputation and missing indicators for handling missing data in the development and deployment of clinical prediction models: a simulation study. Stat Methods Med Res 2023;32:1461–77.
- **[Morris 2019]** Morris TP, White IR, Crowther MJ. Using simulation studies to evaluate statistical methods. Stat Med 2019;38:2074–102.

## Licence and citation

Suggested licence: CC BY 4.0 for the data and MIT for the code. When the files are on GitHub, archive a release on Zenodo to get a DOI that others can cite.
