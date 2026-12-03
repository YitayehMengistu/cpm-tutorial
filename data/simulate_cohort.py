"""
simulate_cohort.py
------------------------------------------------------------------------------
Purpose : Create a HYPOTHETICAL (simulated) pregnancy cohort for teaching how to
          develop and validate clinical prediction models.
          - Common outcome : gestational diabetes (GDM), ~15%
          - Rare outcome   : pre-eclampsia (PE), ~3%
          - Continuous outcome: 2-hour OGTT glucose (ogtt_2h), for Part B

          NO REAL PATIENT DATA. Effect sizes were chosen to sit in the ranges
          reported in published literature (see README.md), but this is a
          teaching simulation, not an estimate of any real population.

Outputs : data/cpm_pregnancy_cohort.csv        (analysis file, with missing data)
          data/cpm_pregnancy_cohort_truth.csv  (true values + true risks; for
                                                teaching only - never model on it)

Run     : python simulate_cohort.py   (Python 3.11+, numpy, pandas)
Seed    : 2026  (same seed -> identical files)
------------------------------------------------------------------------------
"""

from pathlib import Path

import numpy as np
import pandas as pd

SEED = 2026
N = 10_000
OUT = Path(__file__).resolve().parent.parent / "data"
OUT.mkdir(parents=True, exist_ok=True)

rng = np.random.default_rng(SEED)


def expit(x):
    """Inverse logit: converts a linear predictor to a probability."""
    return 1.0 / (1.0 + np.exp(-x))


def bern(p):
    """Draw 0/1 outcomes with probability p."""
    return (rng.random(len(p)) < p).astype(int)


# ---------------------------------------------------------------------------
# 1. Structure: hospital site and booking year
# ---------------------------------------------------------------------------
site = rng.choice([1, 2, 3, 4, 5], size=N, p=[0.28, 0.24, 0.20, 0.16, 0.12])
booking_year = rng.integers(2018, 2025, size=N)  # 2018..2024 inclusive

# ---------------------------------------------------------------------------
# 2. Ethnicity (case-mix differs by site; "Pacific" is deliberately sparse)
# ---------------------------------------------------------------------------
eth_levels = np.array(["European", "South Asian", "East Asian", "Pacific"])
eth_mix = {
    1: [0.62, 0.20, 0.15, 0.03],
    2: [0.50, 0.30, 0.17, 0.03],
    3: [0.70, 0.12, 0.16, 0.02],
    4: [0.55, 0.25, 0.18, 0.02],
    5: [0.75, 0.08, 0.14, 0.03],
}
ethnicity = np.empty(N, dtype=object)
for s, probs in eth_mix.items():
    idx = np.where(site == s)[0]
    ethnicity[idx] = rng.choice(eth_levels, size=len(idx), p=probs)
sa = (ethnicity == "South Asian").astype(int)
ea = (ethnicity == "East Asian").astype(int)
pa = (ethnicity == "Pacific").astype(int)

# ---------------------------------------------------------------------------
# 3. Maternal characteristics at booking (time zero, before 16 weeks)
# ---------------------------------------------------------------------------
age = rng.normal(31.0 - 1.0 * sa + 1.5 * ea, 5.0)
age = np.clip(np.round(age), 16, 47)

p_nullip = expit(-0.25 - 0.13 * (age - 31))
nullip = bern(p_nullip)
p_two_plus = expit(-0.6 + 0.10 * (age - 31))
parity = np.where(nullip == 1, 0, np.where(rng.random(N) < p_two_plus, 2, 1))

log_bmi = (np.log(24.8) + 0.004 * (age - 31) + 0.03 * (parity > 0)
           - 0.02 * sa - 0.10 * ea + 0.20 * pa
           + 0.004 * (booking_year - 2018)
           + rng.normal(0, 0.21, N))
bmi = np.clip(np.round(np.exp(log_bmi), 1), 16.0, 60.0)

family_hx_dm = bern(expit(-1.6 + 0.6 * sa + 0.3 * ea + 0.8 * pa + 0.02 * (bmi - 25)))
pcos_pmos = bern(expit(-2.4 + 0.04 * (bmi - 25) + 0.4 * sa))
ivf = bern(expit(-3.4 + 0.10 * (age - 31) + 0.5 * nullip))
smoking = bern(expit(-2.3 - 0.06 * (age - 31) - 1.2 * sa - 1.5 * ea + 0.5 * pa))
chronic_htn = bern(expit(-4.6 + 0.07 * (age - 31) + 0.06 * (bmi - 25) + 0.6 * pa))

parous = (parity > 0).astype(int)
prior_gdm = parous * bern(expit(-2.9 + 0.08 * (bmi - 25) + 0.05 * (age - 31)
                                + 0.9 * sa + 0.6 * ea + 0.6 * pa
                                + 0.5 * family_hx_dm + 0.5 * pcos_pmos))
prior_pe = parous * bern(expit(-3.4 + 0.04 * (bmi - 25) + 1.8 * chronic_htn))

# Booking blood pressure (mmHg)
sbp = 110 + 0.55 * (bmi - 25) + 0.20 * (age - 31) + 14 * chronic_htn - 2 * ea + rng.normal(0, 9.5, N)
dbp = 68 + 0.40 * (sbp - 110) + 0.25 * (bmi - 25) + rng.normal(0, 6.0, N)
sbp = np.clip(np.round(sbp), 80, 180)
dbp = np.clip(np.round(dbp), 45, 115)
map_true = dbp + (sbp - dbp) / 3.0

# Booking glycaemia
fpg_booking = (4.45 + 0.028 * (bmi - 25) + 0.006 * (age - 31) + 0.08 * sa + 0.10 * ea
               + 0.06 * pa + 0.12 * prior_gdm + 0.05 * pcos_pmos + 0.04 * family_hx_dm
               + rng.normal(0, 0.33, N))
fpg_booking = np.clip(np.round(fpg_booking, 1), 3.4, 6.9)

hba1c_booking = (32 + 0.18 * (bmi - 25) + 0.06 * (age - 31) + 2.2 * sa + 1.2 * ea + 2.5 * pa
                 + 1.2 * prior_gdm + 3.0 * (fpg_booking - 4.45) + rng.normal(0, 2.6, N))
hba1c_booking = np.clip(np.round(hba1c_booking), 22, 47)

# First-trimester placental growth factor, multiple of the median (MoM)
plgf_mom = np.round(np.exp(rng.normal(0, 0.33, N)), 2)

# Pure noise variables (no true relation with any outcome)
noise1 = np.round(rng.normal(0, 1, N), 3)
noise2 = bern(np.full(N, 0.30))

# ---------------------------------------------------------------------------
# 4. GDM: generated from a latent glycaemic factor -> OGTT values at 24-28 wk
# ---------------------------------------------------------------------------
site_glyc = np.array([0.0, 0.0, 0.05, -0.05, 0.10, -0.10])[site]  # lab/case-mix shift

def bmi_effect(b):
    """True non-linear BMI effect on glycaemia: log shape + steeper above 30."""
    return 1.0 * np.log(b / 25.0) + 0.025 * np.maximum(b - 30.0, 0.0)

lp_glyc = (bmi_effect(bmi) + 0.030 * (age - 31) + 0.40 * sa + 0.30 * ea + 0.30 * pa
           + 0.25 * family_hx_dm + 0.80 * prior_gdm + 0.20 * pcos_pmos
           + 0.05 * (parity == 1) + 0.08 * (parity == 2)
           + 0.90 * (fpg_booking - 4.45) + 0.05 * (hba1c_booking - 32)
           + site_glyc + 0.05 * (booking_year - 2018))
SD_L = 0.55


def ogtt_from_latent(L, fpg, rng_):
    f0 = 4.27 + 0.55 * (fpg - 4.45) + 0.20 * L + rng_.normal(0, 0.25, L.shape)
    f1 = 6.70 + 1.25 * L + rng_.normal(0, 1.25, L.shape)
    f2 = 5.58 + 1.05 * L + rng_.normal(0, 1.05, L.shape)
    return f0, f1, f2


L = lp_glyc + rng.normal(0, SD_L, N)
ogtt_fasting, ogtt_1h, ogtt_2h = ogtt_from_latent(L, fpg_booking, rng)
ogtt_fasting = np.clip(np.round(ogtt_fasting, 1), 3.3, 6.9)
ogtt_1h = np.clip(np.round(ogtt_1h, 1), 3.5, 15.0)
ogtt_2h = np.clip(np.round(ogtt_2h, 1), 3.0, 11.0)

# IADPSG / ADIPS 2014 criteria (in use 2018-2024)
gdm = ((ogtt_fasting >= 5.1) | (ogtt_1h >= 10.0) | (ogtt_2h >= 8.5)).astype(int)
# ADIPS 2025 criteria (higher thresholds) - for outcome-definition teaching
gdm_adips2025 = ((ogtt_fasting >= 5.3) | (ogtt_1h >= 10.6) | (ogtt_2h >= 9.0)).astype(int)

# True probability of GDM given booking information (Monte Carlo over the
# latent and OGTT noise; this is what a perfect model would predict)
rng_mc = np.random.default_rng(SEED + 1)
MC = 2000
true_risk_gdm = np.empty(N)
for start in range(0, N, 500):
    sl = slice(start, min(start + 500, N))
    Lm = lp_glyc[sl, None] + rng_mc.normal(0, SD_L, (sl.stop - sl.start, MC))
    f0, f1, f2 = ogtt_from_latent(Lm, fpg_booking[sl, None], rng_mc)
    hit = (np.round(f0, 1) >= 5.1) | (np.round(f1, 1) >= 10.0) | (np.round(f2, 1) >= 8.5)
    true_risk_gdm[sl] = hit.mean(axis=1)

# ---------------------------------------------------------------------------
# 5. Pre-eclampsia (rare): logistic true model
# ---------------------------------------------------------------------------
site_pe = np.array([0.0, 0.0, 0.10, -0.10, 0.15, -0.05])[site]
lp_pe = (-4.62
         + 1.15 * nullip
         + 2.35 * prior_pe
         + 0.85 * chronic_htn
         + 0.069 * (map_true - 85)               # per 10 mmHg -> OR ~2.0
         + 0.033 * (bmi - 25)
         + 0.09 * np.maximum(age - 35, 0)         # threshold (non-linear) age effect
         + 0.55 * ivf
         - 0.40 * smoking                         # 'protective' association: not causal
         + 0.30 * pcos_pmos
         + 0.20 * sa - 0.15 * ea + 0.40 * pa
         - 1.30 * np.log(plgf_mom)                # per halving of PlGF MoM -> OR ~2.5
         + 0.35 * gdm                             # GDM is diagnosed AFTER time zero
         + site_pe)
true_risk_pe = expit(lp_pe)
preeclampsia = bern(true_risk_pe)

# ---------------------------------------------------------------------------
# 6. Missing data (in the analysis file only)
# ---------------------------------------------------------------------------
def make_missing(x, p_missing, rng_):
    x = x.astype(float).copy()
    x[rng_.random(len(x)) < p_missing] = np.nan
    return x

rng_m = np.random.default_rng(SEED + 2)
bmi_obs = make_missing(bmi, np.full(N, 0.03), rng_m)                      # MCAR 3%
smoking_obs = make_missing(smoking, np.full(N, 0.04), rng_m)              # MCAR 4%
bp_missing = rng_m.random(N) < 0.02                                       # MCAR 2%
sbp_obs = np.where(bp_missing, np.nan, sbp)
dbp_obs = np.where(bp_missing, np.nan, dbp)
fpg_obs = make_missing(fpg_booking,
                      expit(-2.4 + 0.6 * (site == 4) - 0.03 * (bmi - 25)), rng_m)   # MAR ~10%
p_hba1c_measured = expit(0.55 + 0.10 * (bmi - 25) + 0.8 * sa + 0.6 * ea + 0.8 * pa
                         + 1.0 * prior_gdm + 0.6 * family_hx_dm + 0.3 * (age >= 35))
hba1c_obs = np.where(rng_m.random(N) < p_hba1c_measured, hba1c_booking, np.nan)   # MAR ~25%
plgf_available = np.isin(site, [1, 2, 3]) & (booking_year >= 2020) & (rng_m.random(N) < 0.92)
plgf_obs = np.where(plgf_available, plgf_mom, np.nan)                    # by site & year

# ---------------------------------------------------------------------------
# 7. Assemble and save
# ---------------------------------------------------------------------------
ids = np.arange(1, N + 1)
analysis = pd.DataFrame({
    "id": ids,
    "site": site,
    "booking_year": booking_year,
    "age": age.astype(int),
    "ethnicity": ethnicity,
    "parity": parity,
    "bmi": bmi_obs,
    "family_hx_dm": family_hx_dm,
    "prior_gdm": prior_gdm,
    "prior_pe": prior_pe,
    "pcos_pmos": pcos_pmos,
    "ivf": ivf,
    "smoking": pd.Series(smoking_obs).astype("Int64"),
    "chronic_htn": chronic_htn,
    "sbp": pd.Series(sbp_obs).astype("Int64"),
    "dbp": pd.Series(dbp_obs).astype("Int64"),
    "fpg_booking": fpg_obs,
    "hba1c_booking": pd.Series(hba1c_obs).astype("Int64"),
    "plgf_mom": plgf_obs,
    "noise1": noise1,
    "noise2": noise2,
    "ogtt_fasting": ogtt_fasting,
    "ogtt_1h": ogtt_1h,
    "ogtt_2h": ogtt_2h,
    "gdm": gdm,
    "gdm_adips2025": gdm_adips2025,
    "preeclampsia": preeclampsia,
})
analysis.to_csv(OUT / "cpm_pregnancy_cohort.csv", index=False, na_rep="")

truth = pd.DataFrame({
    "id": ids,
    "bmi_true": bmi,
    "smoking_true": smoking,
    "sbp_true": sbp.astype(int),
    "dbp_true": dbp.astype(int),
    "map_true": np.round(map_true, 1),
    "fpg_booking_true": fpg_booking,
    "hba1c_booking_true": hba1c_booking.astype(int),
    "plgf_mom_true": plgf_mom,
    "true_risk_gdm": np.round(true_risk_gdm, 4),
    "true_risk_pe": np.round(true_risk_pe, 4),
})
truth.to_csv(OUT / "cpm_pregnancy_cohort_truth.csv", index=False)

print(f"Saved {len(analysis):,} rows to {OUT}")
print(f"GDM (IADPSG) prevalence: {gdm.mean():.3f}; GDM (ADIPS 2025): {gdm_adips2025.mean():.3f}")
print(f"Pre-eclampsia prevalence: {preeclampsia.mean():.3f} ({preeclampsia.sum()} events)")
