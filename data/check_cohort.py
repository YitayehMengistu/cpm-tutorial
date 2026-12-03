"""Quick checks of the simulated cohort against published ranges."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from sklearn.metrics import roc_auc_score

D = Path(__file__).resolve().parent.parent / "data"
df = pd.read_csv(D / "cpm_pregnancy_cohort.csv")
tr = pd.read_csv(D / "cpm_pregnancy_cohort_truth.csv")
d = df.merge(tr, on="id")

print("N =", len(d))
print("\n--- Outcome prevalence ---")
print("GDM IADPSG:", round(d.gdm.mean(), 3), " ADIPS2025:", round(d.gdm_adips2025.mean(), 3),
      " PE:", round(d.preeclampsia.mean(), 4), f"({d.preeclampsia.sum()} events)")
print("OGTT component exceedance: fasting>=5.1", round((d.ogtt_fasting >= 5.1).mean(), 3),
      " 1h>=10", round((d.ogtt_1h >= 10).mean(), 3), " 2h>=8.5", round((d.ogtt_2h >= 8.5).mean(), 3))
print("OGTT means: fasting", round(d.ogtt_fasting.mean(), 2), " 1h", round(d.ogtt_1h.mean(), 2),
      " 2h", round(d.ogtt_2h.mean(), 2), " sd2h", round(d.ogtt_2h.std(), 2))
print("\nGDM by year:\n", d.groupby("booking_year").gdm.mean().round(3).to_string())
print("\nGDM / PE by site:\n", d.groupby("site")[["gdm", "preeclampsia"]].mean().round(3).to_string())

print("\n--- Predictor distributions ---")
print("age mean", round(d.age.mean(), 1), " BMI median", d.bmi_true.median(),
      " BMI>=30", round((d.bmi_true >= 30).mean(), 3))
for v in ["family_hx_dm", "pcos_pmos", "ivf", "smoking_true", "chronic_htn"]:
    print(v, round(d[v].mean(), 3))
print("nulliparous", round((d.parity == 0).mean(), 3), " parity 2+", round((d.parity == 2).mean(), 3))
par = d.parity > 0
print("prior_gdm among parous", round(d.prior_gdm[par].mean(), 3),
      " prior_pe among parous", round(d.prior_pe[par].mean(), 3))
print("ethnicity:\n", d.ethnicity.value_counts(normalize=True).round(3).to_string())
print("SBP mean", round(d.sbp_true.mean(), 1), " DBP mean", round(d.dbp_true.mean(), 1),
      " MAP mean", round(d.map_true.mean(), 1))

print("\n--- Missingness (%) ---")
print((df.isna().mean() * 100).round(1)[lambda s: s > 0].to_string())

print("\n--- Crude relative risks for key factors ---")
def rr(outcome, mask):
    return round(d.loc[mask, outcome].mean() / d.loc[~mask, outcome].mean(), 2)
bmi_cat_normal = (d.bmi_true >= 18.5) & (d.bmi_true < 25)
print("GDM: obese vs normal RR", round(d.loc[d.bmi_true >= 30, "gdm"].mean() / d.loc[bmi_cat_normal, "gdm"].mean(), 2))
print("GDM: prior GDM RR", rr("gdm", d.prior_gdm == 1), " family hx RR", rr("gdm", d.family_hx_dm == 1),
      " PCOS RR", rr("gdm", d.pcos_pmos == 1), " South Asian RR", rr("gdm", d.ethnicity == "South Asian"))
print("GDM by age group:\n", d.groupby(pd.cut(d.age, [15, 24, 29, 34, 39, 47]), observed=True).gdm.mean().round(3).to_string())
print("PE: prior PE RR", rr("preeclampsia", d.prior_pe == 1), " chronic HTN RR", rr("preeclampsia", d.chronic_htn == 1),
      " nullip RR", rr("preeclampsia", d.parity == 0), " BMI>30 RR", rr("preeclampsia", d.bmi_true > 30),
      " IVF RR", rr("preeclampsia", d.ivf == 1), " smoking RR", rr("preeclampsia", d.smoking_true == 1),
      " age>40 RR", rr("preeclampsia", d.age > 40))

print("\n--- Discrimination of the TRUE risk (ceiling for any model) ---")
print("AUROC true GDM risk", round(roc_auc_score(d.gdm, d.true_risk_gdm), 3),
      "| mean true risk", round(d.true_risk_gdm.mean(), 3))
print("AUROC true PE risk", round(roc_auc_score(d.preeclampsia, d.true_risk_pe), 3),
      "| mean true risk", round(d.true_risk_pe.mean(), 4))

print("\n--- Continuous outcome: R2 of true linear predictor proxy ---")
m = smf.ols("ogtt_2h ~ bmi_true + age + C(ethnicity) + family_hx_dm + prior_gdm + pcos_pmos"
            " + C(parity) + fpg_booking_true + hba1c_booking_true", data=d).fit()
print("R2 (complete truth, linear BMI)", round(m.rsquared, 3))
