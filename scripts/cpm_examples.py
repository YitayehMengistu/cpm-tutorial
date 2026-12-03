"""Run each course example from the project folder. Outputs go to outputs/."""
from argparse import ArgumentParser
import math
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.special import expit
from scipy.stats import chi2, norm, skew
from threadpoolctl import threadpool_limits

from cpm_core import (OUT, OUTCOMES, SEED, THRESHOLDS, binary_metrics, booking_columns,
                      candidate_columns, fit_model, logistic_fit, net_benefit, read_cohort,
                      save_table)
from cpm_validation import (as_figure, evaluate, example_prediction, external_update,
                            run_internal, time_split)

BINARY = ("gdm", "preeclampsia")


def sample_size(data, outcome):
    """Use the Riley calculator on specified planning inputs."""
    from pmsampsize.pmsampsize import pmsampsize
    if outcome == "ogtt_2h":
        rows = []
        for anticipated in (.20, .25, .30):
            result = pmsampsize(type="c", parameters=14, rsquared=anticipated, intercept=6.22,
                                sd=1.45, shrinkage=.9, mmoe=1.1, noprint=True)
            rows.append({"assumed_r2": anticipated, "parameters": 14,
                         "minimum_n": result["sample_size"]})
        save_table(outcome + "-sample-size", rows)
        return

    prevalence = .166 if outcome == "gdm" else .029
    parameters = 20 if outcome == "gdm" else 15
    expected_auc = .80 if outcome == "gdm" else .78
    rows = []
    for auc in (expected_auc - .05, expected_auc, expected_auc + .05):
        result = pmsampsize(type="b", parameters=parameters, prevalence=prevalence,
                            cstatistic=auc, seed=SEED, shrinkage=.9, noprint=True)
        criteria = result["results_table"][:3]
        bound = max(criteria, key=lambda row: row[1])[0]
        rows.append({"assumed_auc": auc, "prevalence": prevalence, "parameters": parameters,
                     "cox_snell_r2": result["rsquared"], "minimum_n": result["sample_size"],
                     "expected_events_rounded_up": math.ceil(result["events"]),
                     "events_per_parameter": result["EPP"], "driving_criterion": bound})
    save_table(outcome + "-sample-size", rows)
    base = rows[1]
    r2 = base["cox_snell_r2"]
    cap = 1 - np.exp(2 * (prevalence * np.log(prevalence) + (1 - prevalence) * np.log1p(-prevalence)))
    factor = r2 / (r2 + .05 * cap)
    maximum = lambda n: math.floor(n * min((s - 1) * np.log1p(-r2 / s) for s in (.9, factor)))
    available = data.plgf_mom.notna()
    save_table(outcome + "-parameter-budget", [{"dataset": label, "n": len(subset),
               "events": int(subset[outcome].sum()), "maximum_parameters_under_assumptions": maximum(len(subset))}
               for label, subset in [("full cohort", data), ("PlGF available", data.loc[available])]])


def describe(data, outcome):
    variables = ["age", "bmi", "map", "fpg_booking", "hba1c_booking", "plgf_mom"]
    rows = []
    groups = [("all", data), ("no event", data.loc[data[outcome] == 0]),
              ("event", data.loc[data[outcome] == 1])]
    for label, subset in groups:
        for name in variables:
            x = subset[name]
            rows.append({"group": label, "variable": name, "category": "", "observed": x.count(),
                         "missing": x.isna().sum(), "median": x.median(),
                         "q1": x.quantile(.25), "q3": x.quantile(.75)})
        for name in ("ethnicity", "parity"):
            for value, count in subset[name].value_counts().items():
                rows.append({"group": label, "variable": name, "category": value,
                             "observed": count, "percent_of_group": 100 * count / len(subset)})
    save_table(outcome + "-table1", rows)
    save_table(outcome + "-flow", [{"stage": "supplied singleton pregnancies", "n": 10000},
                                   {"stage": "unique records with observed outcome", "n": len(data)},
                                   {"stage": "excluded at import checks", "n": 10000 - len(data)}])
    for group in ("site", "booking_year"):
        save_table(outcome + "-by-" + group, data.groupby(group)[outcome].agg(
            records="size", events="sum", prevalence="mean").reset_index())
    save_table(outcome + "-correlations", data[variables].corr(method="spearman").reset_index())
    def draw(ax):
        ax.hist(data.bmi.dropna(), bins=28, color="#007d91")
        ax.set(xlabel="Booking BMI (kg/m²)", ylabel="Observed records")
    as_figure("booking-bmi", draw)


def missing_and_pool(data, outcome, marker=False):
    """PMM sensitivity analysis for a model that expects complete predictors."""
    from statsmodels.imputation.mice import MICEData
    frame = booking_columns(data)
    names = candidate_columns(outcome, marker)
    missing = frame[names].isna()
    patterns = missing.astype(int).astype(str).agg("".join, axis=1)
    measured = list(dict.fromkeys(names + ["fpg_booking", "hba1c_booking", "plgf_mom"]))
    save_table(outcome + "-missing-columns", [
        {"predictor": col, "count_missing": int(frame[col].isna().sum()),
         "percent_missing": 100 * frame[col].isna().mean()} for col in measured
    ])
    save_table(outcome + "-missing-patterns",
               patterns.value_counts().rename_axis("pattern").reset_index(name="records"))
    m = max(20, math.ceil(100 * missing.any(axis=1).mean()))
    spec = fit_model(data, outcome, marker).prep
    variables = list(dict.fromkeys(names + ["booking_year", "site", outcome]))
    numeric = frame[variables].astype(float)
    # Hold the prespecified basis fixed across draws for coefficient pooling.
    np.random.seed(SEED)
    imputed = MICEData(numeric, k_pmm=5, perturbation_method="gaussian")
    imputed.update_all(5)
    estimates, variances, checks = [], [], []
    for draw in range(1, m + 1):
        imputed.update_all(1)
        completed = data.copy()
        absent = [name for name in names if missing[name].any()]
        for name in absent:
            completed[name] = imputed.data[name].to_numpy()
            assigned = completed.loc[missing[name].to_numpy(), name]
            checks.append({"imputation": draw, "predictor": name, "assigned_mean": assigned.mean(),
                           "observed_mean": data[name].mean(), "n_assigned": len(assigned)})
        x = spec.design(completed)
        y = data[outcome].to_numpy(dtype=float)
        if outcome == "ogtt_2h":
            beta, _, rank, _ = np.linalg.lstsq(x, y, rcond=None)
            covariance = np.linalg.pinv(x.T @ x) * np.sum((y - x @ beta) ** 2) / (len(y) - rank)
        else:
            beta, covariance = logistic_fit(x, y)
        estimates.append(beta)
        variances.append(np.diag(covariance))
    estimate = np.mean(estimates, axis=0)
    within, between = np.mean(variances, axis=0), np.var(estimates, axis=0, ddof=1)
    total = within + (1 + 1 / m) * between
    se = np.sqrt(total)
    save_table(outcome + "-imputation-checks", checks)
    save_table(outcome + "-pooled", pd.DataFrame({"term": spec.terms(), "imputations": m,
        "coefficient": estimate, "within": within, "between": between, "total_variance": total,
        "lower_95_normal": estimate - 1.96 * se, "upper_95_normal": estimate + 1.96 * se}))
    complete = data.loc[~missing.any(axis=1).to_numpy()]
    save_table(outcome + "-complete-case", [{"n": len(complete), "outcome_mean": complete[outcome].mean()}])


def describe_shape(data, outcome):
    model = fit_model(data, outcome)
    grid_rows = []
    for name in ("age", "bmi"):
        reference = data.iloc[[0]].copy()
        values = np.linspace(data[name].quantile(.05), data[name].quantile(.95), 60)
        frame = pd.concat([reference] * len(values), ignore_index=True)
        frame[name] = values
        for value, prediction in zip(values, model.predict(frame)):
            grid_rows.append({"predictor": name, "value": value, "prediction": prediction})
    shape = save_table(outcome + "-partial-effects", grid_rows)
    def draw(ax):
        values = shape[shape.predictor == "bmi"]
        ax.plot(values["value"], values["prediction"], color="#007d91")
        ax.set(xlabel="Booking BMI (kg/m²)", ylabel="Prediction at the fixed profile")
    as_figure(outcome + "-bmi-effect", draw)
    knots = []
    from cpm_core import SCALE
    for name, locations in model.prep.knots.items():
        centre, scale = SCALE[name]
        knots.append({"predictor": name, "knot1": locations[0] * scale + centre,
                      "knot2": locations[1] * scale + centre, "knot3": locations[2] * scale + centre,
                      "number_of_terms": 2})
    save_table(outcome + "-knots", knots)


def benchmark(data, outcome):
    model = fit_model(data, outcome)
    OUT.mkdir(exist_ok=True)
    model.save(OUT / f"{outcome}-model.json")
    save_table(outcome + "-coefficients", model.equation())
    x = model.prep.design(data)
    y = data[outcome].to_numpy()
    predicted = model.predict(data)
    diagnostics = {"n": len(y), "parameters_without_intercept": len(model.coef) - 1,
                   "condition_number": np.linalg.cond(x)}
    if outcome == "ogtt_2h":
        residual = y - predicted
        diagnostics |= {"residual_sd": model.sigma, "df": model.df}
        def residual_plot(ax):
            ax.scatter(predicted[::10], residual[::10], s=8, alpha=.36, color="#007d91")
            ax.axhline(0, color="#334155", linestyle="--")
            ax.set(xlabel="Predicted 2-hour glucose (mmol/L)", ylabel="Residual (mmol/L)")
        as_figure("ogtt_2h-residuals", residual_plot)
    else:
        w = (predicted * (1 - predicted))
        leverage = w * np.einsum("ij,jk,ik->i", x, model.covariance, x)
        diagnostics |= {"max_leverage": leverage.max(), **binary_metrics(y, predicted)}
    save_table(outcome + "-apparent", [diagnostics])


def glucose_distribution(data):
    values = data.ogtt_2h.to_numpy()
    model = fit_model(data, "ogtt_2h")
    x = model.prep.design(data)
    logged = np.log(values)
    b = np.linalg.lstsq(x, logged, rcond=None)[0]
    smear = np.mean(np.exp(logged - x @ b))
    save_table("ogtt_2h-distribution", [{"n": len(values), "mean": values.mean(), "sd": values.std(ddof=1),
            "skewness": skew(values, bias=False), "median": np.median(values),
            "smearing_factor": smear, "mean_back_transformed": np.mean(np.exp(x @ b) * smear)}])
    def draw(ax):
        ax.hist(values, bins=28, color="#007d91")
        ax.set(xlabel="2-hour oral glucose tolerance test (mmol/L)", ylabel="Records")
    as_figure("ogtt_2h-histogram", draw)


def truth_and_marker(data, outcome):
    train, test = time_split(data)
    p = fit_model(train, outcome).predict(test)
    y = test[outcome].to_numpy()
    truth = pd.read_csv(Path("data/cpm_pregnancy_cohort_truth.csv"), usecols=[
        "id", "true_risk_gdm" if outcome == "gdm" else "true_risk_pe"])
    key = "true_risk_gdm" if outcome == "gdm" else "true_risk_pe"
    merged = test[["id"]].merge(truth, on="id", validate="one_to_one")
    simulated = merged[key].to_numpy()
    save_table(outcome + "-truth-comparison", [
        {"prediction": "locked booking model", "mean_abs_difference_from_simulator": np.mean(np.abs(p-simulated)),
         **binary_metrics(y, p)},
        {"prediction": "simulator benchmark", "mean_abs_difference_from_simulator": 0,
         **binary_metrics(y, simulated)}
    ])
    if outcome == "gdm":
        pp = fit_model(train, outcome, marker=True).predict(test)
        threshold = THRESHOLDS[outcome][1]
        save_table("gdm-hba1c-added-value", [
            {"model": name, "net_benefit": net_benefit(y, pred, threshold), **binary_metrics(y, pred)}
            for name, pred in [("booking benchmark", p), ("plus HbA1c", pp)]
        ])


def validation_precision(outcome):
    """Transparent planning approximations with the stated distributional assumptions."""
    if outcome == "ogtt_2h":
        z = norm.ppf(.975)
        rows = []
        # Plan under normal residuals and a stated anticipated spread of predictions.
        for sigma in (1.2, 1.45, 1.7):
            mean_n = math.ceil((z * sigma / .10) ** 2)
            slope_n = 2 + math.ceil((z * sigma / (.10 * .85)) ** 2)
            correlation = np.sqrt(.30)
            delta = min(np.arctanh(np.sqrt(.35)) - np.arctanh(correlation),
                        np.arctanh(correlation) - np.arctanh(np.sqrt(.25)))
            r2_n = 3 + math.ceil((z / delta) ** 2)
            df = 2
            while max(np.sqrt(df / chi2.ppf(.025, df)),
                      np.sqrt(chi2.ppf(.975, df) / df)) > 1.10:
                df += 1
            sd_n = df + 2
            rows.append({"anticipated_residual_sd": sigma, "anticipated_score_sd": .85,
                         "anticipated_r2": .30, "n_mean_half_width_0_10": mean_n,
                         "n_slope_half_width_0_10": slope_n, "n_r2_half_width_0_05": r2_n,
                         "n_sd_multiplicative_error_1_10": sd_n,
                         "largest_approximate_n": max(mean_n, slope_n, r2_n, sd_n)})
    else:
        prevalence = .166 if outcome == "gdm" else .029
        # Approximate variance of log(O/E) with fixed E and binomial outcomes.
        rows = [{"prevalence": prevalence, "target_log_oe_half_width": h,
                 "minimum_n_for_oe_only": math.ceil(norm.ppf(.975) ** 2 * (1 - prevalence) / (prevalence * h ** 2))}
                for h in (.10, .20, .30)]
    save_table(outcome + "-validation-precision", rows)


def run(module, outcome=None, reps=500, trees=500, tune_repeats=2, refits=12):
    """Use the same module switches in each language tab."""
    from cpm_alternatives import run_comparison
    data = read_cohort()
    if module == "b02":
        glucose_distribution(data)
        return
    targets = OUTCOMES if module == "all" else ("ogtt_2h",) if module.startswith("b") else BINARY
    if outcome:
        if outcome not in targets:
            raise ValueError(f"{module} supports {', '.join(targets)}.")
        targets = (outcome,)
    for target in targets:
        print(f"{module.upper()} · {target}", flush=True)
        if module in ("all", "a03", "b01"):
            sample_size(data, target)
        if target in BINARY and module in ("all", "a04"):
            describe(data, target)
        if module in ("all", "a05"):
            missing_and_pool(data, target)
        if module in ("all", "a06"):
            describe_shape(data, target)
        if module in ("all", "a07", "b03"):
            benchmark(data, target)
        if module in ("a07", "b03"):
            missing_and_pool(data, target)
        if module in ("all", "a08", "b04"):
            run_comparison(data, target, trees, tune_repeats, refits)
        if module in ("all", "a09", "a11", "b05"):
            run_internal(data, target, reps)
        if module in ("all", "a10", "b06"):
            evaluate(data, target, reps)
            if target in BINARY:
                truth_and_marker(data, target)
        if target in BINARY and module in ("all", "a12"):
            example_prediction(data, target, reps)
        if module in ("all", "a13", "b07"):
            validation_precision(target)
            external_update(data, target)
        if target == "ogtt_2h" and module == "all":
            glucose_distribution(data)
        print(f"{module.upper()} · {target} finished. See outputs/.", flush=True)


def main(module=None):
    parser = ArgumentParser(description=__doc__)
    if module is None:
        parser.add_argument("module", choices=("all", "a03", "a04", "a05", "a06", "a07", "a08",
            "a09", "a10", "a11", "a12", "a13", "b01", "b02", "b03", "b04", "b05", "b06", "b07"))
    parser.add_argument("--outcome", choices=OUTCOMES)
    parser.add_argument("--reps", type=int, default=500, help="Number of full refits or interval draws")
    parser.add_argument("--trees", type=int, default=500, help="Trees per random forest")
    parser.add_argument("--tune-repeats", type=int, default=2)
    parser.add_argument("--refits", type=int, default=12, help="Ridge tuning stability repetitions")
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        run(module or args.module, args.outcome, args.reps, args.trees, args.tune_repeats, args.refits)
    print(f"Python {sys.version.split()[0]} | NumPy {np.__version__} | pandas {pd.__version__}")


if __name__ == "__main__":
    main()
