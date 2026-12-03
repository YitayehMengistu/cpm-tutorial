"""Validation, performance, and stability for the teaching benchmarks."""
import numpy as np
import pandas as pd
from scipy.special import expit, logit
from scipy.stats import t

from cpm_core import (OUT, SEED, THRESHOLDS, binary_metrics, continuous_metrics,
                      fit_model, intercept_offset, logistic_fit, net_benefit, rcs,
                      save_table)


def measure(y, p, outcome):
    return continuous_metrics(y, p) if outcome == "ogtt_2h" else binary_metrics(y, p)


def time_split(data):
    return data.loc[data.booking_year <= 2022].copy(), data.loc[data.booking_year >= 2023].copy()


def fixed_prediction_intervals(y, p, outcome, reps, seed=SEED):
    """Percentile intervals for evaluation of fixed predictions on new records."""
    y, p = np.asarray(y), np.asarray(p)
    rng = np.random.default_rng(seed)
    base = measure(y, p, outcome)
    rows = []
    for _ in range(reps):
        indices = rng.integers(len(y), size=len(y))
        rows.append(measure(y[indices], p[indices], outcome))
    simulated = pd.DataFrame(rows)
    return pd.DataFrame({"metric": list(base), "estimate": list(base.values()),
                         "lower_95": simulated.quantile(.025).reindex(base).to_numpy(),
                         "upper_95": simulated.quantile(.975).reindex(base).to_numpy()})


def internal_external(data, outcome, groups="site"):
    """Hold out each group and refit the entire pipeline using the other groups."""
    results = []
    for level in sorted(data[groups].unique()):
        training = data.loc[data[groups] != level]
        testing = data.loc[data[groups] == level]
        model = fit_model(training, outcome)
        risk = model.predict(testing)
        metrics = measure(testing[outcome], risk, outcome)
        row = {groups: level, **metrics}
        if groups == "site":
            primary = "rmse" if outcome == "ogtt_2h" else "auc"
            y = testing[outcome].to_numpy()
            rng = np.random.default_rng(SEED + int(level))
            samples = rng.integers(len(y), size=(200, len(y)))
            if primary == "rmse":
                draws = np.sqrt(np.mean((y[samples] - risk[samples]) ** 2, axis=1))
            else:
                from sklearn.metrics import roc_auc_score
                draws = [roc_auc_score(y[idc], risk[idc]) for idc in samples
                         if np.unique(y[idc]).size == 2]
            row[primary + "_within_variance"] = np.var(draws, ddof=1)
        results.append(row)
    return pd.DataFrame(results)


def summarize_sites(sites, outcome):
    """An illustrative random-effects synthesis of site performance."""
    metric = "rmse" if outcome == "ogtt_2h" else "auc"
    effect = sites[metric].to_numpy()
    within = sites[metric + "_within_variance"].to_numpy()
    if metric == "auc":
        within = within / (effect * (1 - effect)) ** 2
        effect = logit(effect)
    weights = 1 / within
    fixed = np.sum(weights * effect) / weights.sum()
    q = np.sum(weights * (effect - fixed) ** 2)
    c = weights.sum() - np.sum(weights ** 2) / weights.sum()
    tau2 = max(0, (q - (len(effect) - 1)) / c)
    combined_weight = 1 / (within + tau2)
    pooled = np.sum(combined_weight * effect) / combined_weight.sum()
    standard_error = 1 / np.sqrt(combined_weight.sum())
    inverse = expit if metric == "auc" else lambda value: value
    return {"metric": metric, "sites": len(effect), "estimate": inverse(pooled),
            "lower_95": inverse(pooled - 1.96 * standard_error),
            "upper_95": inverse(pooled + 1.96 * standard_error), "tau_squared_working_scale": tau2}


def bootstrap_pipeline(data, outcome, reps):
    """Bootstrap the full workflow and retain predictions on the original rows."""
    if reps < 10:
        raise ValueError("Use at least 10 full refits even for a quick test.")
    y = data[outcome].to_numpy()
    baseline = fit_model(data, outcome)
    original_p = baseline.predict(data)
    apparent = measure(y, original_p, outcome)
    rng = np.random.default_rng(SEED)
    rows, predictions = [], []
    for _ in range(reps):
        idx = rng.integers(len(data), size=len(data))
        sample = data.iloc[idx]
        boot_model = fit_model(sample, outcome)
        p = boot_model.predict(data)
        training = measure(y[idx], p[idx], outcome)
        testing = measure(y, p, outcome)
        rows.append({key: training[key] - testing[key] for key in apparent
                     if key not in ("n", "events", "observed_risk")})
        predictions.append(p)
    optimism = pd.DataFrame(rows).mean()
    summary = pd.DataFrame({"metric": optimism.index, "apparent": pd.Series(apparent).reindex(optimism.index),
                            "optimism": optimism, "corrected": pd.Series(apparent).reindex(optimism.index) - optimism})
    return summary.reset_index(drop=True), original_p, np.asarray(predictions)


def threshold_metrics(y, p, threshold):
    positive = p >= threshold
    events = y == 1
    tp, fp = (positive & events).sum(), (positive & ~events).sum()
    tn, fn = (~positive & ~events).sum(), (~positive & events).sum()
    divide = lambda numerator, denominator: numerator / denominator if denominator else np.nan
    return {"threshold": threshold, "sensitivity": divide(tp, tp + fn),
            "specificity": divide(tn, tn + fp), "ppv": divide(tp, tp + fp),
            "npv": divide(tn, tn + fn), "flagged_per_1000": 1000 * positive.mean(),
            "net_benefit": net_benefit(y, p, threshold)}


def decision_table(y, p, thresholds, reps):
    rng = np.random.default_rng(SEED)
    y, p = np.asarray(y), np.asarray(p)
    samples = rng.integers(len(y), size=(reps, len(y)))
    rows = []
    for threshold in thresholds:
        point = threshold_metrics(y, p, threshold)
        bootstrap = pd.DataFrame([threshold_metrics(y[i], p[i], threshold) for i in samples])
        for key in tuple(point):
            if key != "threshold":
                point[key + "_lower"] = bootstrap[key].quantile(.025)
                point[key + "_upper"] = bootstrap[key].quantile(.975)
        point["all"] = net_benefit(y, np.ones(len(y)), threshold)
        point["none"] = 0.0
        rows.append(point)
    return pd.DataFrame(rows)


def smooth_calibration(y, p, outcome, reps):
    """Spline calibration on a central score grid with pointwise bootstrap bands."""
    y, p = np.asarray(y), np.asarray(p)
    binary = outcome != "ogtt_2h"
    transformed = logit(np.clip(p, 1e-8, 1 - 1e-8)) if binary else p
    nodes = np.quantile(transformed, [.1, .5, .9])
    grid = np.linspace(*np.quantile(transformed, [.02, .98]), 70)
    design = lambda score: np.column_stack([np.ones(len(score)), score, rcs(score, nodes)])
    x, grid_x = design(transformed), design(grid)
    def fit(indices):
        if binary:
            value = logistic_fit(x[indices], y[indices])[0]
            return expit(grid_x @ value), expit(x @ value)
        value = np.linalg.lstsq(x[indices], y[indices], rcond=None)[0]
        return grid_x @ value, x @ value

    centre, fitted = fit(np.arange(len(y)))
    rng = np.random.default_rng(SEED)
    bands = []
    calibration_errors = []
    for _ in range(reps):
        indices = rng.integers(len(y), size=len(y))
        try:
            line, at_scores = fit(indices)
            bands.append(line)
            absolute = np.abs(at_scores[indices] - p[indices])
            calibration_errors.append([absolute.mean(), np.median(absolute), np.quantile(absolute, .9)])
        except ValueError:
            continue
    if not bands:
        raise ValueError("Calibration curves failed to fit. Check events and predictions.")
    error = np.abs(fitted - p)
    levels = np.quantile(calibration_errors, [.025, .975], axis=0)
    details = [
        {"metric": name, "estimate": estimate, "lower_95": levels[0, i], "upper_95": levels[1, i],
         "successful_draws": len(bands)}
        for i, (name, estimate) in enumerate(zip(("ici", "e50", "e90"),
                      (error.mean(), np.median(error), np.quantile(error, .9))))
    ]
    return pd.DataFrame({"predicted": expit(grid) if binary else grid,
                         "observed": centre, "lower": np.quantile(bands, .025, axis=0),
                         "upper": np.quantile(bands, .975, axis=0)}), details


def as_figure(name, draw):
    """Save the same figure as a portable SVG and close the plotting device."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    OUT.mkdir(exist_ok=True)
    with plt.rc_context({"figure.dpi": 115, "font.size": 10, "axes.spines.top": False,
                         "axes.spines.right": False, "svg.fonttype": "none"}):
        fig, ax = plt.subplots(figsize=(6.0, 3.8), layout="constrained")
        draw(ax)
        fig.savefig(OUT / f"{name}.svg")
        plt.close(fig)


def evaluate(data, outcome, reps):
    train, test = time_split(data)
    model = fit_model(train, outcome)
    y, p = test[outcome].to_numpy(), model.predict(test)
    name = f"{outcome}-temporal"
    metrics = fixed_prediction_intervals(y, p, outcome, reps)
    curve, calibration_metrics = smooth_calibration(y, p, outcome, reps)
    save_table(name + "-metrics", pd.concat([metrics, pd.DataFrame(calibration_metrics)], ignore_index=True))
    save_table(name + "-curves", curve)
    subgroup_rows = []
    for group in ("site", "ethnicity"):
        values = test[group].to_numpy()
        for level in np.unique(values):
            mask = values == level
            measured = measure(y[mask], p[mask], outcome)
            ci = fixed_prediction_intervals(y[mask], p[mask], outcome, reps, seed=SEED)
            fields = (("r2", "rmse", "mean_error", "cal_slope") if outcome == "ogtt_2h"
                      else ("auc", "oe", "cal_intercept", "cal_slope"))
            band = {f"{row.metric}_{bound}": getattr(row, bound)
                    for row in ci[ci.metric.isin(fields)].itertuples()
                    for bound in ("lower_95", "upper_95")}
            subgroup_rows.append({"group": group, "level": level, **measured, **band})
    save_table(name + "-subgroups", subgroup_rows)

    def draw_calibration(ax):
        low, high = curve["predicted"].min(), curve["predicted"].max()
        ax.plot([low, high], [low, high], linestyle="--", color="#747a83", label="Agreement")
        ax.fill_between(curve["predicted"], curve["lower"], curve["upper"], color="#90d2df", alpha=.55)
        ax.plot(curve["predicted"], curve["observed"], color="#007d91", label="Spline estimate")
        ax.set(xlabel="Predicted risk" if outcome != "ogtt_2h" else "Predicted glucose (mmol/L)",
               ylabel="Estimated observed outcome")
        ax.legend(frameon=False)

    as_figure(name + "-calibration", draw_calibration)
    if outcome == "ogtt_2h":
        scale = model.prediction_scale(test)
        critical = t.ppf(.975, model.df)
        interval = (y >= p - critical * scale) & (y <= p + critical * scale)
        rng = np.random.default_rng(SEED)
        coverage_draws = interval[rng.integers(len(y), size=(reps, len(y)))].mean(axis=1)
        save_table(name + "-coverage", [{"n": len(y), "coverage": interval.mean(),
            "lower_95": np.quantile(coverage_draws, .025), "upper_95": np.quantile(coverage_draws, .975),
            "mean_width_mmol_l": np.mean(2 * critical * scale)}])
        for cutoff in (8.5, 9.0):
            prob = t.sf((cutoff - p) / scale, model.df)
            key = f"{name}-decision-{int(cutoff * 10)}"
            curve = save_table(key, decision_table((y >= cutoff).astype(int), prob, THRESHOLDS["gdm"], reps))
            def draw_exceedance(ax):
                ax.plot(curve["threshold"], curve["net_benefit"], "o-", color="#007d91", label="Model")
                ax.fill_between(curve["threshold"], curve["net_benefit_lower"],
                                curve["net_benefit_upper"], color="#90d2df", alpha=.55)
                ax.plot(curve["threshold"], curve["all"], "--", color="#c26924", label="Offer to all")
                ax.axhline(0, linestyle=":", label="Offer to none")
                ax.set(xlabel="Threshold probability of exceeding glucose cut-off",
                       ylabel="Net benefit per person")
                ax.legend(frameon=False)
            as_figure(key, draw_exceedance)
        return
    decision = decision_table(y, p, THRESHOLDS[outcome], reps)
    save_table(name + "-decision", decision)

    def draw_net(ax):
        ax.plot(decision["threshold"], decision["net_benefit"], "o-", color="#007d91", label="Model")
        ax.fill_between(decision["threshold"], decision["net_benefit_lower"],
                        decision["net_benefit_upper"], color="#90d2df", alpha=.55)
        ax.plot(decision["threshold"], decision["all"], "--", color="#c26924", label="Offer to all")
        ax.axhline(0, linestyle=":", color="#475569", label="Offer to none")
        ax.set(xlabel="Risk threshold", ylabel="Net benefit per person")
        ax.legend(frameon=False)

    def draw_risk(ax):
        bins = np.linspace(0, 1, 26)
        ax.hist(p[y == 0], bins=bins, density=True, histtype="step", color="#007d91", label="No event")
        ax.hist(p[y == 1], bins=bins, density=True, histtype="step", color="#c26924", label="Event")
        ax.set(xlabel="Predicted risk", ylabel="Within-outcome density")
        ax.legend(frameon=False)

    as_figure(name + "-decision", draw_net)
    as_figure(name + "-risk", draw_risk)


def run_internal(data, outcome, reps):
    summary, base, samples = bootstrap_pipeline(data, outcome, reps)
    save_table(outcome + "-optimism", summary)
    sites = save_table(outcome + "-leave-site-out", internal_external(data, outcome))
    save_table(outcome + "-site-synthesis", [summarize_sites(sites, outcome)])
    save_table(outcome + "-leave-year-out", internal_external(data, outcome, "booking_year"))
    absolute = np.abs(samples - base)
    bounds = np.quantile(samples, [.025, .975], axis=0)
    results = {"outcome": outcome, "refits": reps, "mean_abs_difference": absolute.mean(),
               "median_interval_width": np.median(bounds[1] - bounds[0])}
    if outcome != "ogtt_2h":
        threshold = THRESHOLDS[outcome][1]
        results |= {"threshold": threshold,
                    "mean_decision_flip_fraction": np.mean((samples >= threshold) != (base >= threshold))}
        observed = data[outcome].to_numpy()
        curves = pd.DataFrame([[net_benefit(observed, p, t0) for t0 in THRESHOLDS[outcome]] for p in samples])
        save_table(outcome + "-decision-instability", [
            {"threshold": t0, "lower_refit": curves[j].quantile(.025),
             "median_refit": curves[j].median(), "upper_refit": curves[j].quantile(.975)}
            for j, t0 in enumerate(THRESHOLDS[outcome])
        ])
    save_table(outcome + "-stability", [results])
    order = np.argsort(base)
    shown = order[::max(1, len(order) // 420)]
    def draw(ax):
        ax.vlines(base[shown], bounds[0, shown], bounds[1, shown], color="#007d91", alpha=.28)
        ax.plot(base[order], base[order], color="#c26924")
        ax.set(xlabel="Original prediction", ylabel="Central 95% of refitted predictions")
    as_figure(outcome + "-instability", draw)
    y = data[outcome].to_numpy()
    def calibration_instability(ax):
        lines = [base, *samples[::max(1, reps // 16)]]
        for i, predicted in enumerate(reversed(lines)):
            line, _ = smooth_calibration(y, predicted, outcome, 1)
            ax.plot(line["predicted"], line["observed"],
                    color="#007d91" if i == len(lines) - 1 else "#8cafbf",
                    linewidth=2.0 if i == len(lines) - 1 else .8, alpha=.9)
        limits = np.quantile(base, [.02, .98])
        ax.plot(limits, limits, "--", color="#c26924")
        ax.set(xlabel="Predicted outcome", ylabel="Estimated observed outcome")
    as_figure(outcome + "-calibration-instability", calibration_instability)


def example_prediction(data, outcome, reps):
    original = fit_model(data, outcome)
    example = pd.DataFrame([{"age": 34, "bmi": 32, "ethnicity": "South Asian", "parity": 0,
        "family_hx_dm": 1, "prior_gdm": 0, "pcos_pmos": 0, "prior_pe": 0,
        "chronic_htn": 0, "ivf": 0, "map": 86, "hba1c_booking": 35, "fpg_booking": 4.9}])
    x = original.prep.design(example)[0]
    save_table(outcome + "-worked-equation",
               pd.DataFrame({"term": original.prep.terms(), "basis_value": x,
                             "coefficient": original.coef, "contribution": x * original.coef}))
    rng = np.random.default_rng(SEED)
    risks = [fit_model(data.iloc[rng.integers(len(data), size=len(data))], outcome).predict(example)[0]
             for _ in range(reps)]
    save_table(outcome + "-worked-example", [{"linear_predictor": original.score(example)[0],
        "prediction": original.predict(example)[0], "lower_refit": np.quantile(risks, .025),
        "upper_refit": np.quantile(risks, .975)}])


def external_update(data, outcome):
    train, test = time_split(data)
    model = fit_model(train, outcome)
    observed_years = test.booking_year.to_numpy()
    adaptation, evaluation = observed_years == 2023, observed_years == 2024
    original_y, lp = test[outcome].to_numpy(), model.score(test)
    rows = [{"validation": "locked model on 2023–2024", **measure(original_y, model.predict(test), outcome)}]
    targets = [outcome, "gdm_adips2025"] if outcome == "gdm" else [outcome]
    for target in targets:
        y = test[target].to_numpy()
        before = lp[evaluation] if outcome == "ogtt_2h" else expit(lp[evaluation])
        if outcome == "ogtt_2h":
            shifted = lp[evaluation] + np.mean(y[adaptation] - lp[adaptation])
            coef = np.linalg.lstsq(np.column_stack([np.ones(adaptation.sum()), lp[adaptation]]),
                                   y[adaptation], rcond=None)[0]
            recalibrated = coef[0] + coef[1] * lp[evaluation]
            sigma = np.std(y[adaptation] - coef[0] - coef[1] * lp[adaptation], ddof=2)
            save_table("ogtt_2h-updated-residual-sd", [{"training_period": 2023, "residual_sd": sigma}])
        else:
            shifted = expit(intercept_offset(y[adaptation], lp[adaptation]) + lp[evaluation])
            x = np.column_stack([np.ones(adaptation.sum()), lp[adaptation]])
            coef = logistic_fit(x, y[adaptation])[0]
            recalibrated = expit(coef[0] + coef[1] * lp[evaluation])
        for label, preds in [("locked on 2024", before), ("intercept updated on 2023", shifted),
                             ("intercept and slope updated on 2023", recalibrated)]:
            rows.append({"validation": f"{target} {label}", **measure(y[evaluation], preds, outcome)})
    save_table(outcome + "-external-update", rows)
