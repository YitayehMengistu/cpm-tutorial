"""Compare estimators on one locked chronological holdout."""
import json
import warnings

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.ensemble import (HistGradientBoostingClassifier, HistGradientBoostingRegressor,
                              RandomForestClassifier, RandomForestRegressor)
from sklearn.linear_model import ElasticNet, Lasso, LogisticRegression, QuantileRegressor, Ridge
from sklearn.model_selection import GridSearchCV, RepeatedKFold, RepeatedStratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import SplineTransformer, StandardScaler

from cpm_core import SEED, THRESHOLDS, fit_model, fit_preprocessor, intercept_offset, net_benefit, save_table
from cpm_validation import measure, time_split


class TrainingDesign(BaseEstimator, TransformerMixin):
    def __init__(self, outcome):
        self.outcome = outcome

    def fit(self, data, y=None):
        self.prep_ = fit_preprocessor(data, self.outcome)
        return self

    def transform(self, data):
        return self.prep_.design(data)[:, 1:]


def firth_flic(x, y):
    """Jeffreys-penalised logistic fit with intercept correction for prediction."""
    def likelihood(beta):
        lp = x @ beta
        p = expit(lp)
        w = np.maximum(p * (1 - p), 1e-12)
        info = x.T @ (w[:, None] * x)
        sign, determinant = np.linalg.slogdet(info)
        if sign != 1:
            raise ValueError("Firth's estimator needs a full-rank design.")
        leverage = w * np.einsum("ij,jk,ik->i", x, np.linalg.inv(info), x)
        adjusted = x.T @ (y - p + leverage * (.5 - p))
        loss = np.sum(np.logaddexp(0, lp) - y * lp) - .5 * determinant
        return loss, -adjusted

    result = minimize(likelihood, np.zeros(x.shape[1]), method="BFGS", jac=True,
                      options={"gtol": 1e-6, "maxiter": 250})
    if not result.success and np.max(np.abs(result.jac)) > 1e-4:
        raise ValueError(f"Firth fit did not converge: {result.message}")
    beta = result.x
    beta[0] = intercept_offset(y, x[:, 1:] @ beta[1:])
    return beta


def configs(outcome, trees):
    if outcome == "ogtt_2h":
        return {
            "ridge": (Ridge(), {"estimator__alpha": [.1, 1., 10.]}, True),
            "lasso": (Lasso(max_iter=4000), {"estimator__alpha": [.001, .01, .03]}, True),
            "elastic net": (ElasticNet(max_iter=4000), {"estimator__alpha": [.001, .01, .03]}, True),
            "random forest": (RandomForestRegressor(n_estimators=trees, random_state=SEED),
                              {"estimator__min_samples_leaf": [10, 30]}, False),
            "gradient boosting": (HistGradientBoostingRegressor(random_state=SEED),
                                  {"estimator__max_leaf_nodes": [7, 15]}, False)
        }
    return {
        "ridge": (LogisticRegression(max_iter=3000), {"estimator__C": [.03, .3, 3.]}, True),
        "lasso": (LogisticRegression(solver="saga", l1_ratio=1., max_iter=3000, random_state=SEED),
                  {"estimator__C": [.03, .3, 3.]}, True),
        "elastic net": (LogisticRegression(solver="saga", l1_ratio=.5,
                                           max_iter=3000, random_state=SEED),
                        {"estimator__C": [.03, .3, 3.]}, True),
        "random forest": (RandomForestClassifier(n_estimators=trees, random_state=SEED),
                          {"estimator__min_samples_leaf": [10, 30]}, False),
        "gradient boosting": (HistGradientBoostingClassifier(random_state=SEED),
                              {"estimator__max_leaf_nodes": [7, 15]}, False)
    }


def tune(train, outcome, candidate, repeats=2):
    estimator, grid, scaling = candidate
    steps = [("design", TrainingDesign(outcome))]
    if scaling:
        steps.append(("scale", StandardScaler()))
    steps.append(("estimator", estimator))
    binary = outcome != "ogtt_2h"
    splitter = RepeatedStratifiedKFold if binary else RepeatedKFold
    search = GridSearchCV(Pipeline(steps), grid,
                          cv=splitter(n_splits=5, n_repeats=repeats, random_state=SEED),
                          scoring="neg_log_loss" if binary else "neg_root_mean_squared_error",
                          error_score="raise")
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=FutureWarning, module="sklearn")
        search.fit(train, train[outcome])
    return search


def run_comparison(data, outcome, trees=500, repeats=2, tune_refits=12):
    train, test = time_split(data)
    y = test[outcome].to_numpy()
    binary = outcome != "ogtt_2h"
    benchmark = fit_model(train, outcome)
    rows = []
    def record(name, p, settings):
        row = {"method": name, "selected_settings": json.dumps(settings, sort_keys=True),
               **measure(y, p, outcome)}
        if binary:
            threshold = THRESHOLDS[outcome][1]
            row |= {"threshold": threshold, "net_benefit": net_benefit(y, p, threshold)}
        rows.append(row)

    record("prespecified regression", benchmark.predict(test), {})
    if binary:
        x_train = benchmark.prep.design(train)
        firth = firth_flic(x_train, train[outcome].to_numpy())
        record("Firth with FLIC", expit(benchmark.prep.design(test) @ firth), {})
        if outcome == "preeclampsia":
            subset = data.loc[data.plgf_mom.notna()]
            fit_subset, test_subset = time_split(subset)
            prep = fit_preprocessor(fit_subset, outcome, marker=True)
            firth_subset = firth_flic(prep.design(fit_subset), fit_subset[outcome].to_numpy())
            score = expit(prep.design(test_subset) @ firth_subset)
            save_table("preeclampsia-plgf-flic", [{"development_n": len(fit_subset),
                "development_events": int(fit_subset[outcome].sum()),
                **measure(test_subset[outcome], score, outcome)}])
    methods = configs(outcome, trees)
    if not binary:
        # An additive model with a separate spline basis for each continuous term.
        smooth = ColumnTransformer([
            ("spline", SplineTransformer(n_knots=5, knots="quantile", include_bias=False),
             [0, 2, 4])], remainder="passthrough")
        additive = Pipeline([("smooth", smooth), ("ridge", Ridge())])
        methods["additive spline"] = (additive, {"estimator__ridge__alpha": [.1, 1., 10.]}, False)
    for name, candidate in methods.items():
        model = tune(train, outcome, candidate, repeats)
        predictions = model.predict_proba(test)[:, 1] if binary else model.predict(test)
        record(name, predictions, model.best_params_)
    save_table(outcome + "-method-comparison", rows)

    if not binary:
        quantile = QuantileRegressor(quantile=.9, alpha=.001)
        quantile.fit(benchmark.prep.design(train)[:, 1:], train[outcome])
        p90 = quantile.predict(benchmark.prep.design(test)[:, 1:])
        error = test[outcome].to_numpy() - p90
        save_table("ogtt_2h-quantile", [{"target_quantile": .9, "coverage": np.mean(error <= 0),
            "mean_pinball_loss": np.mean(np.maximum(.9 * error, -.1 * error))}])

    if tune_refits:
        rng = np.random.default_rng(SEED)
        tuned = []
        for i in range(tune_refits):
            sample = train.iloc[rng.integers(len(train), size=len(train))].copy()
            # Copy the bootstrap draw at the person level. Group the repeated
            # copies so that the same pregnancy stays within a single fold.
            from sklearn.model_selection import GroupKFold
            estimator, grid, _ = configs(outcome, trees)["ridge"]
            pipe = Pipeline([("design", TrainingDesign(outcome)),
                             ("scale", StandardScaler()), ("estimator", estimator)])
            search = GridSearchCV(pipe, grid, cv=GroupKFold(n_splits=5),
                                  scoring="neg_log_loss" if binary else "neg_root_mean_squared_error",
                                  error_score="raise")
            search.fit(sample, sample[outcome], groups=sample["id"])
            p = search.predict_proba(test)[:, 1] if binary else search.predict(test)
            tuned.append({"refit": i + 1, **search.best_params_,
                          "mean_abs_change_from_benchmark": np.mean(np.abs(p - benchmark.predict(test)))})
        save_table(outcome + "-ridge-tuning-stability", tuned)
