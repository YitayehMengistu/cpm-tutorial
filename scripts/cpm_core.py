"""Shared prediction workflow for the simulated pregnancy cohort.

Each call to fit_model learns imputation, spline knots and regression from
its own training data. The fitted object applies those choices to new rows.
"""
from dataclasses import asdict, dataclass
from pathlib import Path
import json

import numpy as np
import pandas as pd
from scipy.optimize import brentq, minimize
from scipy.special import expit, logit
from scipy.stats import norm, t
from sklearn.metrics import roc_auc_score

SEED = 2026
OUT = Path("outputs")
DATA = Path("data/cpm_pregnancy_cohort.csv")
OUTCOMES = ("gdm", "preeclampsia", "ogtt_2h")
ETHNICITIES = ("South Asian", "East Asian", "Pacific")
THRESHOLDS = {"gdm": (0.05, 0.10, 0.15, 0.20, 0.25),
              "preeclampsia": (0.01, 0.02, 0.03, 0.04, 0.05)}
SCALE = {"age": (30, 10), "bmi": (25, 5), "fpg_booking": (4.5, 1),
         "hba1c_booking": (30, 10), "map": (80, 10), "plgf_mom": (1, 1)}


def read_cohort():
    """Keep one row per pregnancy and derive mean arterial pressure."""
    data = pd.read_csv(DATA)
    if len(data) != 10000 or not data["id"].is_unique or data["id"].isna().any():
        raise ValueError("Use the original analysis CSV and check the working directory.")
    if data[list(OUTCOMES)].isna().any().any():
        raise ValueError("The teaching outcomes should be observed for every row.")
    data["map"] = data["dbp"] + (data["sbp"] - data["dbp"]) / 3
    return data


def candidate_columns(outcome, marker=False):
    """Specify candidates before looking at outcome associations."""
    if outcome == "preeclampsia":
        return ["age", "bmi", "map", "nulliparous", "prior_pe", "chronic_htn", "ivf"] + (
            ["plgf_mom"] if marker else [])
    if outcome in ("gdm", "ogtt_2h"):
        return ["age", "bmi", "fpg_booking", "parity_1", "parity_2",
                "eth_sa", "eth_ea", "eth_pacific", "prior_gdm", "family_hx_dm",
                "pcos_pmos"] + (["hba1c_booking"] if marker else [])
    raise ValueError(f"Unknown teaching outcome: {outcome}")


def booking_columns(data):
    """Build the same categorical indicators at development and scoring."""
    result = data.copy()
    result["nulliparous"] = (data["parity"] == 0).astype(int)
    for level in (1, 2):
        result[f"parity_{level}"] = (data["parity"] == level).astype(int)
    for name, level in zip(("eth_sa", "eth_ea", "eth_pacific"), ETHNICITIES):
        result[name] = (data["ethnicity"] == level).astype(int)
    return result


def auxiliary(data):
    """Fully observed booking variables for the regression imputer."""
    return np.column_stack([
        np.ones(len(data)), (data["age"] - 30) / 10,
        data["parity_1"], data["parity_2"], data["eth_sa"], data["eth_ea"],
        data["eth_pacific"], data["family_hx_dm"], data["chronic_htn"]
    ])


def rcs(values, knots):
    """One nonlinear basis column for a restricted cubic spline with three knots."""
    k1, k2, k3 = knots
    cube = lambda x: np.maximum(x, 0) ** 3
    return (cube(values - k1) - cube(values - k2) * (k3 - k1) / (k3 - k2)
            + cube(values - k3) * (k2 - k1) / (k3 - k2)) / (k3 - k1) ** 2


@dataclass
class Preprocessor:
    columns: list
    imputation: dict
    knots: dict

    def fill(self, data):
        frame = booking_columns(data)
        aux = auxiliary(frame)
        completed = {}
        for name in self.columns:
            values = frame[name].to_numpy(dtype=float).copy()
            missing = ~np.isfinite(values)
            if name in self.imputation:
                rule = self.imputation[name]
                values[missing] = np.clip(
                    aux[missing] @ np.asarray(rule["coefs"]), rule["min"], rule["max"]
                )
            if not np.all(np.isfinite(values)):
                raise ValueError(f"Missing {name}: use the prespecified deployment policy.")
            centre, spread = SCALE.get(name, (0, 1))
            completed[name] = (values - centre) / spread
        return completed

    def design(self, data):
        completed = self.fill(data)
        columns = [np.ones(len(data))]
        for name in self.columns:
            columns.append(completed[name])
            if name in self.knots:
                columns.append(rcs(completed[name], self.knots[name]))
        return np.column_stack(columns)

    def terms(self):
        terms = ["Intercept"]
        for name in self.columns:
            terms.append(name)
            if name in self.knots:
                terms.append(f"{name}_rcs")
        return terms


def fit_preprocessor(data, outcome, marker=False):
    columns = candidate_columns(outcome, marker)
    frame = booking_columns(data)
    aux = auxiliary(frame)
    imputation = {}
    for name in columns:
        if name not in ("bmi", "fpg_booking", "map", "hba1c_booking", "plgf_mom"):
            continue
        observed = frame[name].notna().to_numpy()
        values = frame.loc[observed, name].to_numpy(dtype=float)
        if len(values) <= aux.shape[1]:
            raise ValueError(f"Insufficient observed values to impute {name}.")
        beta = np.linalg.lstsq(aux[observed], values, rcond=None)[0]
        imputation[name] = {"coefs": beta.tolist(), "min": float(values.min()),
                            "max": float(values.max())}
    prep = Preprocessor(columns, imputation, {})
    filled = prep.fill(data)
    for name in ("age", "bmi"):
        knots = np.quantile(filled[name], [0.1, 0.5, 0.9])
        if np.all(np.diff(knots) > 0):
            prep.knots[name] = knots.tolist()
    return prep


def logistic_fit(x, y, offset=None):
    """Fit unpenalised logistic regression and return its covariance."""
    if len(np.unique(y)) < 2:
        raise ValueError("A binary fit needs events and non-events.")
    if offset is None:
        offset = np.zeros(len(y))
    beta = np.zeros(x.shape[1])
    for _ in range(40):
        lp = x @ beta + offset
        risk = expit(lp)
        weights = np.maximum(risk * (1 - risk), 1e-10)
        info = x.T @ (weights[:, None] * x)
        step = np.linalg.lstsq(info, x.T @ (y - risk), rcond=None)[0]
        if np.linalg.norm(step, ord=np.inf) < 1e-8:
            return beta, np.linalg.pinv(info)
        loss = np.logaddexp(0, lp).sum() - y @ lp
        for _ in range(18):
            candidate = beta + step
            updated = x @ candidate + offset
            new_loss = np.logaddexp(0, updated).sum() - y @ updated
            if new_loss <= loss + 1e-10:
                break
            step = step / 2
        beta = candidate
        if np.max(np.abs(beta)) > 60:
            raise ValueError("Possible separation. Inspect the design or try Firth with FLIC.")
    raise ValueError("The logistic fit did not converge.")


@dataclass
class Model:
    outcome: str
    prep: Preprocessor
    coef: np.ndarray
    covariance: np.ndarray
    sigma: float = 0
    df: int = 0

    def score(self, data):
        return self.prep.design(data) @ self.coef

    def predict(self, data):
        values = self.score(data)
        return values if self.outcome == "ogtt_2h" else expit(values)

    def prediction_scale(self, data):
        x = self.prep.design(data)
        variance = np.einsum("ij,jk,ik->i", x, self.covariance, x)
        return np.sqrt(self.sigma ** 2 + np.maximum(variance, 0))

    def save(self, path):
        values = {"outcome": self.outcome, "preprocessing": asdict(self.prep),
                  "units_and_scaling": SCALE, "terms": self.prep.terms(),
                  "coefficients": self.coef.tolist(), "covariance": self.covariance.tolist(),
                  "residual_sd": self.sigma, "residual_df": self.df}
        path.write_text(json.dumps(values, indent=2) + "\n", encoding="utf-8")

    def equation(self):
        se = np.sqrt(np.maximum(np.diag(self.covariance), 0))
        return pd.DataFrame({"term": self.prep.terms(), "coefficient": self.coef,
                             "standard_error": se, "lower_95": self.coef - 1.96 * se,
                             "upper_95": self.coef + 1.96 * se})


def fit_model(data, outcome, marker=False):
    prep = fit_preprocessor(data, outcome, marker)
    x = prep.design(data)
    y = data[outcome].to_numpy(dtype=float)
    if outcome != "ogtt_2h":
        coef, covariance = logistic_fit(x, y)
        return Model(outcome, prep, coef, covariance)
    coef, _, rank, _ = np.linalg.lstsq(x, y, rcond=None)
    df = len(y) - int(rank)
    sigma = np.sqrt(np.sum((y - x @ coef) ** 2) / df)
    return Model(outcome, prep, coef, sigma ** 2 * np.linalg.pinv(x.T @ x),
                 float(sigma), df)


def intercept_offset(y, lp):
    return brentq(lambda value: np.mean(expit(lp + value)) - np.mean(y), -45, 45)


def net_benefit(y, p, threshold):
    selected = p >= threshold
    odds = threshold / (1 - threshold)
    return float(np.mean(selected * y) - odds * np.mean(selected * (1 - y)))


def binary_metrics(y, p):
    y, p = np.asarray(y, dtype=float), np.clip(np.asarray(p), 1e-8, 1 - 1e-8)
    rate = y.mean()
    brier = np.mean((y - p) ** 2)
    result = {"n": len(y), "events": int(y.sum()), "observed_risk": rate,
              "mean_risk": p.mean(), "oe": rate / p.mean(), "brier": brier}
    if not 0 < rate < 1:
        return result | dict.fromkeys(
            ("auc", "cal_intercept", "cal_slope", "scaled_brier", "cox_snell_r2", "nagelkerke_r2"),
            np.nan)
    lp = logit(p)
    try:
        calibration = logistic_fit(np.column_stack([np.ones(len(y)), lp]), y)[0][1]
    except ValueError:
        calibration = np.nan
    null_loss = -(rate * np.log(rate) + (1 - rate) * np.log1p(-rate))
    loss = -np.mean(y * np.log(p) + (1 - y) * np.log1p(-p))
    cox = -np.expm1(2 * (loss - null_loss))
    return result | {"auc": roc_auc_score(y, p), "cal_intercept": intercept_offset(y, lp),
                     "cal_slope": calibration, "scaled_brier": 1 - brier / (rate * (1 - rate)),
                     "cox_snell_r2": cox, "nagelkerke_r2": cox / -np.expm1(-2 * null_loss)}


def continuous_metrics(y, p):
    y, p = np.asarray(y, dtype=float), np.asarray(p)
    residual = y - p
    slope = np.linalg.lstsq(np.column_stack([np.ones(len(p)), p]), y, rcond=None)[0][1]
    return {"n": len(y), "r2": 1 - np.mean(residual ** 2) / np.var(y),
            "mean_error": np.mean(residual), "cal_slope": slope,
            "rmse": np.sqrt(np.mean(residual ** 2)), "mae": np.mean(np.abs(residual))}


def save_table(name, value):
    OUT.mkdir(exist_ok=True)
    table = value if isinstance(value, pd.DataFrame) else pd.DataFrame(value)
    table.to_csv(OUT / f"{name}.csv", index=False)
    return table
