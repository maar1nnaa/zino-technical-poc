"""Individual intervention-response estimator.

A transparent, longitudinal OLS-based estimator that separates a synthetic
medication's dose-response effect (25 mg, then an additional effect at
50 mg) on four health outcomes from concurrent confounders (illness,
exercise, alcohol, a linear time trend), while also searching for each
outcome's response delay and reconstructing a personal counterfactual
("what would this outcome have looked like without the medication?").

This module never has access to the data generator's true effect
magnitudes or true delays -- it only receives the resulting DataFrame
columns (medication_dose, illness, exercise_load, alcohol, day, and one
outcome column at a time).

Model choice, briefly: exposure to each dose step is represented as a ramp
(0 -> 1 over a fixed number of days) that starts `delay` days after the
dose event, rather than an instantaneous step. This lets a linear model
approximate a delayed, gradually-onsetting physiological response. The
ramp *shape* (a straight line over a fixed number of days) is a modeling
assumption shared with the data generator and documented in the README; the
*delay* and the *effect magnitude* are estimated from data, never given to
the model. For each outcome, OLS is fit once per candidate delay (0-10
days) and the delay with the lowest AIC is selected -- a standard grid
search over a nuisance parameter. The reported coefficients and confidence
intervals use HAC (Newey-West) robust standard errors, appropriate for a
single daily time series with autocorrelated residuals.

Because the delay is chosen by searching 11 candidate models rather than
fixed in advance, a naive 95% CI computed only from the selected model would
be too narrow -- some candidate would look "significant" by chance even
under a true null effect. Confidence intervals are therefore Bonferroni-
corrected for the size of the delay grid (alpha / 11), which keeps the
negative-control false-positive rate close to its nominal level (see
run_full_validation's null scenario).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats as scipy_stats

from generate_data import (
    OUTCOMES,
    _ramp,
    generate_patient_data,
    inject_missingness,
    sample_validation_effects,
)

DELAY_GRID = range(0, 11)  # search window: 0-10 days, as specified
HAC_MAXLAGS = 7
FEATURE_ORDER = ["exposure_25", "exposure_50", "illness", "exercise_load", "alcohol", "time_trend"]


# ---------------------------------------------------------------------------
# Core per-outcome estimator
# ---------------------------------------------------------------------------
def _design_matrix(df: pd.DataFrame, exposure_25: np.ndarray, exposure_50: np.ndarray) -> pd.DataFrame:
    X = pd.DataFrame(
        {
            "exposure_25": exposure_25,
            "exposure_50": exposure_50,
            "illness": df["illness"].values,
            "exercise_load": df["exercise_load"].values,
            "alcohol": df["alcohol"].values,
            "time_trend": df["day"].values.astype(float),
        },
        index=df.index,
    )
    X = sm.add_constant(X, has_constant="add")
    return X[["const"] + FEATURE_ORDER]


def _bonferroni_ci(estimate: float, se: float, df_resid: float, n_candidates: int) -> tuple[float, float]:
    alpha_adj = 0.05 / n_candidates
    crit = scipy_stats.t.ppf(1 - alpha_adj / 2, df_resid)
    return (estimate - crit * se, estimate + crit * se)


def fit_outcome_model(
    df: pd.DataFrame,
    outcome: str,
    dose25_day: int,
    dose50_day: int,
    delay_grid=DELAY_GRID,
) -> dict:
    """Fit the intervention-response estimator for a single outcome column,
    searching over candidate response delays and selecting the best by AIC.
    """
    delay_grid = list(delay_grid)
    day_arr = df["day"].values.astype(float)
    y = df[outcome]
    valid = y.notna().values

    best_delay, best_aic = None, np.inf
    for d in delay_grid:
        exp25 = _ramp(day_arr, dose25_day, d)
        exp50 = _ramp(day_arr, dose50_day, d)
        X = _design_matrix(df, exp25, exp50)
        fit = sm.OLS(y[valid], X[valid]).fit()
        if fit.aic < best_aic:
            best_aic, best_delay = fit.aic, d

    exp25 = _ramp(day_arr, dose25_day, best_delay)
    exp50 = _ramp(day_arr, dose50_day, best_delay)
    X = _design_matrix(df, exp25, exp50)
    fit_hac = sm.OLS(y[valid], X[valid]).fit(cov_type="HAC", cov_kwds={"maxlags": HAC_MAXLAGS})

    n_candidates = len(delay_grid)
    df_resid = fit_hac.df_resid

    est_25 = float(fit_hac.params["exposure_25"])
    se_25 = float(fit_hac.bse["exposure_25"])
    ci_25 = _bonferroni_ci(est_25, se_25, df_resid, n_candidates)

    est_50 = float(fit_hac.params["exposure_50"])
    se_50 = float(fit_hac.bse["exposure_50"])
    ci_50 = _bonferroni_ci(est_50, se_50, df_resid, n_candidates)

    total_test = fit_hac.t_test("exposure_25 + exposure_50 = 0")
    total_est = float(np.asarray(total_test.effect).ravel()[0])
    total_se = float(np.asarray(total_test.sd).ravel()[0])
    ci_total = _bonferroni_ci(total_est, total_se, df_resid, n_candidates)

    counterfactual_X = _design_matrix(df, np.zeros_like(exp25), np.zeros_like(exp50))
    predicted_counterfactual = fit_hac.predict(counterfactual_X)

    return {
        "outcome": outcome,
        "estimated_effect_25": est_25,
        "ci_25": ci_25,
        "estimated_effect_50_additional": est_50,
        "ci_50_additional": ci_50,
        "estimated_total_50": total_est,
        "ci_total_50": ci_total,
        "estimated_delay": int(best_delay),
        "predicted_counterfactual": predicted_counterfactual,
        "n_obs": int(valid.sum()),
    }


def naive_dose_estimates(df: pd.DataFrame, outcome: str) -> dict:
    """Naive estimate: raw mean differences between dose periods, ignoring
    illness, exercise, alcohol and trend entirely.
    """
    m0 = df.loc[df["medication_dose"] == 0, outcome].mean()
    m25 = df.loc[df["medication_dose"] == 25, outcome].mean()
    m50 = df.loc[df["medication_dose"] == 50, outcome].mean()
    return {
        "naive_effect_25": float(m25 - m0),
        "naive_effect_50_additional": float(m50 - m25),
        "naive_total_50": float(m50 - m0),
    }


def analyze_patient(patient: dict, delay_grid=DELAY_GRID) -> dict:
    """Run the full estimator (all four outcomes) against one generated
    patient and grade it against that patient's known ground truth.
    """
    df = patient["observed"]
    results = {}
    for outcome in OUTCOMES:
        fit = fit_outcome_model(df, outcome, patient["dose25_day"], patient["dose50_day"], delay_grid)
        naive = naive_dose_estimates(df, outcome)
        true_eff = patient["true_effects"][outcome]
        true_delay = patient["true_delays"][outcome]
        cf_true = patient["counterfactual"][outcome].values
        cf_pred = fit["predicted_counterfactual"].values

        results[outcome] = {
            **fit,
            **naive,
            "true_effect_25": true_eff["effect_25"],
            "true_effect_50_additional": true_eff["effect_50_additional"],
            "true_total_50": true_eff["total_50"],
            "true_delay": true_delay,
            "delay_error": abs(fit["estimated_delay"] - true_delay),
            "error_total_50": abs(fit["estimated_total_50"] - true_eff["total_50"]),
            "counterfactual_true": cf_true,
            "counterfactual_pred": cf_pred,
            "counterfactual_mae": float(np.mean(np.abs(cf_pred - cf_true))),
        }
    return results


# ---------------------------------------------------------------------------
# Validation battery: positive / opposite / null scenarios
# ---------------------------------------------------------------------------
def _run_group(direction: int, n: int, base_seed: int, zero: bool, delay_grid=DELAY_GRID) -> pd.DataFrame:
    rows = []
    for i in range(n):
        seed = base_seed + i
        effect_rng = np.random.default_rng(seed + 10_000_000)
        effects = sample_validation_effects(effect_rng, direction=direction, zero=zero)
        patient = generate_patient_data(seed=seed, effects=effects)
        result = analyze_patient(patient, delay_grid=delay_grid)
        for outcome in OUTCOMES:
            r = result[outcome]
            rows.append(
                {
                    "seed": seed,
                    "outcome": outcome,
                    "true_effect_25": r["true_effect_25"],
                    "estimated_effect_25": r["estimated_effect_25"],
                    "true_effect_50_additional": r["true_effect_50_additional"],
                    "estimated_effect_50_additional": r["estimated_effect_50_additional"],
                    "true_total_50": r["true_total_50"],
                    "estimated_total_50": r["estimated_total_50"],
                    "ci_total_low": r["ci_total_50"][0],
                    "ci_total_high": r["ci_total_50"][1],
                    "true_delay": r["true_delay"],
                    "estimated_delay": r["estimated_delay"],
                }
            )
    return pd.DataFrame(rows)


def summarize_group(rows: pd.DataFrame, is_null: bool = False) -> dict:
    if is_null:
        contains_zero = (rows["ci_total_low"] <= 0) & (rows["ci_total_high"] >= 0)
        return {
            "n": int(len(rows)),
            "mean_estimated_effect": float(rows["estimated_total_50"].mean()),
            "false_positive_rate": float((~contains_zero).mean() * 100),
            "pct_ci_contains_zero": float(contains_zero.mean() * 100),
        }

    abs_err = (rows["estimated_total_50"] - rows["true_total_50"]).abs()
    correct_dir = np.sign(rows["estimated_total_50"]) == np.sign(rows["true_total_50"])
    delay_err = (rows["estimated_delay"] - rows["true_delay"]).abs()

    meaningful_increment = rows["true_effect_50_additional"].abs() > 0.05
    dose_dir_correct = np.sign(rows.loc[meaningful_increment, "estimated_effect_50_additional"]) == np.sign(
        rows.loc[meaningful_increment, "true_effect_50_additional"]
    )

    return {
        "n": int(len(rows)),
        "effect_mae": float(abs_err.mean()),
        "effect_median_ae": float(abs_err.median()),
        "correct_direction_pct": float(correct_dir.mean() * 100),
        "dose_response_recovery_pct": float(dose_dir_correct.mean() * 100) if len(dose_dir_correct) else float("nan"),
        "delay_mae": float(delay_err.mean()),
        "delay_median_ae": float(delay_err.median()),
    }


def run_full_validation(n_per_group: int = 100, delay_grid=DELAY_GRID) -> dict:
    positive_rows = _run_group(direction=1, n=n_per_group, base_seed=2_000, zero=False, delay_grid=delay_grid)
    opposite_rows = _run_group(direction=-1, n=n_per_group, base_seed=3_000, zero=False, delay_grid=delay_grid)
    null_rows = _run_group(direction=1, n=n_per_group, base_seed=4_000, zero=True, delay_grid=delay_grid)

    return {
        "positive": {"rows": positive_rows, "summary": summarize_group(positive_rows)},
        "opposite": {"rows": opposite_rows, "summary": summarize_group(opposite_rows)},
        "null": {"rows": null_rows, "summary": summarize_group(null_rows, is_null=True)},
    }


# ---------------------------------------------------------------------------
# Missing-data stress test
# ---------------------------------------------------------------------------
def run_missing_data_stress_test(n: int = 30, base_seed: int = 5_000, frac: float = 0.15, delay_grid=DELAY_GRID) -> dict:
    complete_errors: list[float] = []
    missing_errors: list[float] = []

    for i in range(n):
        seed = base_seed + i
        effect_rng = np.random.default_rng(seed + 10_000_000)
        effects = sample_validation_effects(effect_rng, direction=1, zero=False)
        patient = generate_patient_data(seed=seed, effects=effects)

        complete_result = analyze_patient(patient, delay_grid=delay_grid)
        complete_errors.extend(abs(complete_result[o]["error_total_50"]) for o in OUTCOMES)

        missing_patient = dict(patient)
        missing_patient["observed"] = inject_missingness(patient["observed"], frac=frac, seed=seed + 20_000_000)
        missing_result = analyze_patient(missing_patient, delay_grid=delay_grid)
        missing_errors.extend(abs(missing_result[o]["error_total_50"]) for o in OUTCOMES)

    return {
        "n_patients": n,
        "missing_frac": frac,
        "complete_mae": float(np.mean(complete_errors)),
        "missing_mae": float(np.mean(missing_errors)),
    }
