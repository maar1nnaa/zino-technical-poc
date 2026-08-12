"""Synthetic longitudinal health data generator.

Generates a 180-day daily health history for one synthetic person exposed to
a synthetic medication ("Medication A") that starts at 25 mg on day 61 and
increases to 50 mg on day 121. Four outcomes are generated: resting heart
rate, HRV, sleep duration and a fatigue score.

The data generating process (DGP) below is the single source of truth for
every "true" quantity used to grade the estimator in model.py:
  * true effect of starting 25 mg (per outcome)
  * true additional effect of increasing to 50 mg (per outcome)
  * true response delay (per outcome)
  * true no-medication counterfactual trajectory (per outcome)

model.py never reads any of these truths. It only ever sees the resulting
observed daily columns.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Timeline constants
# ---------------------------------------------------------------------------
N_DAYS = 180
DOSE25_DAY = 61
DOSE50_DAY = 121
RAMP_DAYS = 6  # effects reach full magnitude over this many days once they start

OUTCOMES = ["resting_hr", "hrv", "sleep_duration", "fatigue_score"]

OUTCOME_META = {
    "resting_hr": {"label": "Resting HR", "unit": "bpm", "baseline": 60.0, "decimals": 1},
    "hrv": {"label": "HRV", "unit": "ms", "baseline": 45.0, "decimals": 1},
    "sleep_duration": {"label": "Sleep duration", "unit": "hours", "baseline": 7.2, "decimals": 2},
    "fatigue_score": {"label": "Fatigue", "unit": "/10", "baseline": 3.0, "decimals": 2},
}

# Synthetic ("known answer") specification for the main demo patient. These
# numbers are never passed to the estimator -- they exist only so the
# generator can construct data with a known ground truth, and so the app can
# grade the estimator's recovery of that ground truth.
CANONICAL_EFFECTS = {
    "resting_hr": {"effect_25": 2.5, "effect_50_additional": 2.5, "delay": 3},
    "hrv": {"effect_25": -4.0, "effect_50_additional": -4.0, "delay": 4},
    "sleep_duration": {"effect_25": -0.15, "effect_50_additional": -0.20, "delay": 2},
    "fatigue_score": {"effect_25": 0.8, "effect_50_additional": 0.7, "delay": 5},
}

# Sign of the canonical (real-world-plausible) response direction, used to
# build "opposite-response" validation scenarios by flipping it.
CANONICAL_SIGN = {"resting_hr": 1, "hrv": -1, "sleep_duration": -1, "fatigue_score": 1}

# Plausible synthetic magnitude ranges for the *total* effect at 50 mg, used
# only when sampling heterogeneous validation patients (never for the main
# demo patient, which always uses CANONICAL_EFFECTS).
VALIDATION_EFFECT_RANGES = {
    "resting_hr": (1.0, 6.0),
    "hrv": (1.0, 10.0),
    "sleep_duration": (0.05, 0.6),
    "fatigue_score": (0.2, 2.5),
}

# How strongly each confounder moves each outcome, plus the noise process
# (sd = daily innovation scale, ar = day-to-day autocorrelation of noise).
CONFOUNDER_EFFECTS = {
    "resting_hr": {"illness": 6.0, "exercise": 0.30, "alcohol": 0.50, "trend": 0.010, "noise_sd": 2.0, "ar": 0.30},
    "hrv": {"illness": -8.0, "exercise": -0.40, "alcohol": -1.20, "trend": -0.005, "noise_sd": 4.0, "ar": 0.30},
    "sleep_duration": {"illness": -0.50, "exercise": 0.03, "alcohol": -0.15, "trend": -0.001, "noise_sd": 0.50, "ar": 0.20},
    "fatigue_score": {"illness": 2.5, "exercise": 0.15, "alcohol": 0.20, "trend": 0.003, "noise_sd": 0.70, "ar": 0.30},
}

OUTCOME_CLIP = {
    "resting_hr": (40.0, 110.0),
    "hrv": (10.0, 90.0),
    "sleep_duration": (3.0, 10.5),
    "fatigue_score": (0.0, 10.0),
}

# Reproducible seed chosen for the public-facing demo patient. See README for
# the selection procedure: the naive before/after comparison is meaningfully
# distorted by the illness episode near the dose increase, while the
# adjusted estimator still recovers each outcome's true effect closely (all
# four outcomes: correct sign, 95% CI containing the true total effect).
DEFAULT_SEED = 8


# ---------------------------------------------------------------------------
# Component generators
# ---------------------------------------------------------------------------
def _ramp(day_arr: np.ndarray, event_day: int, delay: int, ramp_days: int = RAMP_DAYS) -> np.ndarray:
    """0 before `event_day + delay`, then rises linearly to 1 over `ramp_days`."""
    t = day_arr - (event_day + delay)
    return np.clip(t / ramp_days, 0.0, 1.0)


def _ar1_noise(rng: np.random.Generator, n: int, sd: float, rho: float) -> np.ndarray:
    """Daily noise with first-order autocorrelation rho (realistic day-to-day
    persistence, e.g. a bad night tends to be followed by another)."""
    innovation_sd = sd * np.sqrt(max(1e-6, 1 - rho**2))
    eps = rng.normal(0, innovation_sd, n)
    noise = np.empty(n)
    noise[0] = rng.normal(0, sd)
    for t in range(1, n):
        noise[t] = rho * noise[t - 1] + eps[t]
    return noise


def _generate_illness(rng: np.random.Generator, day_arr: np.ndarray, dose50_day: int) -> tuple[np.ndarray, list[tuple[int, int]]]:
    """At least two illness episodes: one early/random, and one deliberately
    placed a few days after the dose increase -- a realistic confounder that
    lands close to a medication event and makes naive attribution harder.
    """
    n = len(day_arr)
    last_day = int(day_arr[-1])
    illness = np.zeros(n, dtype=int)
    windows: list[tuple[int, int]] = []

    start1 = int(rng.integers(12, 45))
    dur1 = int(rng.integers(4, 8))
    end1 = min(start1 + dur1 - 1, last_day)
    illness |= (day_arr >= start1) & (day_arr <= end1)
    windows.append((start1, end1))

    offset = int(rng.integers(5, 9))
    start2 = min(dose50_day + offset, last_day)
    dur2 = int(rng.integers(5, 8))
    end2 = min(start2 + dur2 - 1, last_day)
    illness |= (day_arr >= start2) & (day_arr <= end2)
    windows.append((start2, end2))

    return illness.astype(int), windows


def _generate_alcohol(rng: np.random.Generator, day_arr: np.ndarray) -> np.ndarray:
    """Weekly pattern: heavier alcohol use on Fridays/Saturdays."""
    dow = (day_arr - 1) % 7
    weekend = np.isin(dow, [4, 5])
    lam = np.where(weekend, 1.8, 0.3)
    return rng.poisson(lam).astype(float)


def _generate_exercise(rng: np.random.Generator, n_days: int, illness: np.ndarray) -> np.ndarray:
    """Autocorrelated exercise load, reduced on illness days."""
    drift = _ar1_noise(rng, n_days, sd=1.4, rho=0.4)
    load = 4.0 + drift
    load = np.clip(load, 0, None)
    load = load * (1 - 0.7 * illness)
    return np.round(np.clip(load, 0, 12), 2)


def sample_validation_effects(rng: np.random.Generator, direction: int = 1, zero: bool = False) -> dict:
    """Sample a heterogeneous per-patient effect specification for the
    validation battery. `direction=1` keeps the real-world-plausible sign
    (canonical direction), `direction=-1` reverses it. `zero=True` forces
    every outcome's true effect to exactly zero (negative control).
    """
    effects = {}
    for outcome in OUTCOMES:
        delay = CANONICAL_EFFECTS[outcome]["delay"]
        if zero:
            effects[outcome] = {"effect_25": 0.0, "effect_50_additional": 0.0, "delay": delay}
            continue
        lo, hi = VALIDATION_EFFECT_RANGES[outcome]
        total = float(rng.uniform(lo, hi)) * CANONICAL_SIGN[outcome] * direction
        effects[outcome] = {
            "effect_25": round(total * 0.5, 4),
            "effect_50_additional": round(total * 0.5, 4),
            "delay": delay,
        }
    return effects


# ---------------------------------------------------------------------------
# Main generator
# ---------------------------------------------------------------------------
def generate_patient_data(
    seed: int = DEFAULT_SEED,
    n_days: int = N_DAYS,
    dose25_day: int = DOSE25_DAY,
    dose50_day: int = DOSE50_DAY,
    effects: dict | None = None,
) -> dict:
    """Generate one synthetic patient: an observed trajectory (with the
    medication effect included) and a true no-medication counterfactual
    trajectory that shares every other component (illness, exercise,
    alcohol, trend, noise) exactly.
    """
    rng = np.random.default_rng(seed)
    day = np.arange(1, n_days + 1)
    dose = np.where(day >= dose50_day, 50, np.where(day >= dose25_day, 25, 0))

    illness, illness_windows = _generate_illness(rng, day, dose50_day)
    alcohol = _generate_alcohol(rng, day)
    exercise_load = _generate_exercise(rng, n_days, illness)

    if effects is None:
        effects = CANONICAL_EFFECTS

    dates = pd.Timestamp("2026-01-01") + pd.to_timedelta(day - 1, unit="D")

    base_columns = {
        "date": dates,
        "day": day,
        "medication_dose": dose,
        "dose25_active": (day >= dose25_day).astype(int),
        "dose50_active": (day >= dose50_day).astype(int),
        "illness": illness,
        "exercise_load": exercise_load,
        "alcohol": alcohol,
    }
    observed = dict(base_columns)
    counterfactual = dict(base_columns)

    true_effects_out = {}
    true_delays_out = {}

    for outcome in OUTCOMES:
        conf = CONFOUNDER_EFFECTS[outcome]
        eff = effects[outcome]
        baseline = OUTCOME_META[outcome]["baseline"]
        lo, hi = OUTCOME_CLIP[outcome]

        noise = _ar1_noise(rng, n_days, sd=conf["noise_sd"], rho=conf["ar"])
        confound = (
            conf["illness"] * illness
            + conf["exercise"] * exercise_load
            + conf["alcohol"] * alcohol
            + conf["trend"] * day
        )
        med_effect = eff["effect_25"] * _ramp(day, dose25_day, eff["delay"]) + eff[
            "effect_50_additional"
        ] * _ramp(day, dose50_day, eff["delay"])

        y_obs = np.clip(baseline + confound + med_effect + noise, lo, hi)
        y_cf = np.clip(baseline + confound + noise, lo, hi)

        observed[outcome] = np.round(y_obs, 3)
        counterfactual[outcome] = np.round(y_cf, 3)

        true_effects_out[outcome] = {
            "effect_25": eff["effect_25"],
            "effect_50_additional": eff["effect_50_additional"],
            "total_50": round(eff["effect_25"] + eff["effect_50_additional"], 4),
        }
        true_delays_out[outcome] = eff["delay"]

    return {
        "seed": seed,
        "observed": pd.DataFrame(observed),
        "counterfactual": pd.DataFrame(counterfactual),
        "true_effects": true_effects_out,
        "true_delays": true_delays_out,
        "illness_windows": illness_windows,
        "dose25_day": dose25_day,
        "dose50_day": dose50_day,
        "n_days": n_days,
    }


def inject_missingness(df: pd.DataFrame, outcome_cols=OUTCOMES, frac: float = 0.15, seed: int = 0) -> pd.DataFrame:
    """Randomly null out `frac` of daily wearable observations for the given
    outcome columns (medication/day/date columns are always kept intact).
    """
    rng = np.random.default_rng(seed)
    df = df.copy()
    for col in outcome_cols:
        mask = rng.random(len(df)) < frac
        df.loc[mask, col] = np.nan
    return df
