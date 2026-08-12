"""Tests for the synthetic data generator and the individual intervention-
response estimator. Run with: python -m pytest tests.py -v  (or: python
tests.py)

Validation-battery tests use a small n (not the full 100-per-group used by
precompute_validation.py) so the suite runs quickly; they check that the
methodology behaves sensibly, not that it hits specific hardcoded numbers.
"""

import numpy as np

from generate_data import (
    CANONICAL_EFFECTS,
    DEFAULT_SEED,
    DOSE25_DAY,
    DOSE50_DAY,
    N_DAYS,
    OUTCOMES,
    generate_patient_data,
    inject_missingness,
    sample_validation_effects,
)
from model import (
    analyze_patient,
    fit_outcome_model,
    naive_dose_estimates,
    run_full_validation,
    run_missing_data_stress_test,
    summarize_group,
)

ZERO_EFFECTS = {o: {"effect_25": 0.0, "effect_50_additional": 0.0, "delay": CANONICAL_EFFECTS[o]["delay"]} for o in OUTCOMES}


def test_generates_180_days():
    patient = generate_patient_data(seed=DEFAULT_SEED)
    df = patient["observed"]
    assert len(df) == N_DAYS == 180
    assert list(df["day"]) == list(range(1, 181))


def test_medication_starts_day_61():
    patient = generate_patient_data(seed=DEFAULT_SEED)
    df = patient["observed"]
    assert DOSE25_DAY == 61
    assert (df.loc[df["day"] < 61, "medication_dose"] == 0).all()
    assert (df.loc[df["day"] >= 61, "medication_dose"] >= 25).all()


def test_dose_increases_day_121():
    patient = generate_patient_data(seed=DEFAULT_SEED)
    df = patient["observed"]
    assert DOSE50_DAY == 121
    assert (df.loc[(df["day"] >= 61) & (df["day"] < 121), "medication_dose"] == 25).all()
    assert (df.loc[df["day"] >= 121, "medication_dose"] == 50).all()


def test_all_four_outcomes_present():
    patient = generate_patient_data(seed=DEFAULT_SEED)
    df = patient["observed"]
    assert set(OUTCOMES) == {"resting_hr", "hrv", "sleep_duration", "fatigue_score"}
    for outcome in OUTCOMES:
        assert outcome in df.columns
        assert df[outcome].notna().any()


def test_known_effects_injected_exactly():
    # Two patients, identical seed, differing only in the effect spec: the
    # observed difference between them (for days at 50 mg, fully ramped)
    # must equal exactly the injected total effect, since every other
    # component (illness, exercise, alcohol, noise, trend) is identical.
    with_effect = generate_patient_data(seed=321, effects=CANONICAL_EFFECTS)
    without_effect = generate_patient_data(seed=321, effects=ZERO_EFFECTS)
    df_with = with_effect["observed"]
    df_without = without_effect["observed"]

    last_day = df_with["day"].max()
    for outcome in OUTCOMES:
        total_effect = CANONICAL_EFFECTS[outcome]["effect_25"] + CANONICAL_EFFECTS[outcome]["effect_50_additional"]
        diff = df_with.loc[df_with["day"] == last_day, outcome].iloc[0] - df_without.loc[df_without["day"] == last_day, outcome].iloc[0]
        assert abs(diff - total_effect) < 1e-6


def test_known_delays_injected():
    patient = generate_patient_data(seed=DEFAULT_SEED, effects=CANONICAL_EFFECTS)
    zero_patient = generate_patient_data(seed=DEFAULT_SEED, effects=ZERO_EFFECTS)
    df, df_zero = patient["observed"], zero_patient["observed"]

    for outcome in OUTCOMES:
        delay = CANONICAL_EFFECTS[outcome]["delay"]
        # Before the delay elapses, the medication contributes nothing:
        # observed and zero-effect trajectories must match exactly.
        pre_day = DOSE25_DAY + delay - 1
        assert pre_day >= DOSE25_DAY
        diff_before = df.loc[df["day"] == pre_day, outcome].iloc[0] - df_zero.loc[df_zero["day"] == pre_day, outcome].iloc[0]
        assert abs(diff_before) < 1e-6


def test_illness_episodes_exist():
    patient = generate_patient_data(seed=DEFAULT_SEED)
    assert len(patient["illness_windows"]) >= 2
    assert patient["observed"]["illness"].sum() > 0
    # the second episode is deliberately placed near the dose-50 event
    start2, _ = patient["illness_windows"][1]
    assert 0 < start2 - DOSE50_DAY <= 15


def test_counterfactual_contains_no_medication_effect():
    patient = generate_patient_data(seed=DEFAULT_SEED, effects=CANONICAL_EFFECTS)
    zero_patient = generate_patient_data(seed=DEFAULT_SEED, effects=ZERO_EFFECTS)
    cf = patient["counterfactual"]
    obs_zero = zero_patient["observed"]
    for outcome in OUTCOMES:
        assert np.allclose(cf[outcome].values, obs_zero[outcome].values)


def test_estimator_returns_dual_dose_estimates():
    patient = generate_patient_data(seed=DEFAULT_SEED)
    df = patient["observed"]
    fit = fit_outcome_model(df, "resting_hr", patient["dose25_day"], patient["dose50_day"])
    for key in ("estimated_effect_25", "estimated_effect_50_additional", "estimated_total_50"):
        assert np.isfinite(fit[key])
    assert fit["ci_25"][0] < fit["ci_25"][1]
    assert fit["ci_50_additional"][0] < fit["ci_50_additional"][1]
    assert fit["ci_total_50"][0] < fit["ci_total_50"][1]


def test_delay_estimator_returns_valid_range():
    patient = generate_patient_data(seed=DEFAULT_SEED)
    result = analyze_patient(patient)
    for outcome in OUTCOMES:
        assert 0 <= result[outcome]["estimated_delay"] <= 10


def test_null_effect_scenario_runs():
    patient = generate_patient_data(seed=999, effects=ZERO_EFFECTS)
    for outcome in OUTCOMES:
        assert patient["true_effects"][outcome]["total_50"] == 0.0
    result = analyze_patient(patient)
    for outcome in OUTCOMES:
        assert result[outcome]["true_total_50"] == 0.0
        assert np.isfinite(result[outcome]["estimated_total_50"])


def test_naive_estimate_computed_from_data():
    patient = generate_patient_data(seed=DEFAULT_SEED)
    df = patient["observed"]
    naive = naive_dose_estimates(df, "resting_hr")
    m0 = df.loc[df["medication_dose"] == 0, "resting_hr"].mean()
    m50 = df.loc[df["medication_dose"] == 50, "resting_hr"].mean()
    assert np.isclose(naive["naive_total_50"], m50 - m0)


def test_validation_runs_across_three_groups():
    validation = run_full_validation(n_per_group=6)
    assert set(validation.keys()) == {"positive", "opposite", "null"}
    for name, group in validation.items():
        assert len(group["rows"]) == 6 * len(OUTCOMES)
        assert isinstance(group["summary"], dict)


def test_estimates_not_hardcoded():
    patient_a = generate_patient_data(seed=101)
    patient_b = generate_patient_data(seed=202)
    result_a = analyze_patient(patient_a)
    result_b = analyze_patient(patient_b)
    differing = any(
        abs(result_a[o]["estimated_total_50"] - result_b[o]["estimated_total_50"]) > 1e-6 for o in OUTCOMES
    )
    assert differing, "estimates should vary with the underlying data, not be fixed constants"


def test_average_performance_sensible():
    rows = run_full_validation(n_per_group=15)["positive"]["rows"]
    summary = summarize_group(rows)
    assert summary["correct_direction_pct"] > 60  # meaningfully better than a coin flip
    assert summary["effect_mae"] < 5.0


def test_null_false_positive_sensible():
    null_rows = run_full_validation(n_per_group=15)["null"]["rows"]
    summary = summarize_group(null_rows, is_null=True)
    # Bonferroni-corrected CIs should keep false positives well below a
    # naive, uncorrected rate (which empirically runs ~28% for this design).
    assert summary["false_positive_rate"] < 20
    assert abs(summary["mean_estimated_effect"]) < 2.0


def test_missing_data_stress_test_runs():
    result = run_missing_data_stress_test(n=5)
    assert result["n_patients"] == 5
    assert np.isfinite(result["complete_mae"])
    assert np.isfinite(result["missing_mae"])
    assert result["complete_mae"] >= 0
    assert result["missing_mae"] >= 0


def test_inject_missingness_preserves_medication_column():
    patient = generate_patient_data(seed=DEFAULT_SEED)
    df_missing = inject_missingness(patient["observed"], frac=0.15, seed=1)
    assert df_missing["medication_dose"].isna().sum() == 0
    assert df_missing["day"].isna().sum() == 0
    assert any(df_missing[o].isna().sum() > 0 for o in OUTCOMES)


def test_sample_validation_effects_zero_and_direction():
    rng = np.random.default_rng(1)
    zero = sample_validation_effects(rng, direction=1, zero=True)
    for outcome in OUTCOMES:
        assert zero[outcome]["effect_25"] == 0.0
        assert zero[outcome]["effect_50_additional"] == 0.0

    rng_pos = np.random.default_rng(2)
    positive = sample_validation_effects(rng_pos, direction=1, zero=False)
    rng_opp = np.random.default_rng(2)
    opposite = sample_validation_effects(rng_opp, direction=-1, zero=False)
    for outcome in OUTCOMES:
        pos_total = positive[outcome]["effect_25"] + positive[outcome]["effect_50_additional"]
        opp_total = opposite[outcome]["effect_25"] + opposite[outcome]["effect_50_additional"]
        assert np.sign(pos_total) == -np.sign(opp_total)


if __name__ == "__main__":
    tests = [obj for name, obj in list(globals().items()) if name.startswith("test_")]
    failures = 0
    for test in tests:
        try:
            test()
            print(f"PASS  {test.__name__}")
        except AssertionError as exc:
            failures += 1
            print(f"FAIL  {test.__name__}: {exc}")
    print(f"\n{len(tests) - failures}/{len(tests)} passed")
    if failures:
        raise SystemExit(1)
