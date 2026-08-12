# Zino Health -- Individual Intervention Response Engine (Technical PoC)

## Purpose

This is a standalone technical proof of concept for Zino Health, built to
accompany a Business Finland funding application.

**This is not the Zino product. It is not an MVP.** It is a separate,
public, minimal demonstration of one core analytical capability, and it is
not integrated into and does not modify the existing Zino website or
repository.

## What this demonstrates

Zino estimates an individual's multi-signal response to a health
intervention from longitudinal data: it separates the intervention's
effect from concurrent confounders, characterizes a dose-response
relationship, estimates response timing, and reconstructs a personal
counterfactual ("what would this person's health have looked like without
the intervention?") -- while avoiding finding an effect when none exists.

## Experiment

We generate a synthetic 180-day daily health history for one person exposed
to a synthetic, fictional medication, **Medication A** (not a real drug):

- Days 1-60: no medication
- Days 61-120: Medication A, 25 mg
- Days 121-180: Medication A, 50 mg

Four outcomes are generated each day: resting heart rate, HRV, sleep
duration and a fatigue score. Each has its own known synthetic response to
Medication A, built into the data generator (`generate_data.py`) and never
given to the estimator:

| Outcome | Effect at 25 mg | Additional effect at 50 mg | Total at 50 mg | Response delay |
|---|---|---|---|---|
| Resting HR | +2.5 bpm | +2.5 bpm | +5.0 bpm | 3 days |
| HRV | -4.0 ms | -4.0 ms | -8.0 ms | 4 days |
| Sleep duration | -0.15 h | -0.20 h | -0.35 h | 2 days |
| Fatigue | +0.8 /10 | +0.7 /10 | +1.5 /10 | 5 days |

Effects do not appear as an instant step. Each one starts `delay` days
after its dose event and ramps in linearly over 6 days, approximating a
gradual physiological response.

Every outcome also responds to confounders unrelated to the medication:
illness, exercise load, alcohol, a small time trend, and autocorrelated
day-to-day noise. At least two illness episodes are generated; one is
deliberately placed a few days after the dose increase (around days
126-132 for the seed-8 demo patient), so a naive before/after comparison
cannot cleanly separate the medication's effect from a concurrent illness.

### The counterfactual

Because the patient is synthetic, the generator can also produce a **true
no-medication counterfactual**: the same illness, exercise, alcohol, trend
and noise, with the medication term set to zero. This is saved internally
and used only for grading -- the estimator never sees it. It lets us
directly check whether the fitted model's reconstruction of "no medication"
matches what actually would have happened.

## Why synthetic data

Synthetic histories provide the counterfactual ground truth that cannot
normally be observed in real patients. This lets us objectively measure:

- effect magnitude (does the estimate match the known effect?)
- dose-response (does the model distinguish 25 mg from 50 mg?)
- response timing (does the model recover roughly when the effect started?)
- counterfactual reconstruction (does the model's "no medication" story
  match the generator's actual "no medication" trajectory?)
- false-positive behavior (does the model stay quiet when there is truly
  no effect?)

## What this does NOT demonstrate

It does not establish clinical efficacy or prove causal treatment effects
in real-world patients. "Medication A" is fictional. No claim is made or
implied about any real drug, and no output should be read as a diagnosis,
a treatment recommendation, or medical advice.

## Method

`model.py` implements a transparent **individual intervention-response
estimator**: an OLS regression of one daily outcome on a ramped exposure
variable for each dose step, plus illness, exercise load, alcohol and a
linear time trend.

**Exposure representation.** Rather than an instantaneous step, exposure to
each dose is modeled as a ramp that rises linearly from 0 to 1 over 6 days,
starting `delay` days after the dose event. This lets a linear model
approximate a delayed, gradually onsetting response. The ramp *shape* (a
straight line over a fixed 6-day window) is a modeling assumption shared
with the data generator and documented here; the *delay* and the *effect
magnitude* are always estimated from data, never given to the model.

**Delay search.** For each outcome, the model is fit once per candidate
delay in a 0-10 day grid, and the delay with the lowest AIC is selected --
a standard grid search over a nuisance parameter.

**Inference.** Coefficients use HAC (Newey-West) robust standard errors,
appropriate for a single daily time series with autocorrelated residuals.
Because the delay is *chosen* by comparing 11 candidate models rather than
fixed in advance, a naive 95% CI from only the winning model would be too
narrow: some candidate would look "significant" by chance even when the
true effect is zero. Confidence intervals are therefore **Bonferroni-
corrected** for the size of the delay grid (alpha / 11). This matters in
practice: an early, uncorrected version of this estimator had a ~28%
false-positive rate on true-zero-effect data; after the correction, it is
close to the nominal 5% level (see Negative control results below). We
would rather report this fix than hide the issue.

**Dose-response.** The 25 mg exposure coefficient and the 50 mg exposure
coefficient are estimated jointly, so the model reports "effect of starting
25 mg" and "additional effect of increasing to 50 mg" separately for every
outcome. The combined 50 mg total effect and its CI use the covariance
between the two coefficients (`t_test("exposure_25 + exposure_50 = 0")`),
not a naive sum of two independent intervals.

**Counterfactual.** The fitted model is used to predict the outcome with
both exposure terms held at zero -- an *estimated* no-medication
trajectory, built entirely from the model, not from the known answer. This
is compared against the generator's true no-medication trajectory to
compute a counterfactual mean absolute error (MAE).

**Naive comparison.** A naive before/after estimate (mean outcome at each
dose level minus the previous level, ignoring every other variable) is
computed for comparison, to make the value of adjustment visible.

This estimator identifies an *estimated response* under the stated
modeling assumptions. It does not, and does not claim to, prove medical
causality or biological latency in real patients.

## Seed selection

The public demo patient uses **`seed = 8`** (`generate_data.DEFAULT_SEED`),
selected by scanning many seeds and keeping one where: (a) the estimator
recovers the correct sign for all four outcomes, (b) the average relative
error across outcomes is low, (c) the illness episode near the dose
increase visibly distorts the naive comparison for resting HR (naive +6.2
bpm vs. the known +5.0 bpm) while the adjusted estimate stays close (+4.4
bpm), and (d) all four 95% CIs contain their true effect. No result is
hardcoded into the UI; both the main-patient analysis and the negative
control are computed live from the generated data every time the app runs.

## Validation results (300 simulations + missing-data test)

Precomputed by `precompute_validation.py` using the real estimator (see
"Performance" below for why this is precomputed rather than run live).
Positive and opposite groups sample a different, heterogeneous true effect
per outcome per patient (not a fixed +5 bpm for everyone), so these numbers
reflect recovery of both **direction and magnitude** across varied patients,
not just recovery of one repeated constant.

**Positive-response group** (100 patients, canonical-direction effects,
magnitude randomized per patient and outcome):
- Effect MAE: 1.22 (pooled across outcomes with different units -- see the
  per-outcome scatter plot in the app for a fair comparison)
- Correct direction: 88.3%
- Dose-response recovery (sign of the 25→50 mg increment): 89.2%
- Median delay error: 2.0 days (search window: 0-10 days)

**Opposite-response group** (100 patients, direction flipped relative to
canonical, e.g. resting HR *decreases*, HRV *increases*):
- Effect MAE: 1.40
- Correct direction: 89.5%
- Dose-response recovery: 89.5%
- Median delay error: 2.0 days

**Null group** (100 patients, true effect = 0 for every outcome):
- Mean estimated effect: 0.13 (near zero, as expected)
- False-positive rate: 6.5% (close to the nominal 5%, after the Bonferroni
  correction described above)
- 95% CIs containing zero: 93.5%

**Missing-data stress test** (30 patients, complete data vs. 15% of daily
wearable observations randomly removed; medication event dates are always
kept):
- Effect MAE, complete data: 1.24
- Effect MAE, 15% missing: 1.29

### Honest limitation: response-timing precision

Delay recovery is real but modest: a median error of 2 days against a
0-10 day search window is meaningfully better than chance (~3.7 days
expected for a uniform random guess), but single-patient delay estimates
can be noisy, especially for lower-amplitude outcomes like sleep duration,
where the day-to-day signal is small relative to noise. We report this
plainly rather than overselling single-patient timing precision -- the
aggregate, cross-patient numbers above are the more reliable read on the
method's timing-recovery capability.

## Run locally

Requires Python 3.11+.

```bash
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python3 precompute_validation.py  # builds validation_cache.pkl (~15s)
streamlit run app.py
```

The app opens at `http://localhost:8501`. If `validation_cache.pkl` is
missing, the app still works -- it falls back to computing the 300-
simulation battery live on first load (slower, same estimator).

Run the test suite:

```bash
python3 tests.py
# or: python -m pytest tests.py -v
```

## Regenerating the validation cache

Whenever `generate_data.py` or `model.py` changes, regenerate the cache so
the numbers shown in the app (and in this README) stay accurate:

```bash
python3 precompute_validation.py
```

This is fully reproducible (fixed seeds) and takes about 15-20 seconds.

## Deploy (Streamlit Community Cloud)

1. Push this directory to its own public GitHub repository (separate from
   the main Zino website repository), including `validation_cache.pkl`.
2. Go to [share.streamlit.io](https://share.streamlit.io) and sign in.
3. Click **New app**, select the repository, branch, and set the main file
   path to `app.py`.
4. Click **Deploy**. Streamlit Cloud installs `requirements.txt`
   automatically.
5. The app will be available at a URL such as
   `https://zino-technical-poc.streamlit.app`.

No custom domain, database, authentication, or backend service is required.
Optionally, `poc.zinohealth.net` could later be pointed at this Streamlit
Cloud URL via a DNS CNAME, but this is not required for the PoC to
function.

## Performance

The 300-simulation validation battery and the missing-data stress test are
precomputed by `precompute_validation.py` and cached to
`validation_cache.pkl`, so the public demo loads instantly instead of
re-running ~300 regressions per outcome on every visitor. The main
patient's analysis (the "Run intervention analysis" button) always runs
live -- it is a single patient, four outcomes, 11 delay candidates each,
which completes in well under a second.

## Project structure

```
zino-technical-poc/
|-- app.py                     Single-page Streamlit demo
|-- generate_data.py           Synthetic data generator (known ground truth)
|-- model.py                   Intervention-response estimator + validation
|-- precompute_validation.py   Builds validation_cache.pkl
|-- validation_cache.pkl       Precomputed 300-sim + missing-data results
|-- requirements.txt
|-- README.md
`-- tests.py
```
