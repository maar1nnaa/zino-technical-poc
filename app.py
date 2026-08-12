"""Zino Health -- Individual Intervention Response Engine (Technical PoC).

Standalone Streamlit demo. Not the Zino product. Not an MVP. Demonstrates
whether longitudinal synthetic health data can recover an individual's
multi-signal response to an intervention (a synthetic medication, "Medication
A"), including its dose-response relationship and response timing, while
separating that response from concurrent confounders (illness, exercise,
alcohol, a time trend) -- and whether the estimator avoids finding an effect
when none exists.
"""

import os
import pickle

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from generate_data import (
    CANONICAL_EFFECTS,
    DEFAULT_SEED,
    DOSE25_DAY,
    DOSE50_DAY,
    N_DAYS,
    OUTCOME_META,
    OUTCOMES,
    generate_patient_data,
)
from model import analyze_patient, run_full_validation, run_missing_data_stress_test

GREEN = "#0B4433"
GREEN_SOFT = "#E8F0EC"
RED = "#B23A2E"
RED_SOFT = "#F7E9E7"
INK = "#1A1A1A"
MUTED = "#5B6560"
BORDER = "#E1E4E1"
BG = "#FDFDFC"

NEGATIVE_CONTROL_SEED = 555
NEGATIVE_CONTROL_EFFECTS = {
    outcome: {"effect_25": 0.0, "effect_50_additional": 0.0, "delay": CANONICAL_EFFECTS[outcome]["delay"]}
    for outcome in OUTCOMES
}

VALIDATION_CACHE_PATH = "validation_cache.pkl"

st.set_page_config(
    page_title="Zino Health -- Individual Intervention Response Engine",
    page_icon=None,
    layout="centered",
    initial_sidebar_state="collapsed",
)

st.markdown(
    f"""
    <style>
    #MainMenu {{visibility: hidden;}}
    footer {{visibility: hidden;}}
    header {{visibility: hidden;}}
    [data-testid="stSidebar"] {{display: none;}}

    html, body, [class*="css"] {{
        font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Helvetica, Arial, sans-serif;
    }}
    .stApp {{
        background-color: {BG};
        color: {INK};
    }}
    .block-container {{
        max-width: 820px;
        padding-top: 2.5rem;
        padding-bottom: 3rem;
    }}
    h1, h2, h3, h4 {{
        color: {INK};
        font-weight: 600;
    }}
    .zino-poc-label {{
        color: {MUTED};
        font-size: 0.98rem;
        font-weight: 500;
        margin: -0.3rem 0 0.6rem 0;
    }}
    .zino-question {{
        font-size: 1.12rem;
        font-weight: 500;
        color: {INK};
        margin: 0.6rem 0 0.75rem 0;
        line-height: 1.5;
    }}
    .zino-tag {{
        display: inline-block;
        background-color: {GREEN_SOFT};
        color: {GREEN};
        font-size: 0.78rem;
        font-weight: 600;
        letter-spacing: 0.03em;
        text-transform: uppercase;
        padding: 0.25rem 0.65rem;
        border-radius: 4px;
        margin-bottom: 0.9rem;
    }}
    .zino-lede {{
        color: {MUTED};
        font-size: 0.96rem;
        line-height: 1.55;
        max-width: 680px;
    }}
    .zino-card {{
        background-color: #FFFFFF;
        border: 1px solid {BORDER};
        border-radius: 8px;
        padding: 1.1rem 1.3rem;
        margin: 0.6rem 0 1rem 0;
    }}
    .zino-card-row {{
        display: flex;
        justify-content: space-between;
        flex-wrap: wrap;
        gap: 1.4rem;
    }}
    .zino-field-label {{
        color: {MUTED};
        font-size: 0.76rem;
        text-transform: uppercase;
        letter-spacing: 0.03em;
        margin-bottom: 0.15rem;
    }}
    .zino-field-value {{
        color: {INK};
        font-size: 1.0rem;
        font-weight: 600;
    }}
    .zino-timeline {{
        display: flex;
        flex-wrap: wrap;
        gap: 0.6rem;
        margin: 0.7rem 0 1rem 0;
    }}
    .zino-timeline-item {{
        flex: 1 1 150px;
        background-color: #FFFFFF;
        border: 1px solid {BORDER};
        border-top: 3px solid {GREEN};
        border-radius: 6px;
        padding: 0.65rem 0.8rem;
    }}
    .zino-timeline-item.illness {{
        border-top: 3px solid {RED};
    }}
    .zino-timeline-day {{
        color: {MUTED};
        font-size: 0.74rem;
        text-transform: uppercase;
        letter-spacing: 0.03em;
        margin-bottom: 0.2rem;
    }}
    .zino-timeline-desc {{
        color: {INK};
        font-size: 0.88rem;
        font-weight: 600;
        line-height: 1.3;
    }}
    .zino-note {{
        color: {MUTED};
        font-size: 0.85rem;
        font-style: italic;
        margin: 0.2rem 0 0.9rem 0;
    }}
    .zino-result-card {{
        background-color: #FFFFFF;
        border: 1px solid {BORDER};
        border-left: 4px solid {GREEN};
        border-radius: 6px;
        padding: 1.0rem 1.2rem;
        text-align: center;
    }}
    .zino-result-label {{
        color: {MUTED};
        font-size: 0.78rem;
        text-transform: uppercase;
        letter-spacing: 0.03em;
        margin-bottom: 0.3rem;
    }}
    .zino-result-value {{
        color: {GREEN};
        font-size: 1.5rem;
        font-weight: 700;
        line-height: 1.1;
    }}
    .zino-result-sub {{
        color: {MUTED};
        font-size: 0.78rem;
        margin-top: 0.35rem;
    }}
    .zino-caption {{
        color: {MUTED};
        font-size: 0.88rem;
        line-height: 1.5;
    }}
    .zino-section-title {{
        margin-top: 2.2rem;
        margin-bottom: 0.2rem;
    }}
    .zino-subsection-title {{
        margin-top: 1.4rem;
        margin-bottom: 0.2rem;
        font-size: 1.05rem;
        font-weight: 600;
        color: {INK};
    }}
    .zino-divider {{
        border: none;
        border-top: 1px solid {BORDER};
        margin: 2.1rem 0 0 0;
    }}
    .zino-method-step {{
        font-family: "SF Mono", Menlo, monospace;
        font-size: 0.85rem;
        color: {INK};
        background-color: {GREEN_SOFT};
        border-radius: 6px;
        padding: 0.5rem 0.8rem;
        margin: 0.15rem 0;
        text-align: center;
    }}
    .zino-arrow {{
        text-align: center;
        color: {MUTED};
        margin: 0.05rem 0;
    }}
    .zino-disclaimer {{
        color: {MUTED};
        font-size: 0.82rem;
        line-height: 1.5;
        border-top: 1px solid {BORDER};
        padding-top: 1.2rem;
        margin-top: 2.2rem;
    }}
    .zino-validation-card {{
        background-color: #FFFFFF;
        border: 1px solid {BORDER};
        border-radius: 8px;
        padding: 1.0rem 1.1rem;
        text-align: center;
    }}
    .zino-validation-card .zino-tag {{
        margin-bottom: 0.5rem;
    }}
    .zino-validation-n {{
        color: {MUTED};
        font-size: 0.85rem;
    }}
    div.stButton > button {{
        background-color: {GREEN};
        color: #FFFFFF;
        border: none;
        border-radius: 6px;
        padding: 0.6rem 1.6rem;
        font-weight: 600;
        font-size: 0.95rem;
    }}
    div.stButton > button:hover {{
        background-color: #0E5A44;
        color: #FFFFFF;
    }}
    [data-testid="stDataFrame"] {{
        border: 1px solid {BORDER};
        border-radius: 8px;
        overflow: hidden;
    }}
    div[role="radiogroup"] label {{
        font-size: 0.9rem;
    }}
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# Cached data / model calls
# ---------------------------------------------------------------------------
@st.cache_data
def get_demo_patient():
    return generate_patient_data(seed=DEFAULT_SEED)


@st.cache_data
def get_negative_control_patient():
    return generate_patient_data(seed=NEGATIVE_CONTROL_SEED, effects=NEGATIVE_CONTROL_EFFECTS)


@st.cache_data
def get_analysis(seed):
    patient = get_demo_patient() if seed == DEFAULT_SEED else get_negative_control_patient()
    return analyze_patient(patient)


@st.cache_resource(show_spinner="Running validation battery (first load only)...")
def get_validation_bundle():
    if os.path.exists(VALIDATION_CACHE_PATH):
        with open(VALIDATION_CACHE_PATH, "rb") as f:
            cache = pickle.load(f)
        return cache["validation"], cache["missing_data"]
    validation = run_full_validation(n_per_group=100)
    missing_data = run_missing_data_stress_test(n=30)
    return validation, missing_data


# ---------------------------------------------------------------------------
# Formatting helpers
# ---------------------------------------------------------------------------
def fmt(outcome, value, signed=True):
    meta = OUTCOME_META[outcome]
    d = meta["decimals"]
    sign = "+" if signed else ""
    return f"{value:{sign}.{d}f} {meta['unit']}"


def fmt_ci(outcome, ci):
    meta = OUTCOME_META[outcome]
    d = meta["decimals"]
    return f"{ci[0]:+.{d}f} to {ci[1]:+.{d}f} {meta['unit']}"


# ---------------------------------------------------------------------------
# Chart builders
# ---------------------------------------------------------------------------
def render_trajectory_chart(df, outcome, patient):
    meta = OUTCOME_META[outcome]
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=df["date"],
            y=df[outcome],
            mode="lines",
            line=dict(color=GREEN, width=1.6),
            name=meta["label"],
            hovertemplate="%{x|%b %d}<br>%{y:.2f} " + meta["unit"] + "<extra></extra>",
        )
    )
    for start, end in patient["illness_windows"]:
        x0 = df.loc[df["day"] == start, "date"].iloc[0]
        end_clamped = min(end, int(df["day"].max()))
        x1 = df.loc[df["day"] == end_clamped, "date"].iloc[0]
        fig.add_vrect(x0=x0, x1=x1, fillcolor=RED, opacity=0.10, line_width=0)

    dose25_date = df.loc[df["day"] == patient["dose25_day"], "date"].iloc[0]
    dose50_date = df.loc[df["day"] == patient["dose50_day"], "date"].iloc[0]
    for d in (dose25_date, dose50_date):
        fig.add_vline(x=d.timestamp() * 1000, line_width=1.4, line_dash="dash", line_color=MUTED)
    fig.add_annotation(x=dose25_date, y=1.0, yref="paper", text="25 mg started", showarrow=False, yanchor="bottom", font=dict(color=MUTED, size=11))
    fig.add_annotation(x=dose50_date, y=1.0, yref="paper", text="Dose → 50 mg", showarrow=False, yanchor="bottom", font=dict(color=MUTED, size=11))

    fig.update_layout(
        height=330,
        margin=dict(l=10, r=10, t=40, b=10),
        plot_bgcolor="#FFFFFF",
        paper_bgcolor="#FFFFFF",
        font=dict(color=INK, size=12),
        xaxis=dict(title=None, showgrid=False, linecolor=BORDER),
        yaxis=dict(title=f"{meta['label']} ({meta['unit']})", showgrid=True, gridcolor="#F0F1EF", linecolor=BORDER),
        showlegend=False,
    )
    return fig


def render_dose_response(result):
    fig = make_subplots(rows=1, cols=4, subplot_titles=[OUTCOME_META[o]["label"] for o in OUTCOMES])
    for i, outcome in enumerate(OUTCOMES, start=1):
        r = result[outcome]
        values = [0.0, r["estimated_effect_25"], r["estimated_total_50"]]
        fig.add_trace(
            go.Bar(x=["0", "25", "50"], y=values, marker_color=GREEN, showlegend=False),
            row=1,
            col=i,
        )
        fig.update_yaxes(title_text=OUTCOME_META[outcome]["unit"] if i == 1 else None, row=1, col=i)
        fig.update_xaxes(title_text="mg", row=1, col=i)
    fig.update_layout(
        height=270,
        margin=dict(l=10, r=10, t=30, b=10),
        plot_bgcolor="#FFFFFF",
        paper_bgcolor="#FFFFFF",
        font=dict(color=INK, size=11),
    )
    fig.update_annotations(font_size=12)
    return fig


def render_counterfactual_chart(df, outcome, result):
    meta = OUTCOME_META[outcome]
    r = result[outcome]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=df["date"], y=df[outcome], mode="lines", name="Observed trajectory", line=dict(color=GREEN, width=1.8)))
    fig.add_trace(
        go.Scatter(
            x=df["date"],
            y=r["counterfactual_true"],
            mode="lines",
            name="True trajectory without medication (known, synthetic)",
            line=dict(color=RED, width=1.3, dash="dot"),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=df["date"],
            y=r["counterfactual_pred"],
            mode="lines",
            name="Model-estimated trajectory without medication",
            line=dict(color="#6B7280", width=1.5, dash="dash"),
        )
    )
    fig.update_layout(
        height=360,
        margin=dict(l=10, r=10, t=10, b=10),
        plot_bgcolor="#FFFFFF",
        paper_bgcolor="#FFFFFF",
        font=dict(color=INK, size=12),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0, font=dict(size=10.5)),
        xaxis=dict(title=None, showgrid=False, linecolor=BORDER),
        yaxis=dict(title=f"{meta['label']} ({meta['unit']})", showgrid=True, gridcolor="#F0F1EF", linecolor=BORDER),
    )
    return fig


def render_true_vs_estimated(validation):
    positions = [(1, 1), (1, 2), (2, 1), (2, 2)]
    fig = make_subplots(rows=2, cols=2, subplot_titles=[OUTCOME_META[o]["label"] for o in OUTCOMES])
    combined = pd.concat([validation["positive"]["rows"], validation["opposite"]["rows"]], ignore_index=True)

    for (row, col), outcome in zip(positions, OUTCOMES):
        sub_all = combined[combined["outcome"] == outcome]
        lo = float(min(sub_all["true_total_50"].min(), sub_all["estimated_total_50"].min()))
        hi = float(max(sub_all["true_total_50"].max(), sub_all["estimated_total_50"].max()))
        pad = (hi - lo) * 0.08 if hi > lo else 1.0
        fig.add_trace(
            go.Scatter(x=[lo - pad, hi + pad], y=[lo - pad, hi + pad], mode="lines", line=dict(color=MUTED, dash="dot", width=1), showlegend=False),
            row=row,
            col=col,
        )
        for name, color in [("positive", GREEN), ("opposite", RED)]:
            sub = validation[name]["rows"]
            sub = sub[sub["outcome"] == outcome]
            fig.add_trace(
                go.Scatter(
                    x=sub["true_total_50"],
                    y=sub["estimated_total_50"],
                    mode="markers",
                    marker=dict(size=5, color=color, opacity=0.55),
                    name=name.capitalize() + " response",
                    showlegend=(row == 1 and col == 1),
                ),
                row=row,
                col=col,
            )
        fig.update_xaxes(title_text="True effect", row=row, col=col, title_font=dict(size=10))
        fig.update_yaxes(title_text="Estimated effect", row=row, col=col, title_font=dict(size=10))

    fig.update_layout(
        height=560,
        margin=dict(l=10, r=10, t=40, b=10),
        plot_bgcolor="#FFFFFF",
        paper_bgcolor="#FFFFFF",
        font=dict(color=INK, size=11),
        legend=dict(orientation="h", yanchor="bottom", y=1.06, xanchor="left", x=0),
    )
    fig.update_annotations(font_size=12)
    return fig


# ---------------------------------------------------------------------------
# Header
# ---------------------------------------------------------------------------
st.markdown("# Zino Health")
st.markdown("## Individual Intervention Response Engine")
st.markdown('<div class="zino-poc-label">Technical Proof of Concept</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="zino-question">Can longitudinal health data recover how one '
    "person's health changed after an intervention, while separating that "
    "response from other events occurring at the same time?</div>",
    unsafe_allow_html=True,
)
st.markdown('<div class="zino-tag">Synthetic data experiment</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="zino-lede">The patient below is entirely synthetic, so the '
    "true response to Medication A -- a fictional compound created only for "
    "this demonstration -- is known in advance. The estimator never receives "
    "that answer: it only sees the resulting daily health data and attempts "
    "to recover the individual intervention response on its own.</div>",
    unsafe_allow_html=True,
)

patient = get_demo_patient()
df = patient["observed"]
illness_early = patient["illness_windows"][0]
illness_near_dose = patient["illness_windows"][1]

# ---------------------------------------------------------------------------
# Section: Patient timeline
# ---------------------------------------------------------------------------
st.markdown('<h3 class="zino-section-title">Patient timeline</h3>', unsafe_allow_html=True)
st.markdown(
    '<div class="zino-note">Medication A is a synthetic compound created for '
    "this demonstration. It is not a real drug.</div>",
    unsafe_allow_html=True,
)
st.markdown(
    f"""
    <div class="zino-timeline">
        <div class="zino-timeline-item">
            <div class="zino-timeline-day">Day 1</div>
            <div class="zino-timeline-desc">Baseline</div>
        </div>
        <div class="zino-timeline-item">
            <div class="zino-timeline-day">Day {DOSE25_DAY}</div>
            <div class="zino-timeline-desc">Medication A started &mdash; 25 mg</div>
        </div>
        <div class="zino-timeline-item">
            <div class="zino-timeline-day">Day {DOSE50_DAY}</div>
            <div class="zino-timeline-desc">Dose increased &mdash; 25 &rarr; 50 mg</div>
        </div>
        <div class="zino-timeline-item illness">
            <div class="zino-timeline-day">Days {illness_near_dose[0]}&ndash;{illness_near_dose[1]}</div>
            <div class="zino-timeline-desc">Illness episode</div>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# Section: Health history
# ---------------------------------------------------------------------------
st.markdown('<h3 class="zino-section-title">Health history</h3>', unsafe_allow_html=True)
st.markdown(
    f'<div class="zino-caption">{N_DAYS}-day synthetic history. Dashed lines mark '
    "medication events; shaded bands mark illness episodes (including one that "
    "lands soon after the dose increase).</div>",
    unsafe_allow_html=True,
)

outcome_labels = {OUTCOME_META[o]["label"]: o for o in OUTCOMES}
selected_label = st.radio("Outcome", list(outcome_labels.keys()), horizontal=True, label_visibility="collapsed")
selected_outcome = outcome_labels[selected_label]

st.plotly_chart(render_trajectory_chart(df, selected_outcome, patient), use_container_width=True, config={"displayModeBar": False})

# ---------------------------------------------------------------------------
# Section: Run analysis
# ---------------------------------------------------------------------------
st.markdown('<h3 class="zino-section-title">Run the experiment</h3>', unsafe_allow_html=True)
st.markdown(
    '<div class="zino-caption">The estimator receives only the daily columns: '
    "medication dose, illness, exercise load, alcohol and one outcome at a "
    "time. It is never given the true effect magnitude or the true response "
    "delay.</div>",
    unsafe_allow_html=True,
)

if "analysis_run" not in st.session_state:
    st.session_state.analysis_run = False
if st.button("Run intervention analysis", type="primary"):
    st.session_state.analysis_run = True

if not st.session_state.analysis_run:
    st.markdown(
        '<div class="zino-caption">Click <b>Run intervention analysis</b> to '
        "execute the estimator and see the results.</div>",
        unsafe_allow_html=True,
    )
else:
    result = get_analysis(DEFAULT_SEED)
    r_sel = result[selected_outcome]

    # -----------------------------------------------------------------
    # Results table: all four outcomes
    # -----------------------------------------------------------------
    st.markdown('<h4 class="zino-subsection-title">Estimated medication-associated change</h4>', unsafe_allow_html=True)
    rows = []
    for outcome in OUTCOMES:
        r = result[outcome]
        rows.append(
            {
                "Outcome": OUTCOME_META[outcome]["label"],
                "True effect at 25 mg": fmt(outcome, r["true_effect_25"]),
                "Estimated effect at 25 mg": fmt(outcome, r["estimated_effect_25"]),
                "True additional effect at 50 mg": fmt(outcome, r["true_effect_50_additional"]),
                "Estimated additional effect at 50 mg": fmt(outcome, r["estimated_effect_50_additional"]),
                "True total effect at 50 mg": fmt(outcome, r["true_total_50"]),
                "Estimated total effect": fmt(outcome, r["estimated_total_50"]),
                "Estimation error": fmt(outcome, r["error_total_50"], signed=False),
                "95% CI (total)": fmt_ci(outcome, r["ci_total_50"]),
            }
        )
    st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
    st.markdown(
        '<div class="zino-caption">These are estimated, medication-associated '
        "changes under the model's assumptions -- not proof that Medication A "
        "caused the change in any individual.</div>",
        unsafe_allow_html=True,
    )

    # -----------------------------------------------------------------
    # Response timing
    # -----------------------------------------------------------------
    st.markdown('<h4 class="zino-subsection-title">Response timing</h4>', unsafe_allow_html=True)
    timing_rows = [
        {
            "Outcome": OUTCOME_META[o]["label"],
            "True delay": f"{result[o]['true_delay']} days",
            "Estimated delay": f"{result[o]['estimated_delay']} days",
        }
        for o in OUTCOMES
    ]
    st.dataframe(pd.DataFrame(timing_rows), hide_index=True, use_container_width=True)
    st.markdown(
        '<div class="zino-caption">The estimator searches a 0-10 day window for '
        "each outcome's response delay (selected by AIC) rather than being told "
        "the true delay. This demonstrates recovery of temporal response "
        "structure in synthetic data -- it does not establish biological "
        "latency in real patients.</div>",
        unsafe_allow_html=True,
    )

    # -----------------------------------------------------------------
    # Dose-response
    # -----------------------------------------------------------------
    st.markdown('<h4 class="zino-subsection-title">Dose-response</h4>', unsafe_allow_html=True)
    st.markdown(
        '<div class="zino-caption">Estimated response magnitude at each dose '
        "level, for every outcome.</div>",
        unsafe_allow_html=True,
    )
    st.plotly_chart(render_dose_response(result), use_container_width=True, config={"displayModeBar": False})

    # -----------------------------------------------------------------
    # Counterfactual
    # -----------------------------------------------------------------
    st.markdown('<h4 class="zino-subsection-title">Counterfactual: what if there had been no medication?</h4>', unsafe_allow_html=True)
    st.markdown(
        '<div class="zino-caption">Because this is synthetic data, we know what '
        f"would actually have happened to <b>{OUTCOME_META[selected_outcome]['label']}</b> "
        "without Medication A, and can test whether the estimator reconstructs "
        "it from the fitted model alone.</div>",
        unsafe_allow_html=True,
    )
    st.plotly_chart(render_counterfactual_chart(df, selected_outcome, result), use_container_width=True, config={"displayModeBar": False})
    st.markdown(
        f"""
        <div class="zino-card" style="text-align:center;">
            <div class="zino-field-label">Counterfactual estimate error (mean absolute error)</div>
            <div class="zino-field-value" style="font-size:1.2rem;">{fmt(selected_outcome, r_sel['counterfactual_mae'], signed=False)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # -----------------------------------------------------------------
    # Why adjustment matters
    # -----------------------------------------------------------------
    st.markdown('<h4 class="zino-subsection-title">Why adjustment matters</h4>', unsafe_allow_html=True)
    st.markdown(
        f"""
        <div class="zino-card">
            <div class="zino-card-row">
                <div>
                    <div class="zino-field-label">Naive before/after estimate</div>
                    <div class="zino-field-value">{fmt(selected_outcome, r_sel['naive_total_50'])}</div>
                </div>
                <div>
                    <div class="zino-field-label">Adjusted model estimate</div>
                    <div class="zino-field-value">{fmt(selected_outcome, r_sel['estimated_total_50'])}</div>
                </div>
                <div>
                    <div class="zino-field-label">Known synthetic effect</div>
                    <div class="zino-field-value">{fmt(selected_outcome, r_sel['true_total_50'])}</div>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    days_after_dose = illness_near_dose[0] - DOSE50_DAY
    st.markdown(
        f'<div class="zino-caption">A simple before/after comparison attributes '
        "concurrent illness and other health changes to the medication. Here, "
        f"illness begins just {days_after_dose} days after the dose was increased on "
        f"day {DOSE50_DAY} (days {illness_near_dose[0]}–{illness_near_dose[1]}), which is exactly the kind "
        "of coincidence a naive comparison cannot separate from a medication "
        "effect. The adjusted estimator models illness, exercise, alcohol and "
        "the time trend separately instead.</div>",
        unsafe_allow_html=True,
    )

    # -----------------------------------------------------------------
    # Negative control
    # -----------------------------------------------------------------
    st.markdown('<h4 class="zino-subsection-title">Negative control</h4>', unsafe_allow_html=True)
    st.markdown(
        '<div class="zino-caption">A second synthetic patient is generated the '
        "same way, with Medication A introduced on the same schedule, but with "
        "<b>zero true effect on every outcome</b>. The estimator analyzes it "
        "without being told this in advance.</div>",
        unsafe_allow_html=True,
    )
    nc_result = get_analysis(NEGATIVE_CONTROL_SEED)
    nc_rows = [
        {
            "Outcome": OUTCOME_META[o]["label"],
            "True effect": fmt(o, 0.0),
            "Estimated effect": fmt(o, nc_result[o]["estimated_total_50"]),
            "95% CI": fmt_ci(o, nc_result[o]["ci_total_50"]),
        }
        for o in OUTCOMES
    ]
    st.dataframe(pd.DataFrame(nc_rows), hide_index=True, use_container_width=True)
    st.markdown(
        '<div class="zino-caption">The estimator does not automatically invent a '
        "response whenever an intervention appears in the timeline.</div>",
        unsafe_allow_html=True,
    )

    # -----------------------------------------------------------------
    # Validation across 300 synthetic patients
    # -----------------------------------------------------------------
    st.markdown('<h3 class="zino-section-title">Validation across 300 synthetic patients</h3>', unsafe_allow_html=True)
    st.markdown(
        '<div class="zino-caption">The single patient above could be a lucky '
        "case. The same estimator is run on 300 independently generated "
        "synthetic patients across three groups, each with its own random "
        "seed and its own illness, exercise, alcohol and noise patterns.</div>",
        unsafe_allow_html=True,
    )

    validation, missing_data = get_validation_bundle()
    pos_s, opp_s, null_s = validation["positive"]["summary"], validation["opposite"]["summary"], validation["null"]["summary"]

    vcol1, vcol2, vcol3 = st.columns(3)
    with vcol1:
        st.markdown(
            f"""
            <div class="zino-validation-card">
                <div class="zino-tag">Positive response</div>
                <div class="zino-validation-n">{pos_s['n']} outcome &times; patient runs</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with vcol2:
        st.markdown(
            f"""
            <div class="zino-validation-card">
                <div class="zino-tag" style="background-color:{RED_SOFT}; color:{RED};">Opposite response</div>
                <div class="zino-validation-n">{opp_s['n']} outcome &times; patient runs</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with vcol3:
        st.markdown(
            f"""
            <div class="zino-validation-card">
                <div class="zino-tag" style="background-color:#EDEDED; color:{MUTED};">No true effect</div>
                <div class="zino-validation-n">{null_s['n']} outcome &times; patient runs</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown(
        f"""
        <div class="zino-card" style="margin-top:1rem;">
            <div class="zino-card-row">
                <div>
                    <div class="zino-field-label">Effect MAE (positive + opposite)</div>
                    <div class="zino-field-value">{(pos_s['effect_mae'] + opp_s['effect_mae']) / 2:.2f} (mixed units, see chart)</div>
                </div>
                <div>
                    <div class="zino-field-label">Correct direction</div>
                    <div class="zino-field-value">{(pos_s['correct_direction_pct'] + opp_s['correct_direction_pct']) / 2:.0f}%</div>
                </div>
            </div>
            <div class="zino-card-row" style="margin-top:0.9rem;">
                <div>
                    <div class="zino-field-label">Dose-response recovery</div>
                    <div class="zino-field-value">{(pos_s['dose_response_recovery_pct'] + opp_s['dose_response_recovery_pct']) / 2:.0f}%</div>
                </div>
                <div>
                    <div class="zino-field-label">Median delay error</div>
                    <div class="zino-field-value">{(pos_s['delay_median_ae'] + opp_s['delay_median_ae']) / 2:.1f} days</div>
                </div>
            </div>
            <div class="zino-card-row" style="margin-top:0.9rem;">
                <div>
                    <div class="zino-field-label">Null false-positive rate</div>
                    <div class="zino-field-value">{null_s['false_positive_rate']:.1f}%</div>
                </div>
                <div>
                    <div class="zino-field-label">Null: CIs containing zero</div>
                    <div class="zino-field-value">{null_s['pct_ci_contains_zero']:.1f}%</div>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown(
        '<div class="zino-caption">Effect MAE mixes units across outcomes (bpm, '
        "ms, hours, /10) and is shown only as a rough summary; the chart below "
        "compares true and estimated effects per outcome, in that outcome's own "
        "units.</div>",
        unsafe_allow_html=True,
    )

    st.plotly_chart(render_true_vs_estimated(validation), use_container_width=True, config={"displayModeBar": False})

    st.markdown('<h4 class="zino-subsection-title">Missing-data robustness</h4>', unsafe_allow_html=True)
    st.markdown(
        f'<div class="zino-caption">A subset of {missing_data["n_patients"]} simulated '
        f'patients was re-analyzed with {missing_data["missing_frac"] * 100:.0f}% of daily '
        "wearable observations randomly removed (medication event dates are always "
        "kept).</div>",
        unsafe_allow_html=True,
    )
    mcol1, mcol2 = st.columns(2)
    with mcol1:
        st.markdown(
            f"""
            <div class="zino-result-card">
                <div class="zino-result-label">Effect MAE, complete data</div>
                <div class="zino-result-value" style="font-size:1.5rem;">{missing_data['complete_mae']:.2f}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with mcol2:
        st.markdown(
            f"""
            <div class="zino-result-card">
                <div class="zino-result-label">Effect MAE, 15% missing</div>
                <div class="zino-result-value" style="font-size:1.5rem;">{missing_data['missing_mae']:.2f}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

# ---------------------------------------------------------------------------
# Technical architecture diagram
# ---------------------------------------------------------------------------
st.markdown('<h3 class="zino-section-title">Technical architecture</h3>', unsafe_allow_html=True)
steps = [
    "Longitudinal personal health data",
    "Temporal event model",
    "Confounder + intervention separation",
    "Dose-response and response-lag estimation",
    "Personal counterfactual trajectory",
    "Individual intervention-response profile",
]
for i, step in enumerate(steps):
    st.markdown(f'<div class="zino-method-step">{step}</div>', unsafe_allow_html=True)
    if i < len(steps) - 1:
        st.markdown('<div class="zino-arrow">&#8595;</div>', unsafe_allow_html=True)

st.markdown(
    '<div class="zino-caption" style="margin-top:0.9rem;">This PoC uses transparent '
    "statistical models. Production Zino may use more advanced models as "
    "longitudinal datasets grow.</div>",
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# Bottom disclaimer
# ---------------------------------------------------------------------------
st.markdown(
    '<div class="zino-disclaimer">This is a technical proof of concept using '
    "synthetic data and a fictional compound (\"Medication A\"). It demonstrates "
    "estimation methodology -- individual intervention response, dose-response, "
    "response timing and counterfactual estimation -- not clinical efficacy. It "
    "does not establish treatment causality, diagnosis or any clinical "
    "recommendation from real-world observational data.</div>",
    unsafe_allow_html=True,
)
