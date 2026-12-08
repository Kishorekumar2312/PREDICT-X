"""Stylish UI & Plotly Visualization Helpers for PredictX Streamlit Dashboard."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Dict, List

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from backend.health_engine import classify_health_tier
from frontend.styles import get_theme_tokens


def render_sidebar_brand() -> None:
    """Render glowing corporate brand emblem in the sidebar."""
    st.sidebar.markdown(
        """
        <div class="px-sidebar-brand">
            <div class="px-sidebar-mark">
                <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="#FFFFFF" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round">
                    <circle cx="12" cy="12" r="3"></circle>
                    <path d="M19.4 15a1.65 1.65 0 0 0 .33 1.82l.06.06a2 2 0 1 1-2.83 2.83l-.06-.06a1.65 1.65 0 0 0-1.82-.33 1.65 1.65 0 0 0-1 1.51V21a2 2 0 0 1-4 0v-.09A1.65 1.65 0 0 0 9 19.4a1.65 1.65 0 0 0-1.82.33l-.06.06a2 2 0 1 1-2.83-2.83l.06-.06a1.65 1.65 0 0 0 .33-1.82 1.65 1.65 0 0 0-1.51-1H3a2 2 0 0 1 0-4h.09A1.65 1.65 0 0 0 4.6 9a1.65 1.65 0 0 0-.33-1.82l-.06-.06a2 2 0 1 1 2.83-2.83l.06.06a1.65 1.65 0 0 0 1.82.33H9a1.65 1.65 0 0 0 1-1.51V3a2 2 0 0 1 4 0v.09a1.65 1.65 0 0 0 1 1.51 1.65 1.65 0 0 0 1.82-.33l.06-.06a2 2 0 1 1 2.83 2.83l-.06.06a1.65 1.65 0 0 0-.33 1.82V9c.26.6.85 1 1.51 1H21a2 2 0 0 1 0 4h-.09a1.65 1.65 0 0 0-1.51 1Z"></path>
                </svg>
            </div>
            <div>
                <div class="px-sidebar-title">PredictX AI</div>
                <div class="px-sidebar-sub">Enterprise Reliability Suite</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_page_header(page_title: str, subtitle: str, classifier_name: str, manual_count: int) -> None:
    """Render luminous sapphire-gradient command header with live telemetry pills."""
    now_str = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    st.markdown(
        f"""
        <div class="px-hero-banner">
            <div>
                <div class="px-hero-eyebrow">PredictX Industrial Intelligence · Plant-01</div>
                <h1 class="px-hero-title">{page_title}</h1>
                <p class="px-hero-sub">{subtitle}</p>
            </div>
            <div class="px-meta-group">
                <span class="px-meta-pill"><span class="px-live-dot"></span> LIVE TELEMETRY</span>
                <span class="px-meta-pill">{classifier_name or "AutoML"} + LSTM</span>
                <span class="px-meta-pill">{manual_count} Manuals</span>
                <span class="px-meta-pill">{now_str}</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_kpi(col: Any, label: str, value: str, footer: str, dot_color: str = "#2563EB") -> None:
    """Render a frosted-glass KPI card with gradient top bar and glowing accent chip."""
    col.markdown(
        f"""
        <div class="px-kpi">
            <div class="px-kpi-bar" style="background: linear-gradient(90deg, {dot_color}, #38BDF8);"></div>
            <div class="px-kpi-top">
                <span class="px-kpi-label">{label}</span>
                <span class="px-kpi-chip" style="background: linear-gradient(135deg, {dot_color}, #0EA5E9);">●</span>
            </div>
            <div class="px-kpi-value">{value}</div>
            <div class="px-kpi-foot">{footer}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_section(title: str, tag: str = "") -> None:
    """Render stylish glass section header with pill tag."""
    tag_html = f'<span class="px-sec-tag">{tag}</span>' if tag else ""
    st.markdown(
        f'<div class="px-sec-head"><span class="px-sec-title">{title}</span>{tag_html}</div>',
        unsafe_allow_html=True,
    )


def render_sensor_readout_card(row: pd.Series) -> None:
    """Render frosted-glass asset spotlight card with 2x3 sensor tiles."""
    tier, badge_color = classify_health_tier(float(row["health_score"]))
    st.markdown(
        f"""
        <div class="px-card">
            <div style="display:flex;justify-content:space-between;align-items:center;gap:0.5rem;flex-wrap:wrap;">
                <div>
                    <span class="px-badge" style="background-color:{badge_color};">{tier.upper()}</span>
                    &nbsp;<strong style="font-size:0.96rem;">{row['machine_id']} · {row['name']}</strong>
                </div>
                <span style="font-size:0.78rem;opacity:0.75;">{row['location']} · Class {row['machine_type']}</span>
            </div>
            <div class="px-sensor-grid">
                <div class="px-sensor-cell">
                    <div class="px-sensor-lbl">RUL Estimate</div>
                    <div class="px-sensor-val">{row['rul_days']:.1f} Days</div>
                </div>
                <div class="px-sensor-cell">
                    <div class="px-sensor-lbl">Failure Risk</div>
                    <div class="px-sensor-val">{row['failure_probability']*100:.1f}%</div>
                </div>
                <div class="px-sensor-cell">
                    <div class="px-sensor-lbl">Vibration</div>
                    <div class="px-sensor-val">{row['vibration']:.2f} mm/s</div>
                </div>
                <div class="px-sensor-cell">
                    <div class="px-sensor-lbl">Process Temp</div>
                    <div class="px-sensor-val">{row['process_temperature']:.1f} K</div>
                </div>
                <div class="px-sensor-cell">
                    <div class="px-sensor-lbl">Pressure</div>
                    <div class="px-sensor-val">{row['pressure']:.2f} bar</div>
                </div>
                <div class="px-sensor-cell">
                    <div class="px-sensor-lbl">Speed</div>
                    <div class="px-sensor-val">{row['rotational_speed']:.0f} rpm</div>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def style_plotly_fig(fig: go.Figure, dark_mode: bool = False, height: int = 310) -> go.Figure:
    """Apply stylish transparent glass typography and smooth curve styling to Plotly charts."""
    t = get_theme_tokens(dark_mode)
    fig.update_layout(
        height=height,
        font=dict(family="Plus Jakarta Sans, sans-serif", color=t["text_primary"], size=12),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=14, r=14, t=44, b=14),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1,
            bgcolor="rgba(0,0,0,0)",
            title_text="",
        ),
        hovermode="x unified",
    )
    fig.update_traces(line=dict(width=2.6), selector=dict(type="scatter"))
    fig.update_xaxes(showgrid=True, gridcolor=t["grid"], zeroline=False)
    fig.update_yaxes(showgrid=True, gridcolor=t["grid"], zeroline=False)
    return fig


def render_health_gauge(score: float, title: str, dark_mode: bool = False) -> go.Figure:
    """Render a sleek radial health score gauge (0-100)."""
    t = get_theme_tokens(dark_mode)
    _, color = classify_health_tier(score)
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=score,
            number={"suffix": " / 100", "font": {"size": 24, "family": "JetBrains Mono, monospace"}},
            title={"text": title, "font": {"size": 13, "color": t["text_secondary"]}},
            gauge={
                "axis": {"range": [0, 100], "tickwidth": 1, "tickcolor": t["text_muted"]},
                "bar": {"color": color, "thickness": 0.72},
                "bgcolor": "rgba(148, 163, 184, 0.12)",
                "borderwidth": 1,
                "bordercolor": t["glass_border"],
                "steps": [
                    {"range": [0, 50], "color": "rgba(220, 38, 38, 0.14)"},
                    {"range": [50, 75], "color": "rgba(217, 119, 6, 0.14)"},
                    {"range": [75, 90], "color": "rgba(37, 99, 235, 0.14)"},
                    {"range": [90, 100], "color": "rgba(22, 163, 74, 0.14)"},
                ],
                "threshold": {"line": {"color": t["text_primary"], "width": 2.5}, "thickness": 0.78, "value": score},
            },
        )
    )
    fig.update_layout(
        height=240,
        margin=dict(l=18, r=18, t=38, b=8),
        paper_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Plus Jakarta Sans, sans-serif", color=t["text_primary"]),
    )
    return fig


def render_fleet_tier_chart(df_fleet: pd.DataFrame, dark_mode: bool = False) -> go.Figure:
    """Render a horizontal bar chart of fleet health tiers."""
    t = get_theme_tokens(dark_mode)
    tiers = ["Excellent", "Good", "Warning", "Critical"]
    counts = df_fleet["status"].value_counts().reindex(tiers, fill_value=0)
    colors = ["#16A34A", "#2563EB", "#D97706", "#DC2626"]
    fig = go.Figure(
        go.Bar(
            x=counts.values.tolist(),
            y=tiers,
            orientation="h",
            marker_color=colors,
            text=counts.values.tolist(),
            textposition="auto",
        )
    )
    fig.update_layout(
        height=240,
        title=dict(text="Fleet Health Distribution", font=dict(size=13, color=t["text_secondary"])),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=10, r=16, t=38, b=10),
        font=dict(family="Plus Jakarta Sans, sans-serif", color=t["text_primary"], size=11),
        yaxis=dict(autorange="reversed", showgrid=False),
        xaxis=dict(showgrid=True, gridcolor=t["grid"], dtick=1),
    )
    return fig


def render_model_benchmark_chart(models_dict: Dict[str, Dict[str, Any]], dark_mode: bool = False) -> go.Figure:
    """Render grouped Plotly bar chart comparing classifier metrics."""
    rows: List[Dict[str, Any]] = []
    for name, stats in models_dict.items():
        for key, label in [
            ("accuracy", "Accuracy"),
            ("precision", "Precision"),
            ("recall", "Recall"),
            ("f1_score", "F1 Score"),
            ("roc_auc", "ROC AUC"),
        ]:
            rows.append({"Algorithm": name, "Metric": label, "Score": stats.get(key, 0.0)})
    fig = px.bar(
        pd.DataFrame(rows),
        x="Algorithm",
        y="Score",
        color="Metric",
        barmode="group",
        color_discrete_sequence=["#1D4ED8", "#0284C7", "#06B6D4", "#16A34A", "#6366F1"],
        title="Model Comparison (Holdout Evaluation)",
    )
    fig.update_yaxes(range=[0.85, 1.01])
    return style_plotly_fig(fig, dark_mode=dark_mode, height=320)


def render_confusion_matrix_chart(cm: List[List[int]], model_name: str, dark_mode: bool = False) -> go.Figure:
    """Render a clean confusion matrix heatmap for the selected classifier."""
    t = get_theme_tokens(dark_mode)
    fig = px.imshow(
        cm,
        labels=dict(x="Predicted", y="Actual", color="Count"),
        x=["Healthy (0)", "Failure (1)"],
        y=["Healthy (0)", "Failure (1)"],
        text_auto=True,
        color_continuous_scale="Blues",
        title=f"Confusion Matrix — {model_name}",
    )
    fig.update_layout(
        height=320,
        font=dict(family="Plus Jakarta Sans, sans-serif", color=t["text_primary"], size=12),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=16, r=16, t=42, b=16),
        coloraxis_showscale=False,
    )
    return fig
