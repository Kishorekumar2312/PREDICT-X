"""Stylish Aurora Blueprint & Glassmorphism Design System for PredictX Streamlit UI."""

from __future__ import annotations


def get_theme_tokens(dark_mode: bool = False) -> dict[str, str]:
    """Return stylish Aurora Glass color tokens for CSS and Plotly."""
    if dark_mode:
        return {
            "bg_base": "#040816",
            "bg_mesh": (
                "radial-gradient(circle at 12% 15%, rgba(37, 99, 235, 0.28) 0%, transparent 42%), "
                "radial-gradient(circle at 86% 18%, rgba(6, 182, 212, 0.22) 0%, transparent 38%), "
                "radial-gradient(circle at 70% 82%, rgba(79, 70, 229, 0.20) 0%, transparent 45%), "
                "linear-gradient(135deg, #030712 0%, #09142c 52%, #050b1a 100%)"
            ),
            "grid_line": "rgba(56, 189, 248, 0.06)",
            "glass_bg": "rgba(13, 23, 46, 0.72)",
            "glass_subtle": "rgba(22, 36, 68, 0.65)",
            "glass_border": "rgba(96, 165, 250, 0.22)",
            "glass_highlight": "rgba(147, 197, 253, 0.16)",
            "sidebar_bg": "linear-gradient(180deg, rgba(4, 9, 24, 0.96) 0%, rgba(10, 24, 56, 0.95) 100%)",
            "text_primary": "#F8FAFC",
            "text_secondary": "#CBD5E1",
            "text_muted": "#94A3B8",
            "accent": "#38BDF8",
            "accent_strong": "#3B82F6",
            "accent_soft": "rgba(56, 189, 248, 0.14)",
            "grid": "rgba(148, 163, 184, 0.14)",
            "shadow": "0 12px 32px rgba(0, 0, 0, 0.45), inset 0 1px 0 rgba(255, 255, 255, 0.06)",
        }
    return {
        "bg_base": "#EAF2FD",
        "bg_mesh": (
            "radial-gradient(circle at 8% 12%, rgba(37, 99, 235, 0.18) 0%, transparent 40%), "
            "radial-gradient(circle at 90% 14%, rgba(14, 165, 233, 0.20) 0%, transparent 38%), "
            "radial-gradient(circle at 50% 88%, rgba(59, 130, 246, 0.14) 0%, transparent 46%), "
            "linear-gradient(135deg, #E6F0FF 0%, #F7FAFF 48%, #EBF4FF 100%)"
        ),
        "grid_line": "rgba(37, 99, 235, 0.055)",
        "glass_bg": "rgba(255, 255, 255, 0.80)",
        "glass_subtle": "rgba(239, 246, 255, 0.78)",
        "glass_border": "rgba(147, 197, 253, 0.55)",
        "glass_highlight": "rgba(255, 255, 255, 0.9)",
        "sidebar_bg": "linear-gradient(180deg, #07132A 0%, #0D224A 58%, #102C60 100%)",
        "text_primary": "#0B162C",
        "text_secondary": "#334155",
        "text_muted": "#64748B",
        "accent": "#1D4ED8",
        "accent_strong": "#0284C7",
        "accent_soft": "rgba(37, 99, 235, 0.10)",
        "grid": "rgba(59, 130, 246, 0.12)",
        "shadow": "0 10px 30px rgba(30, 58, 138, 0.08), inset 0 1px 0 rgba(255, 255, 255, 0.9)",
    }


def get_theme_css(dark_mode: bool = False) -> str:
    """Return stylish Aurora Blueprint Grid + Glassmorphism CSS for Streamlit."""
    t = get_theme_tokens(dark_mode)

    return f"""
    <style>
        @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&family=JetBrains+Mono:wght@500;600;700&display=swap');

        html, body, [class*="css"] {{
            font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
            -webkit-font-smoothing: antialiased;
        }}

        /* Stylish Layered Aurora + Engineering Blueprint Grid Background */
        .stApp {{
            background-color: {t["bg_base"]};
            background-image:
                linear-gradient({t["grid_line"]} 1px, transparent 1px),
                linear-gradient(90deg, {t["grid_line"]} 1px, transparent 1px),
                {t["bg_mesh"]};
            background-size: 32px 32px, 32px 32px, 100% 100%;
            background-attachment: fixed;
            color: {t["text_primary"]};
        }}

        .block-container {{
            padding-top: 1.35rem !important;
            padding-bottom: 2.5rem !important;
            max-width: 1440px;
        }}
        #MainMenu, footer {{
            visibility: hidden;
        }}
        header[data-testid="stHeader"] {{
            background: transparent;
        }}

        /* Deep Sapphire Glass Sidebar */
        section[data-testid="stSidebar"] {{
            background: {t["sidebar_bg"]} !important;
            border-right: 1px solid rgba(96, 165, 250, 0.20);
            box-shadow: 6px 0 28px rgba(7, 19, 42, 0.25);
        }}
        section[data-testid="stSidebar"] * {{
            color: #E2E8F0 !important;
        }}
        section[data-testid="stSidebar"] .stSelectbox div[data-baseweb="select"] *,
        section[data-testid="stSidebar"] .stMultiSelect div[data-baseweb="select"] *,
        section[data-testid="stSidebar"] input {{
            color: #0F172A !important;
        }}
        section[data-testid="stSidebar"] div[role="radiogroup"] {{
            gap: 0.32rem;
        }}
        section[data-testid="stSidebar"] div[role="radiogroup"] label {{
            background: rgba(255, 255, 255, 0.04);
            border: 1px solid rgba(148, 163, 184, 0.14);
            border-radius: 11px;
            padding: 0.55rem 0.85rem;
            font-size: 0.88rem;
            font-weight: 600;
            transition: all 0.2s cubic-bezier(0.4, 0, 0.2, 1);
        }}
        section[data-testid="stSidebar"] div[role="radiogroup"] label:hover {{
            background: linear-gradient(90deg, rgba(37, 99, 235, 0.35), rgba(14, 165, 233, 0.22));
            border-color: rgba(56, 189, 248, 0.55);
            transform: translateX(3px);
        }}

        /* Sidebar Brand */
        .px-sidebar-brand {{
            display: flex;
            align-items: center;
            gap: 0.8rem;
            padding: 0.35rem 0 1rem 0;
            border-bottom: 1px solid rgba(148, 163, 184, 0.18);
            margin-bottom: 1rem;
        }}
        .px-sidebar-mark {{
            width: 40px;
            height: 40px;
            border-radius: 12px;
            background: linear-gradient(135deg, #3B82F6 0%, #06B6D4 100%);
            display: flex;
            align-items: center;
            justify-content: center;
            box-shadow: 0 0 20px rgba(56, 189, 248, 0.45);
            flex-shrink: 0;
        }}
        .px-sidebar-title {{
            font-size: 1.15rem;
            font-weight: 800;
            letter-spacing: -0.025em;
            color: #FFFFFF !important;
        }}
        .px-sidebar-sub {{
            font-size: 0.72rem;
            color: #93C5FD !important;
            font-weight: 500;
        }}

        /* Luminous Hero Command Banner */
        .px-hero-banner {{
            position: relative;
            overflow: hidden;
            background: linear-gradient(120deg, #0A1B3D 0%, #1D4ED8 52%, #0284C7 100%);
            border: 1px solid rgba(147, 197, 253, 0.35);
            border-radius: 18px;
            padding: 1.45rem 1.85rem;
            margin-bottom: 1.35rem;
            box-shadow: 0 16px 40px rgba(29, 78, 216, 0.22);
            display: flex;
            flex-wrap: wrap;
            align-items: center;
            justify-content: space-between;
            gap: 1rem;
        }}
        .px-hero-banner::after {{
            content: "";
            position: absolute;
            right: -60px;
            top: -80px;
            width: 240px;
            height: 240px;
            border-radius: 50%;
            background: radial-gradient(circle, rgba(56, 189, 248, 0.38) 0%, transparent 70%);
            pointer-events: none;
        }}
        .px-hero-eyebrow {{
            font-size: 0.7rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.12em;
            color: #7DD3FC;
            margin-bottom: 0.25rem;
        }}
        .px-hero-title {{
            margin: 0;
            font-size: 1.55rem;
            font-weight: 800;
            letter-spacing: -0.03em;
            color: #FFFFFF;
        }}
        .px-hero-sub {{
            margin: 0.25rem 0 0 0;
            font-size: 0.87rem;
            color: #DBEAFE;
            max-width: 720px;
        }}
        .px-meta-group {{
            display: flex;
            align-items: center;
            gap: 0.55rem;
            flex-wrap: wrap;
            position: relative;
            z-index: 1;
        }}
        .px-meta-pill {{
            background: rgba(255, 255, 255, 0.13);
            border: 1px solid rgba(255, 255, 255, 0.25);
            backdrop-filter: blur(10px);
            border-radius: 999px;
            padding: 0.36rem 0.82rem;
            font-size: 0.75rem;
            font-weight: 600;
            color: #FFFFFF;
            display: inline-flex;
            align-items: center;
            gap: 0.42rem;
        }}

        /* Frosted Glass KPI & Surface Cards */
        .px-kpi {{
            background: {t["glass_bg"]};
            backdrop-filter: blur(16px);
            -webkit-backdrop-filter: blur(16px);
            border: 1px solid {t["glass_border"]};
            border-radius: 16px;
            padding: 1.05rem 1.2rem;
            box-shadow: {t["shadow"]};
            margin-bottom: 0.95rem;
            position: relative;
            overflow: hidden;
            transition: transform 0.2s ease, box-shadow 0.2s ease;
        }}
        .px-kpi:hover {{
            transform: translateY(-3px);
            box-shadow: 0 16px 36px rgba(37, 99, 235, 0.14);
        }}
        .px-kpi-bar {{
            position: absolute;
            top: 0;
            left: 0;
            right: 0;
            height: 3.5px;
        }}
        .px-kpi-top {{
            display: flex;
            align-items: center;
            justify-content: space-between;
            margin-bottom: 0.45rem;
        }}
        .px-kpi-label {{
            font-size: 0.72rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.07em;
            color: {t["text_muted"]};
        }}
        .px-kpi-chip {{
            width: 28px;
            height: 28px;
            border-radius: 8px;
            display: flex;
            align-items: center;
            justify-content: center;
            color: #FFFFFF;
            font-size: 0.78rem;
            font-weight: 700;
        }}
        .px-kpi-value {{
            font-family: 'JetBrains Mono', monospace;
            font-size: 1.65rem;
            font-weight: 700;
            color: {t["text_primary"]};
            letter-spacing: -0.025em;
            line-height: 1.15;
        }}
        .px-kpi-foot {{
            margin-top: 0.4rem;
            font-size: 0.76rem;
            color: {t["text_secondary"]};
            font-weight: 500;
        }}

        .px-card {{
            background: {t["glass_bg"]};
            backdrop-filter: blur(16px);
            -webkit-backdrop-filter: blur(16px);
            border: 1px solid {t["glass_border"]};
            border-radius: 16px;
            padding: 1.1rem 1.3rem;
            box-shadow: {t["shadow"]};
            margin-bottom: 0.95rem;
        }}

        /* 2x3 Glass Sensor Readout Tiles */
        .px-sensor-grid {{
            display: grid;
            grid-template-columns: repeat(3, 1fr);
            gap: 0.6rem;
            margin-top: 0.85rem;
        }}
        .px-sensor-cell {{
            background: {t["glass_subtle"]};
            border: 1px solid {t["glass_border"]};
            border-radius: 11px;
            padding: 0.65rem 0.78rem;
        }}
        .px-sensor-lbl {{
            font-size: 0.68rem;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            color: {t["text_muted"]};
            font-weight: 700;
        }}
        .px-sensor-val {{
            font-family: 'JetBrains Mono', monospace;
            font-size: 0.96rem;
            font-weight: 700;
            color: {t["text_primary"]};
            margin-top: 3px;
        }}

        /* Section Header */
        .px-sec-head {{
            display: flex;
            align-items: center;
            justify-content: space-between;
            margin: 0.5rem 0 0.85rem 0;
            padding-bottom: 0.5rem;
            border-bottom: 1px solid {t["glass_border"]};
        }}
        .px-sec-title {{
            font-size: 1.05rem;
            font-weight: 700;
            color: {t["text_primary"]};
            letter-spacing: -0.015em;
        }}
        .px-sec-tag {{
            font-size: 0.73rem;
            font-weight: 600;
            color: {t["accent"]};
            background: {t["accent_soft"]};
            padding: 0.18rem 0.6rem;
            border-radius: 999px;
            border: 1px solid {t["glass_border"]};
        }}

        /* Badges & Chat Bubbles */
        .px-badge {{
            display: inline-block;
            padding: 0.22rem 0.68rem;
            border-radius: 999px;
            font-size: 0.72rem;
            font-weight: 700;
            letter-spacing: 0.04em;
            color: #FFFFFF;
        }}
        .px-chat-q {{
            background: linear-gradient(135deg, #1D4ED8 0%, #0284C7 100%);
            color: #FFFFFF;
            border-radius: 14px 14px 2px 14px;
            padding: 0.85rem 1.1rem;
            margin-bottom: 0.45rem;
            font-size: 0.92rem;
            box-shadow: 0 6px 16px rgba(29, 78, 216, 0.22);
        }}
        .px-chat-a {{
            background: {t["glass_bg"]};
            backdrop-filter: blur(14px);
            border: 1px solid {t["glass_border"]};
            border-left: 4px solid {t["accent"]};
            border-radius: 2px 14px 14px 14px;
            padding: 0.95rem 1.15rem;
            margin-bottom: 0.9rem;
            box-shadow: {t["shadow"]};
            font-size: 0.92rem;
            color: {t["text_primary"]};
        }}

        /* Stylish Buttons */
        div.stButton > button[kind="primary"] {{
            background: linear-gradient(135deg, #2563EB 0%, #0284C7 100%);
            border: 1px solid rgba(147, 197, 253, 0.35);
            border-radius: 10px;
            font-weight: 600;
            font-size: 0.88rem;
            padding: 0.52rem 1.15rem;
            box-shadow: 0 6px 18px rgba(37, 99, 235, 0.26);
            transition: transform 0.15s ease, box-shadow 0.15s ease;
        }}
        div.stButton > button[kind="primary"]:hover {{
            transform: translateY(-1px);
            box-shadow: 0 10px 24px rgba(37, 99, 235, 0.35);
        }}
        div.stButton > button[kind="secondary"] {{
            background: {t["glass_bg"]};
            backdrop-filter: blur(10px);
            border-radius: 10px;
            border: 1px solid {t["glass_border"]};
            font-weight: 600;
            font-size: 0.84rem;
        }}

        @keyframes pulseLive {{
            0% {{ opacity: 0.55; transform: scale(0.95); }}
            50% {{ opacity: 1.0; transform: scale(1.15); }}
            100% {{ opacity: 0.55; transform: scale(0.95); }}
        }}
        .px-live-dot {{
            display: inline-block;
            width: 8px;
            height: 8px;
            background-color: #22C55E;
            border-radius: 50%;
            box-shadow: 0 0 10px #22C55E;
            animation: pulseLive 2s infinite ease-in-out;
        }}
    </style>
    """
