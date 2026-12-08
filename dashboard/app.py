"""PredictX – Enterprise Industrial Predictive Maintenance Dashboard."""

from __future__ import annotations

import json
import sys
from pathlib import Path

# Ensure project root is on sys.path for direct `streamlit run dashboard/app.py` execution
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import pandas as pd
import plotly.express as px
import streamlit as st

from backend.bootstrap import bootstrap_system
from backend.config import DATA_DIR, DATASET_PATH, EDA_DIR, MANUALS_DIR, METRICS_PATH
from backend.database import MaintenanceTask, SensorReading, SessionLocal
from backend.fleet_service import get_fleet_snapshot
from backend.health_engine import HealthScoreEngine
from backend.maintenance_engine import MaintenanceRecommendationEngine
from backend.ml_pipeline import PredictiveMaintenancePipeline
from backend.report_generator import ReportGenerator
from backend.rul_model import LSTMRemainingUsefulLife
from frontend.styles import get_theme_css
from frontend.ui_helpers import (
    render_confusion_matrix_chart,
    render_fleet_tier_chart,
    render_health_gauge,
    render_kpi,
    render_model_benchmark_chart,
    render_page_header,
    render_section,
    render_sensor_readout_card,
    render_sidebar_brand,
    style_plotly_fig,
)
from rag.rag_engine import ManualRAGEngine

st.set_page_config(
    page_title="PredictX | Asset Reliability Platform",
    page_icon="⚙️",
    layout="wide",
    initial_sidebar_state="expanded",
)

PAGE_META = {
    "Fleet Overview": "Real-time asset health monitoring, failure risk telemetry, and RUL tracking across the plant floor.",
    "Diagnostics Lab": "Interactive sensor fault simulator running live ML classification, LSTM RUL estimation, and maintenance planning.",
    "Maintenance Schedule": "Automated work-order priority queue and service dispatch timeline based on asset degradation.",
    "Knowledge Assistant": "Manual-grounded RAG assistant answering troubleshooting questions strictly from uploaded OEM manuals.",
    "Model Analytics": "Classifier performance benchmarks, confusion matrices, LSTM RUL metrics, and exploratory data analysis.",
    "Reports & Data": "Generate executive PDF, CSV, and Excel maintenance reports or ingest custom telemetry CSV datasets.",
}

FAULT_PRESETS = {
    "Custom Input": None,
    "Nominal Healthy (M108)": {
        "m_id": "M108", "m_type": "L", "air": 298.0, "proc": 308.0,
        "rpm": 1590.0, "torque": 35.0, "wear": 30.0, "vib": 1.4, "press": 6.8,
    },
    "High Vibration Fault (M102)": {
        "m_id": "M102", "m_type": "M", "air": 299.0, "proc": 309.5,
        "rpm": 1500.0, "torque": 42.0, "wear": 110.0, "vib": 7.6, "press": 6.3,
    },
    "Thermal Overload (M101)": {
        "m_id": "M101", "m_type": "H", "air": 302.5, "proc": 318.0,
        "rpm": 1480.0, "torque": 45.0, "wear": 120.0, "vib": 2.4, "press": 6.2,
    },
    "Hydraulic Pressure Drop (M103)": {
        "m_id": "M103", "m_type": "H", "air": 299.5, "proc": 309.5,
        "rpm": 1490.0, "torque": 44.0, "wear": 100.0, "vib": 2.5, "press": 3.1,
    },
    "Critical Multi-Fault (M104)": {
        "m_id": "M104", "m_type": "H", "air": 301.8, "proc": 315.4,
        "rpm": 1140.0, "torque": 64.0, "wear": 218.0, "vib": 6.7, "press": 3.5,
    },
}


@st.cache_resource(show_spinner="Loading PredictX AI Models & Telemetry Engine...")
def load_engines():
    """Bootstrap datasets, ML classifier, LSTM RUL model, and RAG engine once."""
    bootstrap_system(force_retrain=False)
    ml_pipe = PredictiveMaintenancePipeline()
    ml_pipe.load_artifacts()
    rul_est = LSTMRemainingUsefulLife()
    rul_est.load_artifacts()
    rag = ManualRAGEngine()
    if not rag.list_manuals():
        rag.ingest_directory()
    return ml_pipe, rul_est, rag


def fetch_fleet_and_tasks():
    """Query latest fleet snapshot and maintenance tasks from SQLAlchemy DB."""
    db = SessionLocal()
    try:
        fleet = get_fleet_snapshot(db)
        tasks = db.query(MaintenanceTask).order_by(MaintenanceTask.scheduled_date.asc()).all()
        task_list = [
            {
                "machine_id": t.machine_id,
                "priority": t.priority,
                "issue": t.issue,
                "recommendation": t.recommendation,
                "scheduled_date": t.scheduled_date,
                "estimated_downtime_hours": t.estimated_downtime_hours,
                "status": t.status,
            }
            for t in tasks
        ]
        return fleet, task_list
    finally:
        db.close()


def fetch_machine_readings(machine_id: str) -> pd.DataFrame:
    """Load historical readings for a machine."""
    db = SessionLocal()
    try:
        rows = (
            db.query(SensorReading)
            .filter(SensorReading.machine_id == machine_id)
            .order_by(SensorReading.timestamp.asc())
            .all()
        )
        return pd.DataFrame(
            [
                {
                    "timestamp": r.timestamp,
                    "air_temperature": r.air_temperature,
                    "process_temperature": r.process_temperature,
                    "rotational_speed": r.rotational_speed,
                    "torque": r.torque,
                    "tool_wear": r.tool_wear,
                    "vibration": r.vibration,
                    "pressure": r.pressure,
                }
                for r in rows
            ]
        )
    finally:
        db.close()


def render_fleet_overview(filtered_df: pd.DataFrame, df_fleet: pd.DataFrame, dark_mode: bool) -> None:
    """Render Fleet Overview workspace."""
    total_machines = len(filtered_df)
    avg_health = round(filtered_df["health_score"].mean(), 1) if total_machines else 0.0
    critical_count = int((filtered_df["health_score"] < 50).sum()) if total_machines else 0
    high_risk = int((filtered_df["failure_probability"] >= 0.5).sum()) if total_machines else 0
    avg_rul = round(filtered_df["rul_days"].mean(), 1) if total_machines else 0.0

    c1, c2, c3, c4, c5 = st.columns(5)
    render_kpi(c1, "Monitored Assets", f"{total_machines}", "Active shop-floor units", "#1D4ED8")
    render_kpi(c2, "Fleet Health Index", f"{avg_health}", "Composite score (0–100)", "#0284C7")
    render_kpi(c3, "Critical Alerts", f"{critical_count}", "Assets below 50 health", "#DC2626")
    render_kpi(c4, "High Failure Risk", f"{high_risk}", "Failure prob ≥ 50%", "#D97706")
    render_kpi(c5, "Mean Fleet RUL", f"{avg_rul} d", "LSTM remaining life avg", "#16A34A")

    left_col, right_col = st.columns([1.3, 1.0])
    with left_col:
        render_section("Equipment Health Registry", f"{total_machines} Units")
        if filtered_df.empty:
            st.info("No machines match the current sidebar filters.")
        else:
            df_display = filtered_df[
                [
                    "machine_id", "name", "location", "status",
                    "health_score", "failure_probability", "rul_days",
                    "vibration", "process_temperature", "pressure",
                ]
            ].copy()
            df_display["failure_pct"] = (df_display["failure_probability"] * 100).round(1)
            st.dataframe(
                df_display.drop(columns=["failure_probability"]),
                use_container_width=True,
                hide_index=True,
                height=420,
                column_config={
                    "machine_id": st.column_config.TextColumn("ID", width="small"),
                    "name": st.column_config.TextColumn("Equipment", width="medium"),
                    "location": st.column_config.TextColumn("Line"),
                    "status": st.column_config.TextColumn("Tier", width="small"),
                    "health_score": st.column_config.ProgressColumn(
                        "Health", format="%.1f", min_value=0, max_value=100
                    ),
                    "failure_pct": st.column_config.ProgressColumn(
                        "Fail Risk", format="%.1f%%", min_value=0, max_value=100
                    ),
                    "rul_days": st.column_config.NumberColumn("RUL", format="%.1f d"),
                    "vibration": st.column_config.NumberColumn("Vib", format="%.2f mm/s"),
                    "process_temperature": st.column_config.NumberColumn("Temp", format="%.1f K"),
                    "pressure": st.column_config.NumberColumn("Press", format="%.2f bar"),
                },
            )

    with right_col:
        render_section("Asset Telemetry Spotlight", "Live Inspection")
        machine_ids = (
            filtered_df["machine_id"].tolist() if not filtered_df.empty else df_fleet["machine_id"].tolist()
        )
        default_idx = machine_ids.index("M104") if "M104" in machine_ids else 0
        selected_id = st.selectbox("Select Equipment ID", machine_ids, index=default_idx)
        row = df_fleet[df_fleet["machine_id"] == selected_id].iloc[0]

        g_col, d_col = st.columns(2)
        with g_col:
            st.plotly_chart(
                render_health_gauge(float(row["health_score"]), f"{selected_id} Health", dark_mode),
                use_container_width=True,
            )
        with d_col:
            st.plotly_chart(render_fleet_tier_chart(df_fleet, dark_mode), use_container_width=True)

        render_sensor_readout_card(row)

    render_section(f"Sensor Telemetry Trends — {selected_id}", "24-Hour History")
    df_hist = fetch_machine_readings(selected_id)
    if not df_hist.empty:
        tab1, tab2, tab3 = st.tabs(["Vibration & Pressure", "Thermal Profile", "Speed & Torque"])
        with tab1:
            fig_vp = px.line(
                df_hist, x="timestamp", y=["vibration", "pressure"], markers=True,
                line_shape="spline",
                color_discrete_sequence=["#EF4444", "#0EA5E9"],
                title=f"{selected_id} — Vibration (mm/s) & Hydraulic Pressure (bar)",
            )
            fig_vp.update_traces(fill="tozeroy")
            st.plotly_chart(style_plotly_fig(fig_vp, dark_mode, 300), use_container_width=True)
        with tab2:
            fig_th = px.line(
                df_hist, x="timestamp", y=["process_temperature", "air_temperature"], markers=True,
                line_shape="spline",
                color_discrete_sequence=["#F97316", "#3B82F6"],
                title=f"{selected_id} — Process & Ambient Temperature (K)",
            )
            fig_th.update_traces(fill="tozeroy")
            st.plotly_chart(style_plotly_fig(fig_th, dark_mode, 300), use_container_width=True)
        with tab3:
            fig_rt = px.line(
                df_hist, x="timestamp", y=["rotational_speed", "torque"], markers=True,
                line_shape="spline",
                color_discrete_sequence=["#2563EB", "#10B981"],
                title=f"{selected_id} — Rotational Speed (rpm) & Torque (Nm)",
            )
            fig_rt.update_traces(fill="tozeroy")
            st.plotly_chart(style_plotly_fig(fig_rt, dark_mode, 300), use_container_width=True)


def render_diagnostics_lab(ml_pipe, rul_est, dark_mode: bool) -> None:
    """Render Interactive Machine Diagnostics & Fault Simulation Lab."""
    render_section("Fault Simulation Controls", "Preset or Custom Telemetry")

    preset_name = st.selectbox("Scenario Preset", list(FAULT_PRESETS.keys()))
    preset = FAULT_PRESETS[preset_name]

    col_a, col_b, col_c = st.columns(3)
    with col_a:
        m_id = st.text_input("Machine ID", value=preset["m_id"] if preset else "M104")
        type_list = ["L", "M", "H"]
        m_type = st.selectbox("Load Class", type_list, index=type_list.index(preset["m_type"]) if preset else 2)
        air_temp = st.slider("Air Temperature (K)", 292.0, 310.0, preset["air"] if preset else 301.2, 0.1)
    with col_b:
        proc_temp = st.slider("Process Temperature (K)", 302.0, 322.0, preset["proc"] if preset else 315.1, 0.1)
        rpm = st.slider("Rotational Speed (rpm)", 700.0, 2600.0, preset["rpm"] if preset else 1180.0, 10.0)
        torque = st.slider("Torque (Nm)", 10.0, 85.0, preset["torque"] if preset else 61.0, 0.5)
    with col_c:
        tool_wear = st.slider("Tool Wear (min)", 0.0, 250.0, preset["wear"] if preset else 205.0, 1.0)
        vibration = st.slider("Vibration (mm/s)", 0.5, 12.0, preset["vib"] if preset else 6.2, 0.1)
        pressure = st.slider("Hydraulic Pressure (bar)", 1.5, 9.0, preset["press"] if preset else 3.7, 0.1)

    if st.button("Run AI Diagnostics", type="primary", use_container_width=True):
        with st.spinner("Running Failure Classifier, LSTM RUL & Maintenance Engine..."):
            payload = {
                "machine_id": m_id,
                "machine_type": m_type,
                "air_temperature": air_temp,
                "process_temperature": proc_temp,
                "rotational_speed": rpm,
                "torque": torque,
                "tool_wear": tool_wear,
                "vibration": vibration,
                "pressure": pressure,
            }
            fail_res = ml_pipe.predict_single(payload)
            rul_res = rul_est.predict_rul(machine_id=m_id, current_reading=payload)
            health_res = HealthScoreEngine.calculate_health_score(
                payload, fail_res["failure_probability"], rul_res["remaining_useful_life_days"]
            )
            maint_res = MaintenanceRecommendationEngine.recommend(
                payload,
                fail_res["failure_probability"],
                rul_res["remaining_useful_life_days"],
                health_res["health_score"],
            )

        r1, r2, r3, r4 = st.columns(4)
        is_fail = fail_res["failure_prediction"] == "Yes"
        render_kpi(
            r1, "Failure Prediction", fail_res["failure_prediction"],
            f"Probability: {fail_res['failure_probability']*100:.1f}%",
            "#DC2626" if is_fail else "#16A34A",
        )
        render_kpi(
            r2, "Remaining Useful Life", f"{rul_res['remaining_useful_life_days']} d",
            "TensorFlow/Keras LSTM", "#0284C7",
        )
        render_kpi(
            r3, "Health Score", f"{health_res['health_score']}",
            f"Status: {health_res['category']}", health_res["color"],
        )
        render_kpi(
            r4, "Recommended Service", maint_res["scheduled_date"],
            f"Priority: {maint_res['overall_priority']}", "#1D4ED8",
        )

        g_col, rec_col = st.columns([0.95, 1.5])
        with g_col:
            st.plotly_chart(
                render_health_gauge(health_res["health_score"], f"{m_id} Simulated Health", dark_mode),
                use_container_width=True,
            )
        with rec_col:
            render_section("Prioritized Maintenance Recommendations", f"{len(maint_res['recommendations'])} Items")
            for rec in maint_res["recommendations"]:
                sev = rec["severity"]
                sev_col = {"Critical": "#DC2626", "High": "#EA580C", "Medium": "#D97706", "Low": "#16A34A"}.get(sev, "#2563EB")
                st.markdown(
                    f"""
                    <div class="px-card" style="border-left: 3px solid {sev_col};">
                        <div style="display:flex;justify-content:space-between;align-items:center;">
                            <div><span class="px-badge" style="background-color:{sev_col};">{sev.upper()}</span> &nbsp;<strong>{rec['subsystem']}</strong></div>
                            <span style="font-size:0.78rem;opacity:0.75;">Within {rec['recommended_within_days']} day(s) · {rec['estimated_downtime_hours']} hrs downtime</span>
                        </div>
                        <div style="margin-top:0.4rem;font-size:0.84rem;opacity:0.8;">Trigger: {rec['trigger']}</div>
                        <div style="margin-top:0.2rem;font-weight:500;font-size:0.9rem;">{rec['action']}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )


def render_maintenance_calendar(task_list: list[dict], dark_mode: bool) -> None:
    """Render Maintenance Schedule & Work Order Queue."""
    df_tasks = pd.DataFrame(task_list)
    if df_tasks.empty:
        st.success("All fleet equipment is operating normally with no pending maintenance orders.")
        return

    c1, c2, c3, c4 = st.columns(4)
    render_kpi(c1, "Critical Orders", str(int((df_tasks["priority"] == "Critical").sum())), "Immediate dispatch", "#DC2626")
    render_kpi(c2, "High Priority", str(int((df_tasks["priority"] == "High").sum())), "1–3 day SLA window", "#EA580C")
    render_kpi(c3, "Medium Priority", str(int((df_tasks["priority"] == "Medium").sum())), "Planned inspection", "#D97706")
    render_kpi(c4, "Planned Downtime", f"{df_tasks['estimated_downtime_hours'].sum():.1f} hrs", "Total scheduled hours", "#1D4ED8")

    p_filter = st.multiselect(
        "Filter by Priority",
        ["Critical", "High", "Medium", "Low"],
        default=["Critical", "High", "Medium", "Low"],
    )
    df_t_view = df_tasks[df_tasks["priority"].isin(p_filter)]

    fig_cal = px.timeline(
        df_t_view.assign(
            Start=pd.to_datetime(df_t_view["scheduled_date"]),
            Finish=pd.to_datetime(df_t_view["scheduled_date"]) + pd.to_timedelta(1, unit="D"),
        ),
        x_start="Start",
        x_end="Finish",
        y="machine_id",
        color="priority",
        hover_data=["issue", "recommendation"],
        color_discrete_map={"Critical": "#DC2626", "High": "#EA580C", "Medium": "#D97706", "Low": "#16A34A"},
        title="Maintenance Dispatch Timeline",
    )
    st.plotly_chart(style_plotly_fig(fig_cal, dark_mode, 340), use_container_width=True)
    render_section("Work Order Queue", f"{len(df_t_view)} Orders")
    st.dataframe(df_t_view, use_container_width=True, hide_index=True)


def render_rag_assistant(rag: ManualRAGEngine) -> None:
    """Render Manual-Grounded RAG AI Maintenance Assistant."""
    up_col, chat_col = st.columns([0.9, 1.55])
    with up_col:
        render_section("Knowledge Base", "PDF · DOCX · TXT")
        uploaded_manual = st.file_uploader("Upload Maintenance Manual", type=["pdf", "docx", "txt"])
        if uploaded_manual is not None:
            dest = MANUALS_DIR / uploaded_manual.name
            dest.write_bytes(uploaded_manual.getvalue())
            with st.spinner(f"Indexing {uploaded_manual.name}..."):
                n_chunks = rag.ingest_file(dest)
            st.success(f"Indexed `{uploaded_manual.name}` ({n_chunks} chunks).")

        manuals = rag.list_manuals()
        st.markdown(f"**Indexed Documents ({len(manuals)})**")
        for m_name in manuals:
            st.markdown(f"- `{m_name}`")

        st.markdown("---")
        st.markdown("**Sample Queries**")
        sample_qs = [
            "What causes high vibration?",
            "What maintenance should be performed for low pressure?",
            "What is the replacement interval for spindle bearings?",
            "What is the current Bitcoin market capitalization?",
        ]
        for sq in sample_qs:
            if st.button(sq, key=f"sq_{sq}", use_container_width=True):
                st.session_state["rag_prefill"] = sq

    with chat_col:
        render_section("Technical Q&A", "Strictly Grounded in Uploaded Manuals")
        if "chat_history" not in st.session_state:
            st.session_state["chat_history"] = []

        default_q = st.session_state.pop("rag_prefill", "")
        with st.form("rag_ask_form", clear_on_submit=False):
            user_q = st.text_input(
                "Ask a maintenance question",
                value=default_q,
                placeholder="e.g., What causes high vibration? or What is the bearing replacement interval?",
            )
            submitted = st.form_submit_button("Ask Assistant", type="primary")

        if submitted and user_q.strip():
            with st.spinner("Searching uploaded manuals..."):
                resp = rag.ask(user_q.strip())
            st.session_state["chat_history"].insert(0, resp)

        if not st.session_state["chat_history"]:
            st.info("Select a sample query on the left or enter a question above to search uploaded manuals.")

        for item in st.session_state["chat_history"]:
            badge_col = "#16A34A" if item["found_in_manuals"] else "#D97706"
            badge_txt = "GROUNDED IN MANUALS" if item["found_in_manuals"] else "NOT FOUND IN MANUALS"
            st.markdown(
                f'<div class="px-chat-q"><strong>Query:</strong> {item["question"]}</div>',
                unsafe_allow_html=True,
            )
            st.markdown(
                f"""
                <div class="px-chat-a">
                    <div style="margin-bottom:0.45rem;">
                        <span class="px-badge" style="background-color:{badge_col};">{badge_txt}</span>
                    </div>
                    {item['answer'].replace(chr(10), '<br/>')}
                </div>
                """,
                unsafe_allow_html=True,
            )
            if item["sources"]:
                with st.expander("View Manual Citations"):
                    for src in item["sources"]:
                        st.markdown(
                            f"- **{src['source']}** (Chunk {src['chunk_id']}, Score `{src['relevance_score']}`): _{src['excerpt']}_"
                        )


def render_ml_eda(ml_pipe, rul_est, dark_mode: bool) -> None:
    """Render Model Comparison & Exploratory Data Analysis."""
    if METRICS_PATH.exists():
        metrics_data = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
        best_clf = metrics_data.get("best_classifier", "N/A")
        models_dict = metrics_data.get("models", {})
        best_stats = models_dict.get(best_clf, {})
        lstm_m = metrics_data.get("lstm_metrics", {})

        k1, k2, k3, k4 = st.columns(4)
        render_kpi(k1, "Selected Classifier", best_clf, f"F1 Score: {best_stats.get('f1_score', 0):.4f}", "#1D4ED8")
        render_kpi(k2, "ROC AUC / Accuracy", f"{best_stats.get('roc_auc', 0):.4f}", f"Accuracy: {best_stats.get('accuracy', 0):.4f}", "#16A34A")
        render_kpi(k3, "LSTM RUL Error", f"{lstm_m.get('rmse', 0):.2f} d", f"MAE: {lstm_m.get('mae', 0):.2f} days", "#0284C7")
        render_kpi(k4, "LSTM R² Score", f"{lstm_m.get('r2_score', 0):.4f}", f"Sequence length: {lstm_m.get('sequence_length', 15)}", "#6366F1")

        c_left, c_right = st.columns([1.45, 1.0])
        with c_left:
            st.plotly_chart(render_model_benchmark_chart(models_dict, dark_mode), use_container_width=True)
        with c_right:
            cm = best_stats.get("confusion_matrix")
            if cm:
                st.plotly_chart(render_confusion_matrix_chart(cm, best_clf, dark_mode), use_container_width=True)

        model_rows = [
            {
                "Algorithm": m_name,
                "Accuracy": m_stats["accuracy"],
                "Precision": m_stats["precision"],
                "Recall": m_stats["recall"],
                "F1 Score": m_stats["f1_score"],
                "ROC AUC": m_stats["roc_auc"],
            }
            for m_name, m_stats in models_dict.items()
        ]
        st.dataframe(pd.DataFrame(model_rows), use_container_width=True, hide_index=True)

    if st.button("Retrain All Models (Classifiers + LSTM)", type="primary"):
        with st.spinner("Training Random Forest, XGBoost, LightGBM, Logistic Regression & LSTM..."):
            ml_pipe.train()
            rul_est.train(epochs=10)
        st.success("Retraining complete. Refreshing metrics and EDA charts.")
        st.rerun()

    render_section("Exploratory Data Analysis Gallery", "Automated Pipeline Plots")
    chart_map = {p.stem: p for p in EDA_DIR.glob("*.png")}
    if not chart_map:
        st.info("No EDA charts generated yet. Click Retrain All Models above.")
    else:
        t1, t2, t3, t4 = st.tabs(["Correlations & Importance", "Trends & Failure Split", "Distributions", "Pair & Box Plots"])
        with t1:
            cols = st.columns(2)
            for idx, key in enumerate(["correlation_heatmap", "feature_importance"]):
                if key in chart_map:
                    cols[idx].image(str(chart_map[key]), caption=key.replace("_", " ").title(), use_container_width=True)
        with t2:
            cols = st.columns(2)
            for idx, key in enumerate(["sensor_trends", "failure_distribution"]):
                if key in chart_map:
                    cols[idx].image(str(chart_map[key]), caption=key.replace("_", " ").title(), use_container_width=True)
        with t3:
            if "histograms" in chart_map:
                st.image(str(chart_map["histograms"]), caption="Sensor Histograms", use_container_width=True)
        with t4:
            cols = st.columns(2)
            for idx, key in enumerate(["pair_plots", "boxplots"]):
                if key in chart_map:
                    cols[idx].image(str(chart_map[key]), caption=key.replace("_", " ").title(), use_container_width=True)


def render_reports_and_upload(fleet: list[dict], task_list: list[dict], df_fleet: pd.DataFrame, ml_pipe) -> None:
    """Render Reports Export & Custom Dataset Ingestion."""
    exp_col, up_col = st.columns(2)
    with exp_col:
        render_section("Export Maintenance Reports", "PDF · CSV · Excel")
        st.markdown(
            '<div class="px-card">Generate fleet-wide or machine-specific diagnostic summaries, KPI tables, and prioritized maintenance schedules.</div>',
            unsafe_allow_html=True,
        )
        fmt = st.selectbox("Export Format", ["pdf", "csv", "excel"])
        scope = st.selectbox("Asset Scope", ["All Fleet"] + df_fleet["machine_id"].tolist())
        target_id = None if scope == "All Fleet" else scope

        if st.button("Generate Report", type="primary", use_container_width=True):
            with st.spinner(f"Generating {fmt.upper()} report..."):
                out_file = ReportGenerator.generate(fmt, fleet, task_list, machine_id=target_id)
            st.success(f"Generated `{out_file.name}`")
            st.download_button(
                label=f"Download {out_file.name}",
                data=out_file.read_bytes(),
                file_name=out_file.name,
                mime="application/octet-stream",
                use_container_width=True,
            )

    with up_col:
        render_section("Upload Telemetry Dataset", "AI4I-Compatible CSV")
        st.markdown(
            '<div class="px-card">Ingest custom industrial CSV telemetry logs to clean duplicates, impute missing sensors, and retrain classifiers.</div>',
            unsafe_allow_html=True,
        )
        csv_file = st.file_uploader("Select Telemetry CSV", type=["csv"])
        if csv_file is not None:
            dest = DATA_DIR / "uploaded_dataset.csv"
            dest.write_bytes(csv_file.getvalue())
            df_up = pd.read_csv(dest)
            st.write(f"Loaded `{csv_file.name}` — **{len(df_up):,} rows**, **{len(df_up.columns)} columns**")
            st.dataframe(df_up.head(6), use_container_width=True, hide_index=True)
            if st.button("Activate Dataset & Retrain Classifier", type="primary", use_container_width=True):
                dest.replace(DATASET_PATH)
                with st.spinner("Cleaning dataset and retraining classifiers..."):
                    ml_pipe.train()
                st.success("Dataset activated and classifier retrained.")


def main() -> None:
    ml_pipe, rul_est, rag = load_engines()

    render_sidebar_brand()
    page = st.sidebar.radio(
        "Workspace",
        list(PAGE_META.keys()),
        label_visibility="collapsed",
    )

    fleet, task_list = fetch_fleet_and_tasks()
    df_fleet = pd.DataFrame(fleet)

    st.sidebar.markdown("---")
    st.sidebar.markdown("**Asset Filters**")
    search_query = st.sidebar.text_input("Search ID / Name / Line", placeholder="e.g. M104 or Press")
    status_filter = st.sidebar.multiselect(
        "Health Tier",
        ["Excellent", "Good", "Warning", "Critical"],
        default=["Excellent", "Good", "Warning", "Critical"],
    )
    type_filter = st.sidebar.multiselect("Load Class", ["L", "M", "H"], default=["L", "M", "H"])

    st.sidebar.markdown("---")
    dark_mode = st.sidebar.toggle("Dark Mode", value=False)
    st.markdown(get_theme_css(dark_mode), unsafe_allow_html=True)

    filtered_df = df_fleet.copy()
    if not filtered_df.empty:
        filtered_df = filtered_df[
            filtered_df["status"].isin(status_filter) & filtered_df["machine_type"].isin(type_filter)
        ]
        if search_query.strip():
            q = search_query.strip().lower()
            filtered_df = filtered_df[
                filtered_df["machine_id"].str.lower().str.contains(q)
                | filtered_df["name"].str.lower().str.contains(q)
                | filtered_df["location"].str.lower().str.contains(q)
            ]

    render_page_header(page, PAGE_META[page], ml_pipe.best_model_name, len(rag.list_manuals()))

    if page == "Fleet Overview":
        render_fleet_overview(filtered_df, df_fleet, dark_mode)
    elif page == "Diagnostics Lab":
        render_diagnostics_lab(ml_pipe, rul_est, dark_mode)
    elif page == "Maintenance Schedule":
        render_maintenance_calendar(task_list, dark_mode)
    elif page == "Knowledge Assistant":
        render_rag_assistant(rag)
    elif page == "Model Analytics":
        render_ml_eda(ml_pipe, rul_est, dark_mode)
    elif page == "Reports & Data":
        render_reports_and_upload(fleet, task_list, df_fleet, ml_pipe)


if __name__ == "__main__":
    main()
