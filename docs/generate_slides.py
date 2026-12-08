"""Generate a clean PowerPoint presentation (docs/PredictX_Presentation.pptx) using python-pptx."""

from __future__ import annotations

from pathlib import Path
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.util import Inches, Pt


NAVY = RGBColor(0x1E, 0x3A, 0x8A)
BLUE = RGBColor(0x25, 0x63, 0xEB)
DARK = RGBColor(0x0F, 0x17, 0x2A)
MUTED = RGBColor(0x47, 0x55, 0x69)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
LIGHT_BG = RGBColor(0xEF, 0xF6, 0xFF)


def add_title_slide(prs: Presentation) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    bg = slide.shapes.add_shape(1, Inches(0), Inches(0), Inches(13.33), Inches(7.5))
    bg.fill.solid()
    bg.fill.fore_color.rgb = NAVY
    bg.line.fill.background()

    title_box = slide.shapes.add_textbox(Inches(1.0), Inches(2.1), Inches(11.3), Inches(1.6))
    tf = title_box.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.text = "PredictX – Industrial Predictive Maintenance System"
    p.font.size = Pt(40)
    p.font.bold = True
    p.font.color.rgb = WHITE

    sub_box = slide.shapes.add_textbox(Inches(1.0), Inches(3.7), Inches(11.0), Inches(1.4))
    stf = sub_box.text_frame
    stf.word_wrap = True
    sp = stf.paragraphs[0]
    sp.text = (
        "AI-Driven Equipment Failure Prediction • LSTM Remaining Useful Life (RUL)\n"
        "Machine Health Scoring • Automated Maintenance Planning • RAG Manual Assistant"
    )
    sp.font.size = Pt(20)
    sp.font.color.rgb = RGBColor(0xBF, 0xDB, 0xFE)


def add_bullet_slide(prs: Presentation, title: str, bullets: list[str]) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])

    # Top header bar
    bar = slide.shapes.add_shape(1, Inches(0), Inches(0), Inches(13.33), Inches(1.1))
    bar.fill.solid()
    bar.fill.fore_color.rgb = BLUE
    bar.line.fill.background()

    t_box = slide.shapes.add_textbox(Inches(0.7), Inches(0.22), Inches(11.8), Inches(0.7))
    tp = t_box.text_frame.paragraphs[0]
    tp.text = title
    tp.font.size = Pt(28)
    tp.font.bold = True
    tp.font.color.rgb = WHITE

    # Content card
    card = slide.shapes.add_shape(1, Inches(0.7), Inches(1.45), Inches(11.9), Inches(5.4))
    card.fill.solid()
    card.fill.fore_color.rgb = LIGHT_BG
    card.line.color.rgb = RGBColor(0xBF, 0xDB, 0xFE)

    b_box = slide.shapes.add_textbox(Inches(1.1), Inches(1.75), Inches(11.1), Inches(4.8))
    btf = b_box.text_frame
    btf.word_wrap = True
    for i, item in enumerate(bullets):
        p = btf.paragraphs[0] if i == 0 else btf.add_paragraph()
        p.text = f"•  {item}"
        p.font.size = Pt(20)
        p.font.color.rgb = DARK
        p.space_after = Pt(14)


def build_presentation(out_path: Path) -> Path:
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)

    add_title_slide(prs)
    slides_content = [
        (
            "1. Problem Statement & Industrial Motivation",
            [
                "Unplanned equipment downtime costs manufacturers 5%–20% of productive capacity.",
                "Reactive maintenance causes catastrophic bearing, hydraulic, and spindle failures.",
                "Preventive schedules replace healthy parts prematurely, inflating spare-parts cost.",
                "PredictX shifts factories to AI-driven predictive maintenance before failures occur.",
            ],
        ),
        (
            "2. System Architecture & Technology Stack",
            [
                "Backend: Python + FastAPI REST API + SQLAlchemy ORM (SQLite Dev / PostgreSQL Prod).",
                "Machine Learning: Scikit-learn, XGBoost, LightGBM with automated best-model selection.",
                "Deep Learning: TensorFlow/Keras 2-Layer LSTM for Remaining Useful Life (RUL) in days.",
                "RAG Assistant: LangChain + FAISS/SentenceTransformers + TF-IDF + OpenAI/Gemini.",
                "Frontend: Modern Blue-and-White Streamlit Dashboard with Plotly & Dark Mode.",
            ],
        ),
        (
            "3. End-to-End ML Pipeline & Feature Engineering",
            [
                "Datasets: AI4I 2020 telemetry schema + NASA C-MAPSS-inspired degradation trajectories.",
                "Automated Cleaning: Duplicate removal, median imputation, and IQR outlier capping.",
                "Engineered Features: Temp_Diff_K, Mechanical_Power_W, Wear_Torque_Strain, Pressure_Deviation.",
                "7 Automated EDA Charts: Correlation Heatmap, Trends, Distribution, Importance, Pair Plots, Histograms, Boxplots.",
            ],
        ),
        (
            "4. Failure Classification & LSTM RUL Prediction",
            [
                "Classifier Comparison: Random Forest, XGBoost, LightGBM, and Logistic Regression.",
                "Evaluated via Accuracy, Precision, Recall, F1 Score, ROC AUC, and Confusion Matrix.",
                "LSTM RUL Estimator: Multivariate sliding sequences predict days remaining (e.g., M104 -> 13 Days).",
                "Evaluated via RMSE, MAE, and R² Score on held-out test units.",
            ],
        ),
        (
            "5. Health Scoring & Maintenance Recommendation Engine",
            [
                "0–100 Health Score Tiers: Excellent (90–100), Good (75–89), Warning (50–74), Critical (0–49).",
                "Automated Diagnostics: High Vibration -> Inspect bearings; High Temp -> Check lubrication.",
                "Low Pressure -> Inspect hydraulic system; Low RPM -> Inspect motor.",
                "Outputs prioritized maintenance calendar with estimated downtime and due dates.",
            ],
        ),
        (
            "6. Manual-Grounded RAG AI Assistant",
            [
                "Supports uploading PDF, DOCX, and TXT equipment maintenance manuals.",
                "Answers strictly from uploaded manuals with chunk-level source citations.",
                "Zero Hallucination Guardrail: Returns 'I couldn't find this information in the uploaded manuals.' when absent.",
            ],
        ),
        (
            "7. Testing, Reports & Cloud Deployment",
            [
                "10+ Automated Test Scenarios: High Temp, High Vibration, Missing Values, Drift, Critical Failure, False Alarm, etc.",
                "One-click Report Exports in PDF, CSV, and styled multi-sheet Excel.",
                "Ready for Local, Docker Compose, Streamlit Cloud, Render, and Railway.",
            ],
        ),
    ]

    for title, bullets in slides_content:
        add_bullet_slide(prs, title, bullets)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    prs.save(str(out_path))
    return out_path


if __name__ == "__main__":
    dest = Path(__file__).resolve().parent / "PredictX_Presentation.pptx"
    print(f"Generated presentation: {build_presentation(dest)}")
