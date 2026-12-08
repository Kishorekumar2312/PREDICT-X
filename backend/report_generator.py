"""PDF, CSV, and Excel Report Generation Service for PredictX."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd
from openpyxl.styles import Font, PatternFill
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from backend.config import REPORTS_DIR, setup_logging

logger = setup_logging("predictx.reports")


class ReportGenerator:
    """Exports predictive maintenance reports in PDF, CSV, and Excel formats."""

    @staticmethod
    def generate(
        fmt: str,
        machines: List[Dict[str, Any]],
        maintenance_tasks: List[Dict[str, Any]],
        machine_id: str | None = None,
    ) -> Path:
        """Generate a report file on disk and return its Path."""
        REPORTS_DIR.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        scope = machine_id if machine_id else "fleet"

        if machine_id:
            machines = [m for m in machines if m.get("machine_id") == machine_id]
            maintenance_tasks = [t for t in maintenance_tasks if t.get("machine_id") == machine_id]

        df_machines = pd.DataFrame(machines)
        df_maint = pd.DataFrame(maintenance_tasks)

        fmt = fmt.lower().strip()
        if fmt == "csv":
            out_path = REPORTS_DIR / f"predictx_report_{scope}_{stamp}.csv"
            df_machines.to_csv(out_path, index=False)
            logger.info("Generated CSV report: %s", out_path)
            return out_path

        if fmt == "excel":
            out_path = REPORTS_DIR / f"predictx_report_{scope}_{stamp}.xlsx"
            with pd.ExcelWriter(out_path, engine="openpyxl") as writer:
                df_machines.to_excel(writer, sheet_name="Fleet_Health", index=False)
                df_maint.to_excel(writer, sheet_name="Maintenance_Plan", index=False)

                header_fill = PatternFill(start_color="1D4ED8", end_color="1D4ED8", fill_type="solid")
                header_font = Font(color="FFFFFF", bold=True)
                for sheet_name in writer.sheets:
                    ws = writer.sheets[sheet_name]
                    for cell in ws[1]:
                        cell.fill = header_fill
                        cell.font = header_font
                    for col in ws.columns:
                        max_len = max((len(str(c.value or "")) for c in col), default=12)
                        ws.column_dimensions[col[0].column_letter].width = min(max_len + 4, 42)
            logger.info("Generated Excel report: %s", out_path)
            return out_path

        if fmt == "pdf":
            out_path = REPORTS_DIR / f"predictx_report_{scope}_{stamp}.pdf"
            ReportGenerator._build_pdf(out_path, machines, maintenance_tasks, scope)
            logger.info("Generated PDF report: %s", out_path)
            return out_path

        raise ValueError(f"Unsupported report format: {fmt}")

    @staticmethod
    def _build_pdf(
        out_path: Path,
        machines: List[Dict[str, Any]],
        maintenance_tasks: List[Dict[str, Any]],
        scope: str,
    ) -> None:
        doc = SimpleDocTemplate(
            str(out_path),
            pagesize=letter,
            rightMargin=0.5 * inch,
            leftMargin=0.5 * inch,
            topMargin=0.6 * inch,
            bottomMargin=0.6 * inch,
        )
        styles = getSampleStyleSheet()
        title_style = ParagraphStyle(
            "PredictXTitle",
            parent=styles["Heading1"],
            fontSize=18,
            textColor=colors.HexColor("#1E3A8A"),
            spaceAfter=6,
        )
        sub_style = ParagraphStyle(
            "PredictXSub",
            parent=styles["Normal"],
            fontSize=10,
            textColor=colors.HexColor("#475569"),
            spaceAfter=14,
        )
        section_style = ParagraphStyle(
            "PredictXSec",
            parent=styles["Heading2"],
            fontSize=13,
            textColor=colors.HexColor("#1D4ED8"),
            spaceBefore=12,
            spaceAfter=6,
        )

        elements = [
            Paragraph("PredictX – Industrial Predictive Maintenance Report", title_style),
            Paragraph(
                f"Scope: {scope.upper()} | Generated: {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}",
                sub_style,
            ),
        ]

        # Summary KPIs
        total = len(machines)
        avg_health = round(sum(m.get("health_score", 0) for m in machines) / max(1, total), 1)
        critical = sum(1 for m in machines if m.get("health_score", 100) < 50)
        kpi_data = [
            ["Total Monitored Machines", "Average Fleet Health", "Critical Machines (<50)", "Active Tasks"],
            [str(total), f"{avg_health} / 100", str(critical), str(len(maintenance_tasks))],
        ]
        kpi_table = Table(kpi_data, colWidths=[1.8 * inch] * 4)
        kpi_table.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1D4ED8")),
                    ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                    ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                    ("ALIGN", (0, 0), (-1, -1), "CENTER"),
                    ("BACKGROUND", (0, 1), (-1, 1), colors.HexColor("#EFF6FF")),
                    ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#BFDBFE")),
                    ("FONTSIZE", (0, 0), (-1, -1), 9),
                    ("TOPPADDING", (0, 0), (-1, -1), 6),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
                ]
            )
        )
        elements.append(kpi_table)
        elements.append(Spacer(1, 12))

        # Machine Health Table
        elements.append(Paragraph("1. Machine Health & RUL Summary", section_style))
        m_rows = [["ID", "Machine Name", "Status", "Health", "Fail Prob", "RUL (Days)"]]
        for m in machines[:30]:
            m_rows.append(
                [
                    str(m.get("machine_id", "")),
                    str(m.get("name", ""))[:26],
                    str(m.get("status", "")),
                    f"{m.get('health_score', 0):.1f}",
                    f"{m.get('failure_probability', 0)*100:.1f}%",
                    f"{m.get('rul_days', 0):.1f}",
                ]
            )
        m_table = Table(m_rows, colWidths=[0.65 * inch, 2.2 * inch, 1.15 * inch, 0.8 * inch, 0.9 * inch, 0.9 * inch])
        m_table.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1E40AF")),
                    ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                    ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                    ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#CBD5E1")),
                    ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F8FAFC")]),
                    ("FONTSIZE", (0, 0), (-1, -1), 8.5),
                    ("TOPPADDING", (0, 0), (-1, -1), 5),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
                ]
            )
        )
        elements.append(m_table)

        # Maintenance Priority Table
        elements.append(Paragraph("2. Prioritized Maintenance Schedule", section_style))
        t_rows = [["Machine", "Priority", "Issue", "Recommended Action", "Due Date"]]
        for t in maintenance_tasks[:25]:
            t_rows.append(
                [
                    str(t.get("machine_id", "")),
                    str(t.get("priority", "")),
                    str(t.get("issue", ""))[:24],
                    str(t.get("recommendation", ""))[:46],
                    str(t.get("scheduled_date", "")),
                ]
            )
        if len(t_rows) == 1:
            t_rows.append(["-", "-", "No pending maintenance tasks", "-", "-"])

        t_table = Table(t_rows, colWidths=[0.75 * inch, 0.8 * inch, 1.65 * inch, 2.55 * inch, 0.95 * inch])
        t_table.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1E40AF")),
                    ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                    ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                    ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#CBD5E1")),
                    ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F8FAFC")]),
                    ("FONTSIZE", (0, 0), (-1, -1), 8),
                    ("TOPPADDING", (0, 0), (-1, -1), 5),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
                ]
            )
        )
        elements.append(t_table)
        doc.build(elements)
