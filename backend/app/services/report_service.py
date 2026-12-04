"""
Downloadable CSV and PDF Report Generator for FoodOps AI
Generates live tenant-scoped operational reports using ReportLab and Pandas.
"""

import io
from typing import Dict, Any
import pandas as pd
from reportlab.lib.pagesizes import letter
from reportlab.lib import colors
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle
from reportlab.lib.styles import getSampleStyleSheet
from sqlalchemy import func, case
from sqlalchemy.orm import Session

from backend.app.db.models import Order, Outlet, Organization


def build_orders_csv_bytes(db: Session, org_id: int, limit: int = 2000) -> bytes:
    """Export tenant orders + AI risk predictions to CSV bytes."""
    rows = (
        db.query(Order, Outlet.name)
        .outerjoin(Outlet, Order.outlet_id == Outlet.id)
        .filter(Order.organization_id == org_id)
        .order_by(Order.priority_risk_score.desc())
        .limit(limit)
        .all()
    )
    data = []
    for o, outlet_name in rows:
        data.append({
            "order_id": o.order_id,
            "outlet": outlet_name or "",
            "zone": o.zone_name or "",
            "status": o.order_status,
            "distance_km": o.distance_km,
            "preparation_time_min": o.preparation_time_min,
            "traffic": o.traffic,
            "weather": o.weather,
            "predicted_delivery_min": o.predicted_delivery_min,
            "conformal_lower_min": o.conformal_lower_min,
            "conformal_upper_min": o.conformal_upper_min,
            "actual_delivery_min": o.actual_delivery_min,
            "delay_probability": o.delay_probability,
            "dissatisfaction_probability": o.dissatisfaction_probability,
            "priority_risk_score": o.priority_risk_score,
            "risk_category": o.risk_category,
            "is_anomaly": o.is_anomaly,
            "intervention_status": o.intervention_status,
            "customer_rating": o.customer_rating,
            "satisfaction": o.satisfaction,
        })
    df = pd.DataFrame(data)
    return df.to_csv(index=False).encode("utf-8")


def build_executive_pdf_bytes(db: Session, org: Organization) -> bytes:
    """Generate a live PDF operational intelligence report for the tenant organization."""
    buf = io.BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=letter)
    styles = getSampleStyleSheet()
    elements = []

    elements.append(Paragraph(f"FoodOps AI — Executive Operations Report", styles["Title"]))
    elements.append(Paragraph(f"Organization: {org.name} (Mode: {org.environment_mode})", styles["Heading2"]))
    elements.append(Spacer(1, 10))

    total_orders = db.query(func.count(Order.id)).filter(Order.organization_id == org.id).scalar() or 0
    avg_deliv = db.query(func.avg(Order.actual_delivery_min)).filter(Order.organization_id == org.id).scalar() or 0.0
    avg_prep = db.query(func.avg(Order.preparation_time_min)).filter(Order.organization_id == org.id).scalar() or 0.0
    delayed = db.query(func.count(Order.id)).filter(Order.organization_id == org.id, Order.actual_delivery_min > 40.0).scalar() or 0
    critical = db.query(func.count(Order.id)).filter(Order.organization_id == org.id, Order.priority_risk_score >= 70.0).scalar() or 0
    anomalies = db.query(func.count(Order.id)).filter(Order.organization_id == org.id, Order.is_anomaly == True).scalar() or 0
    avg_rating = db.query(func.avg(Order.customer_rating)).filter(Order.organization_id == org.id, Order.customer_rating.isnot(None)).scalar() or 0.0

    summary_rows = [
        ["Metric", "Measured Value"],
        ["Total Tenant Orders", f"{total_orders:,}"],
        ["Average Delivery Duration", f"{avg_deliv:.1f} min"],
        ["Average Kitchen Prep Time", f"{avg_prep:.1f} min"],
        ["SLA Breach Rate (>40 min)", f"{(delayed / max(1, total_orders) * 100):.1f}% ({delayed:,} orders)"],
        ["Critical Risk Queue (Score >= 70)", f"{critical:,} orders"],
        ["Isolation Forest Anomalies", f"{anomalies:,} orders"],
        ["Mean Customer Rating (Rated Only)", f"{avg_rating:.2f} / 5.0"],
    ]

    t1 = Table(summary_rows, colWidths=[260, 220])
    t1.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1E293B")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("PADDING", (0, 0), (-1, -1), 6),
    ]))
    elements.append(t1)
    elements.append(Spacer(1, 16))

    elements.append(Paragraph("Outlet Performance Comparison", styles["Heading2"]))
    outlet_stats = (
        db.query(
            Outlet.name,
            Outlet.zone_name,
            func.count(Order.id).label("cnt"),
            func.avg(Order.actual_delivery_min).label("avg_d"),
            func.avg(Order.preparation_time_min).label("avg_p"),
            func.sum(case((Order.actual_delivery_min > 40.0, 1), else_=0)).label("del_cnt"),
        )
        .join(Order, Order.outlet_id == Outlet.id)
        .filter(Order.organization_id == org.id)
        .group_by(Outlet.id)
        .all()
    )
    out_rows = [["Outlet", "Zone", "Orders", "Avg Deliv", "Avg Prep", "Delay %"]]
    for o in outlet_stats:
        d_pct = (o.del_cnt / max(1, o.cnt)) * 100.0
        out_rows.append([
            o.name[:24], o.zone_name, str(o.cnt),
            f"{float(o.avg_d or 0):.1f}m", f"{float(o.avg_p or 0):.1f}m", f"{d_pct:.1f}%"
        ])

    t2 = Table(out_rows, colWidths=[150, 90, 55, 65, 65, 55])
    t2.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#3B82F6")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("PADDING", (0, 0), (-1, -1), 5),
    ]))
    elements.append(t2)
    elements.append(Spacer(1, 14))
    elements.append(Paragraph(
        "Disclosure: Derived from FoodOps AI tenant database seeded with the canonical 5,500-record synthetic "
        "prototype dataset and simulated operational overlays. Correlational patterns do not imply proven causation.",
        styles["Italic"],
    ))

    doc.build(elements)
    return buf.getvalue()
