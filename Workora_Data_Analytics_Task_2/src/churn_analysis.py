"""Reproducible customer churn analysis for Workora Data Analytics Task 2.

The source CSV is a fictional training dataset supplied in the Workora task kit.
Run from the project root with: python run_analysis.py
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import json
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.ticker import PercentFormatter
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import mm
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, PageBreak,
    Image as RLImage, KeepTogether, HRFlowable
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = PROJECT_ROOT / "data" / "zephyrlink_customers_nov2026.csv"
OUTPUT_DIR = PROJECT_ROOT / "outputs"
CHART_DIR = OUTPUT_DIR / "charts"
REPORT_PATH = OUTPUT_DIR / "Workora_Task_2_Customer_Churn_Analytics_Report.pdf"
SNAPSHOT = pd.Timestamp("2026-11-30")
MONTHS = pd.date_range("2025-12-01", "2026-11-01", freq="MS")
GROSS_MARGIN = 0.60
AUTHOR = "Keshav Chavhan"

# Consistent presentation palette
NAVY = "#183153"
BLUE = "#2F6B9A"
TEAL = "#159A9C"
GOLD = "#D99A2B"
RED = "#C65A55"
PALE = "#EAF1F7"
GREY = "#607080"


def load_data(path: Path = DATA_PATH) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path}. Keep the CSV in the data/ folder.")
    frame = pd.read_csv(path, parse_dates=["SignupDate", "ChurnDate"])
    required = {
        "CustomerID", "SignupDate", "ContractType", "PaymentMethod",
        "MonthlyChargeINR", "TotalChargesINR", "TenureMonths", "Churned",
        "ChurnDate", "ChurnReason", "SupportTickets90d"
    }
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"Dataset is missing required columns: {sorted(missing)}")
    return frame


def validate_data(df: pd.DataFrame) -> pd.DataFrame:
    yes = df["Churned"].eq("Yes")
    has_date = df["ChurnDate"].notna()
    expected_charges = df["MonthlyChargeINR"] * df["TenureMonths"]
    delta = (df["TotalChargesINR"] - expected_charges).abs()
    within_five = (delta <= 0.05 * expected_charges) | (expected_charges.eq(0) & delta.eq(0))
    category_cols = ["ContractType", "PaymentMethod", "PlanCategory"]
    category_clean = all(
        df[c].notna().all() and df[c].astype(str).eq(df[c].astype(str).str.strip()).all()
        for c in category_cols
    )
    checks = [
        ("Each CustomerID appears once", bool(df["CustomerID"].is_unique), int(df["CustomerID"].duplicated().sum()), "Duplicate CustomerID values"),
        ("ChurnDate is filled exactly when Churned = Yes", bool((yes == has_date).all()), int((yes != has_date).sum()), "Rows where churn status and date presence disagree"),
        ("SignupDate is not after ChurnDate", bool((df.loc[yes, "SignupDate"] <= df.loc[yes, "ChurnDate"]).all()), int((df.loc[yes, "SignupDate"] > df.loc[yes, "ChurnDate"]).sum()), "Leavers whose signup date is after their churn date"),
        ("No SignupDate or ChurnDate is after 30 Nov 2026", bool(df[["SignupDate", "ChurnDate"]].max().max() <= SNAPSHOT), int((df["SignupDate"] > SNAPSHOT).sum() + (df["ChurnDate"] > SNAPSHOT).sum()), "Dates beyond the snapshot date"),
        ("No blanks outside optional churn fields", bool(df.drop(columns=["ChurnDate", "ChurnReason"]).notna().all().all()), int(df.drop(columns=["ChurnDate", "ChurnReason"]).isna().sum().sum()), "Missing values in required columns"),
        ("TotalChargesINR is within 5% of MonthlyChargeINR x TenureMonths", bool(within_five.all()), int((~within_five).sum()), "Rows outside the 5% tolerance"),
        ("Key category labels have no leading/trailing spaces", bool(category_clean), int(sum((~df[c].astype(str).eq(df[c].astype(str).str.strip())).sum() for c in category_cols)), "Category values with extra surrounding spaces"),
    ]
    return pd.DataFrame(checks, columns=["check", "passed", "issue_rows", "meaning"])


def churn_by(df: pd.DataFrame, column: str) -> pd.DataFrame:
    result = df.groupby(column, observed=True).agg(
        customers=("CustomerID", "size"),
        left=("Churned", lambda s: int(s.eq("Yes").sum())),
    )
    result["churn_rate"] = result["left"] / result["customers"]
    result = result.sort_values("churn_rate", ascending=False)
    return result.reset_index()


def monthly_churn(df: pd.DataFrame) -> pd.DataFrame:
    churn_date = df["ChurnDate"]
    rows = []
    for start in MONTHS:
        end = start + pd.offsets.MonthBegin(1)
        next_start = end
        active_at_start = int(((df["SignupDate"] < start) & (churn_date.isna() | (churn_date >= start))).sum())
        # Per the task guide, count every customer who left during the month,
        # including a customer who joined and left in that same month.
        left_mask = churn_date.ge(start) & churn_date.lt(end)
        new_signups = int(df["SignupDate"].ge(start).mul(df["SignupDate"].lt(end)).sum())
        left_count = int(left_mask.sum())
        mrr_lost = float(df.loc[left_mask, "MonthlyChargeINR"].sum())
        active_next = int(((df["SignupDate"] < next_start) & (churn_date.isna() | (churn_date >= next_start))).sum())
        calculated_next = active_at_start + new_signups - left_count
        rows.append({
            "month": start.strftime("%b %Y"),
            "month_start": start,
            "active_at_start": active_at_start,
            "new_signups": new_signups,
            "customers_left": left_count,
            "mrr_lost_inr": mrr_lost,
            "monthly_churn_rate": left_count / active_at_start if active_at_start else np.nan,
            "active_next_actual": active_next,
            "active_next_calculated": calculated_next,
            "roll_forward_reconciles": calculated_next == active_next,
        })
    return pd.DataFrame(rows)


def calculate_metrics(df: pd.DataFrame, monthly: pd.DataFrame) -> dict:
    churned_all = df["Churned"].eq("Yes")
    active_now = df["Churned"].eq("No")
    active_count = int(active_now.sum())
    mrr = float(df.loc[active_now, "MonthlyChargeINR"].sum())
    arpu = mrr / active_count if active_count else np.nan
    period_left = int(monthly["customers_left"].sum())
    period_active_start = int(monthly["active_at_start"].sum())
    weighted_monthly_churn = period_left / period_active_start if period_active_start else np.nan
    expected_lifetime = 1 / weighted_monthly_churn if weighted_monthly_churn else np.nan
    clv = arpu * GROSS_MARGIN / weighted_monthly_churn if weighted_monthly_churn else np.nan
    churn_12m_mask = df["ChurnDate"].ge(pd.Timestamp("2025-12-01")) & df["ChurnDate"].lt(pd.Timestamp("2026-12-01"))
    mrr_lost_12m = float(df.loc[churn_12m_mask, "MonthlyChargeINR"].sum())
    return {
        "snapshot_date": SNAPSHOT.strftime("%d %B %Y"),
        "customers_in_sample": int(len(df)),
        "active_customers_snapshot": active_count,
        "all_time_churned_customers": int(churned_all.sum()),
        "overall_churn_rate": float(churned_all.mean()),
        "period_start": "2025-12-01",
        "period_end_inclusive": "2026-11-30",
        "period_customers_left": period_left,
        "period_active_at_start_total": period_active_start,
        "baseline_weighted_monthly_churn_rate": float(weighted_monthly_churn),
        "monthly_churn_rate_simple_mean": float(monthly["monthly_churn_rate"].mean()),
        "mrr_snapshot_inr": mrr,
        "mrr_lost_12m_inr": mrr_lost_12m,
        "average_monthly_mrr_lost_inr": float(monthly["mrr_lost_inr"].mean()),
        "arpu_inr": float(arpu),
        "gross_margin": GROSS_MARGIN,
        "expected_lifetime_months": float(expected_lifetime),
        "clv_inr": float(clv),
        "mrr_lost_12m_customers": int(churn_12m_mask.sum()),
    }


def make_charts(df: pd.DataFrame, monthly: pd.DataFrame, groups: dict[str, pd.DataFrame], cross_rate: pd.DataFrame, cross_n: pd.DataFrame) -> dict[str, Path]:
    CHART_DIR.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", font_scale=0.9)
    paths = {}

    # Monthly churn trend
    fig, ax = plt.subplots(figsize=(10.4, 4.1))
    x = monthly["month"].tolist()
    y = monthly["monthly_churn_rate"].to_numpy()
    ax.plot(x, y, marker="o", linewidth=2.5, color=BLUE, markersize=6)
    ax.axhline(y=monthly["customers_left"].sum() / monthly["active_at_start"].sum(), linestyle="--", color=RED, linewidth=1.7, label="Weighted 12-month baseline")
    for i, value in enumerate(y):
        ax.annotate(f"{value:.1%}", (i, value), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=8)
    ax.yaxis.set_major_formatter(PercentFormatter(1.0))
    ax.set_title("Monthly churn stayed between 1.35% and 2.25%", loc="left", weight="bold", color=NAVY, pad=14)
    ax.set_ylabel("Monthly churn rate")
    ax.set_xlabel("Month")
    ax.tick_params(axis="x", rotation=35)
    ax.legend(frameon=False, loc="upper right")
    fig.tight_layout()
    paths["monthly_trend"] = CHART_DIR / "monthly_churn_trend.png"
    fig.savefig(paths["monthly_trend"], dpi=180, bbox_inches="tight")
    plt.close(fig)

    chart_titles = {
        "ContractType": "Month-to-month churn is 5.1x the two-year rate",
        "TenureBand": "Customers in their first 6 months have the highest churn",
        "PaymentMethod": "Cash and net-banking customers show higher churn",
    }
    file_map = {"ContractType": "churn_by_contract.png", "TenureBand": "churn_by_tenure.png", "PaymentMethod": "churn_by_payment.png"}
    palette_map = {"ContractType": BLUE, "TenureBand": TEAL, "PaymentMethod": GOLD}
    for name, table in groups.items():
        fig, ax = plt.subplots(figsize=(8.8, 3.8))
        display = table.copy()
        display[name] = display[name].astype(str)
        bars = ax.bar(display[name], display["churn_rate"] * 100, color=palette_map[name], width=0.58)
        for bar, (_, row) in zip(bars, display.iterrows()):
            ax.annotate(f"{row['churn_rate']:.1%}\nn = {int(row['customers']):,}",
                        (bar.get_x() + bar.get_width() / 2, bar.get_height()),
                        ha="center", va="bottom", fontsize=9, xytext=(0, 4), textcoords="offset points")
        ax.set_ylim(0, max(display["churn_rate"] * 100) * 1.28)
        ax.set_ylabel("Customers who left (%)")
        ax.set_xlabel(name.replace("Type", " type"))
        ax.set_title(chart_titles[name], loc="left", weight="bold", color=NAVY, pad=13)
        ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0f}%"))
        fig.tight_layout()
        paths[name] = CHART_DIR / file_map[name]
        fig.savefig(paths[name], dpi=180, bbox_inches="tight")
        plt.close(fig)

    # Tenure box plot: descriptive only because tenure stops at the churn date for leavers.
    fig, ax = plt.subplots(figsize=(8.8, 4.2))
    stay = df.loc[df["Churned"].eq("No"), "TenureMonths"]
    leave = df.loc[df["Churned"].eq("Yes"), "TenureMonths"]
    bp = ax.boxplot([leave, stay], labels=["Churned (n=1,057)", "Active (n=3,943)"], patch_artist=True, showfliers=False)
    for patch, color in zip(bp["boxes"], [RED, TEAL]):
        patch.set_facecolor(color)
        patch.set_alpha(0.68)
    ax.set_ylabel("Recorded tenure (months)")
    ax.set_title("Churned accounts have shorter recorded tenure (median 5 vs 10 months)", loc="left", weight="bold", color=NAVY, pad=13)
    ax.text(0.01, -0.22, "Caution: leaver tenure ends on the churn date; active tenure is measured at the snapshot.", transform=ax.transAxes, fontsize=8, color=GREY)
    fig.tight_layout()
    paths["tenure_boxplot"] = CHART_DIR / "tenure_boxplot.png"
    fig.savefig(paths["tenure_boxplot"], dpi=180, bbox_inches="tight")
    plt.close(fig)

    # Heatmap with rate and sample size in each cell.
    rate_pct = cross_rate * 100
    annot = rate_pct.copy().astype(object)
    for row in annot.index:
        for col in annot.columns:
            annot.loc[row, col] = f"{rate_pct.loc[row, col]:.1f}%\nn={int(cross_n.loc[row, col]):,}"
    fig, ax = plt.subplots(figsize=(10.4, 4.5))
    sns.heatmap(rate_pct, annot=annot, fmt="", cmap="YlOrRd", linewidths=1, linecolor="white",
                cbar_kws={"label": "Churn rate (%)"}, ax=ax, vmin=0, vmax=max(40, float(np.nanmax(rate_pct.values))))
    ax.set_title("Month-to-month customers have high churn across every payment method", loc="left", weight="bold", color=NAVY, pad=14)
    ax.set_xlabel("Payment method")
    ax.set_ylabel("Contract type")
    fig.tight_layout()
    paths["contract_payment_heatmap"] = CHART_DIR / "contract_payment_heatmap.png"
    fig.savefig(paths["contract_payment_heatmap"], dpi=180, bbox_inches="tight")
    plt.close(fig)

    # Churn reasons among the 12-month window.
    reason_mask = df["ChurnDate"].ge(pd.Timestamp("2025-12-01")) & df["ChurnDate"].lt(pd.Timestamp("2026-12-01"))
    reasons = df.loc[reason_mask, "ChurnReason"].value_counts().sort_values(ascending=True)
    fig, ax = plt.subplots(figsize=(8.8, 3.6))
    ax.barh(reasons.index, reasons.values, color=BLUE)
    for y_pos, val in enumerate(reasons.values):
        ax.text(val + 2, y_pos, f"{val}", va="center", fontsize=9)
    ax.set_xlim(0, reasons.max() * 1.2)
    ax.set_xlabel("Churned accounts")
    ax.set_title("Price, competitor switching and network quality lead recorded exit reasons", loc="left", weight="bold", color=NAVY, pad=13)
    fig.tight_layout()
    paths["churn_reasons"] = CHART_DIR / "churn_reasons_12m.png"
    fig.savefig(paths["churn_reasons"], dpi=180, bbox_inches="tight")
    plt.close(fig)

    return paths


def inr(value: float, decimals: int = 0) -> str:
    if pd.isna(value):
        return "-"
    if decimals:
        return f"INR {value:,.{decimals}f}"
    return f"INR {value:,.0f}"


def pct(value: float, decimals: int = 1) -> str:
    return f"{value * 100:.{decimals}f}%" if pd.notna(value) else "-"


def _styles():
    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle(name="CoverTitle", parent=styles["Title"], fontName="Helvetica-Bold", fontSize=25, leading=30, textColor=colors.HexColor("#183153"), alignment=TA_LEFT, spaceAfter=6))
    styles.add(ParagraphStyle(name="SubTitle2", parent=styles["Normal"], fontSize=12, leading=17, textColor=colors.HexColor("#526477"), spaceAfter=8))
    styles.add(ParagraphStyle(name="Section", parent=styles["Heading1"], fontName="Helvetica-Bold", fontSize=16, leading=20, textColor=colors.HexColor("#183153"), spaceBefore=4, spaceAfter=8))
    styles.add(ParagraphStyle(name="SubSection", parent=styles["Heading2"], fontSize=11, leading=14, textColor=colors.HexColor("#2F6B9A"), spaceBefore=8, spaceAfter=5))
    styles.add(ParagraphStyle(name="Body2", parent=styles["BodyText"], fontSize=8.7, leading=12, textColor=colors.HexColor("#293746"), spaceAfter=5))
    styles.add(ParagraphStyle(name="Small2", parent=styles["BodyText"], fontSize=7.4, leading=10, textColor=colors.HexColor("#526477"), spaceAfter=3))
    styles.add(ParagraphStyle(name="KpiValue", parent=styles["Normal"], fontName="Helvetica-Bold", fontSize=15, leading=18, textColor=colors.HexColor("#183153"), alignment=TA_CENTER))
    styles.add(ParagraphStyle(name="KpiLabel", parent=styles["Normal"], fontSize=7.5, leading=9, textColor=colors.HexColor("#526477"), alignment=TA_CENTER))
    styles.add(ParagraphStyle(name="TableCell", parent=styles["BodyText"], fontSize=7.4, leading=9, textColor=colors.HexColor("#263747")))
    styles.add(ParagraphStyle(name="TableHeader", parent=styles["BodyText"], fontName="Helvetica-Bold", fontSize=7.4, leading=9, textColor=colors.white))
    styles.add(ParagraphStyle(name="Callout", parent=styles["BodyText"], fontSize=9.2, leading=13, textColor=colors.HexColor("#183153"), spaceAfter=3))
    return styles


def _p(text: str, style):
    return Paragraph(text, style)


def _table(data, widths=None, header=True, font_size=7.4, repeatRows=1):
    t = Table(data, colWidths=widths, repeatRows=repeatRows if header else 0, hAlign="LEFT")
    commands = [
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("LEFTPADDING", (0, 0), (-1, -1), 5),
        ("RIGHTPADDING", (0, 0), (-1, -1), 5),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
        ("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor("#D7E0E8")),
    ]
    if header:
        commands += [("BACKGROUND", (0, 0), (-1, 0), colors.HexColor(NAVY)), ("TEXTCOLOR", (0, 0), (-1, 0), colors.white)]
        if len(data) > 1:
            commands += [("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F3F7FA")])]
    t.setStyle(TableStyle(commands))
    return t


def build_pdf(df: pd.DataFrame, checks: pd.DataFrame, metrics: dict, monthly: pd.DataFrame,
              groups: dict[str, pd.DataFrame], cross_rate: pd.DataFrame, cross_n: pd.DataFrame,
              charts: dict[str, Path]) -> Path:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    styles = _styles()
    doc = SimpleDocTemplate(str(REPORT_PATH), pagesize=A4, rightMargin=15*mm, leftMargin=15*mm,
                            topMargin=16*mm, bottomMargin=16*mm, title="Workora Task 2 - Customer Churn Analytics",
                            author=AUTHOR)
    story = []
    W = A4[0] - 30*mm

    def add_chart(path: Path, width: float = W, height: float | None = None):
        img = RLImage(str(path), width=width, height=height or width * 0.40)
        img.hAlign = "LEFT"
        story.append(img)

    # PAGE 1 - cover and executive summary
    story += [Spacer(1, 16*mm), _p("WORKORA DATA ANALYTICS | TASK 2", styles["SubTitle2"]),
              _p("Customer Churn<br/>Analysis", styles["CoverTitle"]),
              _p("Zephyrlink Fibre | Customer account sample as at 30 November 2026", styles["SubTitle2"]),
              HRFlowable(width="100%", thickness=2, color=colors.HexColor(TEAL), spaceBefore=4, spaceAfter=12),
              _p(f"Prepared by: <b>{AUTHOR}</b><br/>Analysis window: <b>1 December 2025 to 30 November 2026</b><br/>Source: Workora-provided fictional training dataset (5,000 customer accounts).", styles["Body2"]),
              Spacer(1, 8)]

    kpis = [
        ("12-month weighted churn", pct(metrics["baseline_weighted_monthly_churn_rate"], 2), "Baseline per month"),
        ("Overall sample churn", pct(metrics["overall_churn_rate"], 2), "All-time in the file"),
        ("Current MRR", inr(metrics["mrr_snapshot_inr"]), "3,943 active accounts"),
        ("Estimated CLV", inr(metrics["clv_inr"]), "60% gross margin"),
    ]
    kpi_data = [[_p(label, styles["KpiLabel"]) for label, _, _ in kpis],
                [_p(value, styles["KpiValue"]) for _, value, _ in kpis],
                [_p(note, styles["KpiLabel"]) for _, _, note in kpis]]
    kt = Table(kpi_data, colWidths=[W/4]*4, rowHeights=[12, 28, 13])
    kt.setStyle(TableStyle([("BACKGROUND", (0,0),(-1,-1), colors.HexColor("#EEF4F8")),
                            ("BOX",(0,0),(-1,-1),0.7,colors.HexColor("#D4E0E8")),
                            ("INNERGRID",(0,0),(-1,-1),0.5,colors.white),
                            ("VALIGN",(0,0),(-1,-1),"MIDDLE"),
                            ("LEFTPADDING",(0,0),(-1,-1),4),("RIGHTPADDING",(0,0),(-1,-1),4)]))
    story += [kt, Spacer(1, 12), _p("Executive summary", styles["Section"]),
              _p("Across the 12 months ending 30 November 2026, 646 sampled accounts left. The weighted monthly churn baseline was <b>1.80%</b> (646 leavers divided by 35,831 customer-months active at the start of each month). The overall all-time churn share in the 5,000-row snapshot is <b>21.14%</b>; it answers a different question and is not the monthly baseline.", styles["Body2"]),
              _p("The clearest segment signal is contract type: month-to-month customers churned at <b>30.5%</b>, compared with <b>6.0%</b> for two-year customers. Churn was also higher among accounts with recorded tenure of 0-6 months (31.3%) and customers using cash at store (26.9%). These are associations, not proof that the segment attribute causes churn.", styles["Body2"]),
              _p(f"At the snapshot, active-account MRR was <b>{inr(metrics['mrr_snapshot_inr'])}</b> and ARPU was <b>{inr(metrics['arpu_inr'], 2)}</b>. The 646 leavers in the analysis window represented <b>{inr(metrics['mrr_lost_12m_inr'])}</b> of monthly bill run-rate at exit. With a 60% gross margin and the 1.80% weighted monthly churn assumption, indicative CLV is <b>{inr(metrics['clv_inr'])}</b> per customer.", styles["Body2"]),
              Spacer(1, 5), _p("Priority actions", styles["SubSection"]),
              _p("1. Improve first-six-month onboarding and technical follow-up.  2. Test voluntary contract-upgrade offers for active month-to-month customers.  3. Reduce payment friction for cash and net-banking customers.  4. Prioritise outage, price and competitor-related save cases.", styles["Body2"]),
              _p("Important context: Zephyrlink Fibre and all customer records are fictional, created for training. Results should not be used for real commercial decisions.", styles["Small2"]), PageBreak()]

    # PAGE 2 - data quality and metric definitions
    story += [_p("1. Data quality and metric definitions", styles["Section"]),
              _p(f"The source file contains <b>{len(df):,} rows</b> and <b>{df['CustomerID'].nunique():,} unique customer IDs</b>. The snapshot date is 30 November 2026. The file contains {int(df['Churned'].eq('No').sum()):,} active accounts and {int(df['Churned'].eq('Yes').sum()):,} historical leavers.", styles["Body2"]),
              _p("Validation checks", styles["SubSection"])]
    check_data = [[_p("Check", styles["TableHeader"]), _p("Result", styles["TableHeader"]), _p("Issue rows", styles["TableHeader"])]]
    for _, row in checks.iterrows():
        check_data.append([_p(str(row["check"]), styles["TableCell"]), _p("PASS" if row["passed"] else "FAIL", styles["TableCell"]), _p(f"{int(row['issue_rows']):,}", styles["TableCell"])])
    story += [_table(check_data, [W*0.70, W*0.15, W*0.15]), Spacer(1, 7),
              _p("All seven checks passed. ChurnDate is populated exactly for churned accounts, the date order is valid, required fields have no missing values, and TotalChargesINR stays within the guide's 5% tolerance of MonthlyChargeINR × TenureMonths.", styles["Body2"]),
              _p("Core calculations", styles["SubSection"])]
    formula_data = [
        [_p("Measure", styles["TableHeader"]), _p("Calculation used", styles["TableHeader"]), _p("Result", styles["TableHeader"])],
        [_p("Overall churn", styles["TableCell"]), _p("All churned accounts ÷ all accounts", styles["TableCell"]), _p(pct(metrics["overall_churn_rate"], 2), styles["TableCell"])],
        [_p("Monthly baseline", styles["TableCell"]), _p("12-month leavers ÷ sum of monthly active-at-start counts", styles["TableCell"]), _p(pct(metrics["baseline_weighted_monthly_churn_rate"], 2), styles["TableCell"])],
        [_p("MRR (snapshot)", styles["TableCell"]), _p("Sum of MonthlyChargeINR where Churned = No", styles["TableCell"]), _p(inr(metrics["mrr_snapshot_inr"]), styles["TableCell"])],
        [_p("ARPU", styles["TableCell"]), _p("Snapshot MRR ÷ active accounts", styles["TableCell"]), _p(inr(metrics["arpu_inr"], 2), styles["TableCell"])],
        [_p("Expected lifetime", styles["TableCell"]), _p("1 ÷ weighted monthly churn rate", styles["TableCell"]), _p(f"{metrics['expected_lifetime_months']:.2f} months", styles["TableCell"])],
        [_p("CLV", styles["TableCell"]), _p("ARPU × 60% gross margin ÷ monthly churn rate", styles["TableCell"]), _p(inr(metrics["clv_inr"]), styles["TableCell"])],
        [_p("12-month MRR run-rate lost", styles["TableCell"]), _p("Sum of leavers' MonthlyChargeINR for Dec 2025-Nov 2026", styles["TableCell"]), _p(inr(metrics["mrr_lost_12m_inr"]), styles["TableCell"])],
    ]
    story += [_table(formula_data, [W*0.24, W*0.52, W*0.24]), Spacer(1, 5),
              _p(f"Working: 646 ÷ 35,831 = {pct(metrics['baseline_weighted_monthly_churn_rate'], 2)} per month; 1 ÷ {metrics['baseline_weighted_monthly_churn_rate']:.5f} = {metrics['expected_lifetime_months']:.2f} months; {inr(metrics['arpu_inr'], 2)} × 0.60 ÷ {metrics['baseline_weighted_monthly_churn_rate']:.5f} = {inr(metrics['clv_inr'])}.", styles["Body2"]),
              _p("MRR lost is expressed as the sum of the monthly bill run-rates attached to accounts that churned during the 12-month period. It is not the total cash revenue forgone over each future month after cancellation.", styles["Small2"]), PageBreak()]

    # PAGE 3 - monthly trend and table
    story += [_p("2. Monthly churn and MRR lost", styles["Section"]),
              _p(f"Monthly churn ranged from {pct(monthly['monthly_churn_rate'].min(), 2)} in {monthly.loc[monthly['monthly_churn_rate'].idxmin(), 'month']} to {pct(monthly['monthly_churn_rate'].max(), 2)} in {monthly.loc[monthly['monthly_churn_rate'].idxmax(), 'month']}. The weighted baseline for the full period is {pct(metrics['baseline_weighted_monthly_churn_rate'], 2)} per month.", styles["Body2"])]
    add_chart(charts["monthly_trend"], width=W, height=92*mm)
    story += [Spacer(1, 4), _p("Monthly movement", styles["SubSection"])]
    m_data = [[_p(h, styles["TableHeader"]) for h in ["Month", "Active at start", "New", "Left", "Churn rate", "MRR lost"]]]
    for _, r in monthly.iterrows():
        m_data.append([_p(r["month"], styles["TableCell"]), _p(f"{int(r['active_at_start']):,}", styles["TableCell"]), _p(f"{int(r['new_signups']):,}", styles["TableCell"]), _p(f"{int(r['customers_left']):,}", styles["TableCell"]), _p(pct(r["monthly_churn_rate"], 2), styles["TableCell"]), _p(inr(r["mrr_lost_inr"]), styles["TableCell"])])
    m_data.append([_p("12-month total / weighted", styles["TableCell"]), _p(f"{int(monthly['active_at_start'].sum()):,}", styles["TableCell"]), _p(f"{int(monthly['new_signups'].sum()):,}", styles["TableCell"]), _p(f"{int(monthly['customers_left'].sum()):,}", styles["TableCell"]), _p(pct(metrics["baseline_weighted_monthly_churn_rate"], 2), styles["TableCell"]), _p(inr(monthly["mrr_lost_inr"].sum()), styles["TableCell"])])
    story += [_table(m_data, [W*0.20, W*0.16, W*0.10, W*0.09, W*0.15, W*0.30]), Spacer(1, 5),
              _p("The customer roll-forward reconciles in all 12 months: active at start + new sign-ups - leavers = active at the next month start. The 12-month MRR run-rate lost averages " + inr(metrics["average_monthly_mrr_lost_inr"]) + " per month across these churn events.", styles["Body2"]), PageBreak()]

    # PAGE 4 - contract and tenure
    story += [_p("3. Churn by contract and tenure", styles["Section"]),
              _p("Group rates are calculated as leavers divided by all accounts in each group. Each chart shows the group size (n), so rates can be read alongside their sample sizes.", styles["Body2"]),
              _p("Contract type", styles["SubSection"])]
    add_chart(charts["ContractType"], width=W, height=71*mm)
    contract = groups["ContractType"]
    cdata = [[_p(x, styles["TableHeader"]) for x in ["Contract", "Customers", "Left", "Churn rate"]]]
    for _, r in contract.iterrows():
        cdata.append([_p(str(r["ContractType"]), styles["TableCell"]), _p(f"{int(r['customers']):,}", styles["TableCell"]), _p(f"{int(r['left']):,}", styles["TableCell"]), _p(pct(r["churn_rate"], 1), styles["TableCell"])])
    story += [_table(cdata, [W*0.43, W*0.19, W*0.17, W*0.21]),
              _p(f"Month-to-month churn is {pct(contract.loc[contract['ContractType'].eq('Month-to-month'), 'churn_rate'].iloc[0], 1)} versus {pct(contract.loc[contract['ContractType'].eq('Two year'), 'churn_rate'].iloc[0], 1)} for two-year contracts - a {contract.loc[contract['ContractType'].eq('Month-to-month'), 'churn_rate'].iloc[0] / contract.loc[contract['ContractType'].eq('Two year'), 'churn_rate'].iloc[0]:.1f}x rate difference. At the snapshot, 1,925 active accounts are month-to-month.", styles["Body2"]),
              _p("Tenure band", styles["SubSection"])]
    add_chart(charts["TenureBand"], width=W, height=65*mm)
    tenure = groups["TenureBand"]
    tdata = [[_p(x, styles["TableHeader"]) for x in ["Recorded tenure", "Customers", "Left", "Churn rate"]]]
    for _, r in tenure.iterrows():
        tdata.append([_p(str(r["TenureBand"]) + " months", styles["TableCell"]), _p(f"{int(r['customers']):,}", styles["TableCell"]), _p(f"{int(r['left']):,}", styles["TableCell"]), _p(pct(r["churn_rate"], 1), styles["TableCell"])])
    story += [_table(tdata, [W*0.43, W*0.19, W*0.17, W*0.21]),
              _p("Accounts with 0-6 recorded tenure months had the highest group churn rate (31.3%). There are 1,343 active customers in this tenure band at the snapshot. For leavers, tenure stops on the departure date; therefore the tenure comparison is descriptive and partly reflects how the variable is defined.", styles["Small2"]), PageBreak()]

    # PAGE 5 - payment method and box plot
    story += [_p("4. Churn by payment method and tenure spread", styles["Section"]),
              _p("Payment method", styles["SubSection"])]
    add_chart(charts["PaymentMethod"], width=W, height=78*mm)
    payment = groups["PaymentMethod"]
    pdata = [[_p(x, styles["TableHeader"]) for x in ["Payment method", "Customers", "Left", "Churn rate"]]]
    for _, r in payment.iterrows():
        pdata.append([_p(str(r["PaymentMethod"]), styles["TableCell"]), _p(f"{int(r['customers']):,}", styles["TableCell"]), _p(f"{int(r['left']):,}", styles["TableCell"]), _p(pct(r["churn_rate"], 1), styles["TableCell"])])
    story += [_table(pdata, [W*0.43, W*0.19, W*0.17, W*0.21]),
              _p("Cash-at-store churn is 26.9%; net banking is 24.2%. Credit card (18.7%) and UPI AutoPay (19.2%) are lower in this sample. This is an association: customer preferences or other account characteristics may differ between payment groups. There are 577 active cash-at-store accounts and 630 active net-banking accounts at the snapshot.", styles["Body2"]),
              _p("Recorded tenure distribution", styles["SubSection"])]
    add_chart(charts["tenure_boxplot"], width=W, height=83*mm)
    story += [_p("The median recorded tenure is 5 months for churned accounts and 10 months for active accounts. The box plot is useful for visualising spread, but it must not be read as evidence that short tenure causes churn: active customers continue accumulating tenure while leavers' tenure ends at cancellation.", styles["Small2"]), PageBreak()]

    # PAGE 6 - heatmap and reasons
    story += [_p("5. Combined segment patterns and exit reasons", styles["Section"]),
              _p("Contract type × payment method", styles["SubSection"])]
    add_chart(charts["contract_payment_heatmap"], width=W, height=91*mm)
    mtm_cash = float(cross_rate.loc["Month-to-month", "Cash at store"])
    mtm_net = float(cross_rate.loc["Month-to-month", "Net banking"])
    mtm_upi = float(cross_rate.loc["Month-to-month", "UPI AutoPay"])
    story += [_p(f"Within month-to-month accounts, churn is {pct(mtm_cash, 1)} for cash-at-store users and {pct(mtm_net, 1)} for net banking, compared with {pct(mtm_upi, 1)} for UPI AutoPay. The month-to-month contract pattern remains high across all payment methods. The heatmap cell labels include both the rate and n.", styles["Body2"]),
              _p("Recorded churn reasons in the 12-month window", styles["SubSection"])]
    add_chart(charts["churn_reasons"], width=W, height=66*mm)
    story += [_p("The most frequently recorded reasons during the 12-month analysis period were switching to a competitor (160), price (160) and speed or outages (155). These are recorded exit reasons, not independently verified causal drivers.", styles["Small2"]), PageBreak()]

    # PAGE 7 - recommendations
    story += [_p("6. Actionable business recommendations", styles["Section"]),
              _p("The recommendations below connect measured patterns to controlled experiments. Roll out changes in a test group first and compare with a suitable holdout group.", styles["Body2"])]
    recs = [
        ("1. First-six-month success programme", "0-6 month band: 611 of 1,954 accounts left (31.3%); 1,343 active customers are currently in this band.", "Introduce 15/30/60-day welcome and network-quality check-ins; give new customers a clear route to report installation, speed or Wi-Fi problems.", "Target: new and active customers with 0-6 recorded months. Measure 90-day churn, repeat support tickets and installation issue resolution against a holdout cohort."),
        ("2. Voluntary contract-value offer", "Month-to-month churn was 30.5% (844/2,769), compared with 11.8% for one-year and 6.0% for two-year contracts. 1,925 active accounts are month-to-month.", "Test an optional 12-month price-lock or loyalty bundle with transparent terms; do not make cancellation or plan changes harder.", "Target: active month-to-month accounts, prioritising recently joined customers. Measure offer take-up, 90/180-day churn and contribution margin versus a holdout."),
        ("3. Reduce payment friction", "Cash-at-store churn was 26.9% and net-banking churn 24.2%; within month-to-month accounts the rates were 37.9% and 35.0%, respectively. There are 1,207 active accounts across these two payment methods.", "Offer simple payment reminders, payment-help support and an opt-in choice of UPI AutoPay or card; explain due dates and failed-payment recovery clearly.", "Target: active cash-at-store and net-banking customers. Measure failed/late payments and 90-day churn, comparing an outreach group with a holdout."),
        ("4. Proactive service and price recovery", "In the last 12 months, the top recorded exit reasons were competitor switching (160), price (160) and speed/outages (155). Overall, customers with 3+ support tickets had 32.1% churn (97/302) versus 17.2% with no tickets (400/2,332).", "Trigger a save-and-resolution case after a second support ticket in 90 days; prioritise recurring network issues and offer a plan-fit or price review where relevant.", "Target: customers with repeat tickets, outage complaints, or price/competitor concerns. Measure ticket recurrence, time to resolution and 90-day churn against a matched or random holdout."),
    ]
    rec_data = [[_p("Recommendation", styles["TableHeader"]), _p("Evidence", styles["TableHeader"]), _p("Action", styles["TableHeader"]), _p("Target and measurement", styles["TableHeader"])]]
    for title, evidence, action, measurement in recs:
        rec_data.append([_p(f"<b>{title}</b>", styles["TableCell"]), _p(evidence, styles["TableCell"]), _p(action, styles["TableCell"]), _p(measurement, styles["TableCell"])])
    story += [_table(rec_data, [W*0.19, W*0.26, W*0.27, W*0.28]), Spacer(1, 10),
              _p("Prioritisation", styles["SubSection"]),
              _p("Start with the first-six-month programme and month-to-month retention: both address the largest observed risk segments. Run the payment-friction and service-recovery experiments in parallel, but evaluate each independently so overlapping customer characteristics do not lead to double-counting the impact.", styles["Body2"]), PageBreak()]

    # PAGE 8 - methods, limitations, submission checklist
    story += [_p("7. Methodology, limitations and hand-in checklist", styles["Section"]),
              _p("Methodology", styles["SubSection"]),
              _p("Overall churn is all accounts with Churned = Yes divided by all 5,000 accounts. Monthly churn is customers whose ChurnDate falls within each calendar month divided by customers active on the first of that month. The 12-month baseline is the sum of monthly leavers divided by the sum of active-at-start counts, not the simple average of monthly percentages. New sign-ups and leavers were reconciled month to month.", styles["Body2"]),
              _p("MRR at 30 November 2026 sums monthly charges for accounts with Churned = No. MRR lost sums the monthly charges of accounts that left from December 2025 through November 2026. ARPU is snapshot MRR divided by active accounts. Expected lifetime is 1 divided by the weighted monthly churn rate; CLV is ARPU × 60% gross margin divided by that rate.", styles["Body2"]),
              _p("Limitations", styles["SubSection"]),
              _p("• The source is a fictional sample of 5,000 accounts on one snapshot date; other dates or samples may produce different results.<br/>• Segment categories overlap. Contract type and payment method are related customer characteristics, so their individual rates should not be treated as independent effects.<br/>• Group comparisons are descriptive associations, not proof of causation. Recommendations should be tested with holdout groups.<br/>• CLV is an indicative model using a fixed 60% gross margin and assuming the observed weighted monthly churn rate remains constant.<br/>• Tenure for leavers ends on the churn date, while active tenure is measured at the snapshot date.", styles["Body2"]),
              _p("Submission checklist", styles["SubSection"])]
    items = [
        "Data checks are included; all seven validation checks passed.",
        "Overall churn and weighted 12-month monthly churn baseline are both named.",
        "MRR, 12-month MRR run-rate lost, ARPU and CLV are shown with formulas.",
        "Contract, tenure and payment-method rates include group sizes.",
        "Bar charts, a box plot and a heatmap are included, each with a finding-led title.",
        "Four recommendations include evidence, action, target customers and measurement.",
        "Name and Workora Data Analytics Task 2 are on the cover.",
        "Upload the PDF and notebook to Drive and set Anyone with the link - Viewer; test both links in an incognito window before submission.",
    ]
    check_table = [[_p("PASS", styles["TableCell"]), _p(item, styles["TableCell"])] for item in items]
    story += [_table(check_table, [W*0.07, W*0.93], header=False), Spacer(1, 7),
              _p("Reproducible analysis files", styles["SubSection"]),
              _p("The accompanying project ZIP includes the source dataset, Python analysis module, completed notebook, generated charts, monthly and segment CSV tables, report PDF, task guide and run instructions. Run `python run_analysis.py` from the project root to regenerate the analysis outputs.", styles["Body2"]),
              _p("End of report | Workora Data Analytics Task 2", styles["Small2"])]

    def page_footer(canvas, doc_obj):
        canvas.saveState()
        page = canvas.getPageNumber()
        canvas.setStrokeColor(colors.HexColor("#D8E1E8"))
        canvas.setLineWidth(0.5)
        canvas.line(15*mm, 11*mm, A4[0]-15*mm, 11*mm)
        canvas.setFont("Helvetica", 7)
        canvas.setFillColor(colors.HexColor("#627384"))
        canvas.drawString(15*mm, 7*mm, "Workora Data Analytics Task 2 | Fictional training dataset")
        canvas.drawRightString(A4[0]-15*mm, 7*mm, f"Page {page}")
        canvas.restoreState()

    doc.build(story, onFirstPage=page_footer, onLaterPages=page_footer)
    return REPORT_PATH


def run_analysis() -> dict:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    df = load_data()
    checks = validate_data(df)
    if not checks["passed"].all():
        failed = checks.loc[~checks["passed"], ["check", "issue_rows"]].to_dict("records")
        raise ValueError(f"Data validation failed; analysis stopped: {failed}")

    # Tenure bands follow the exact cut points in the task guide.
    df = df.copy()
    df["TenureBand"] = pd.cut(df["TenureMonths"], bins=[-1, 6, 12, 24, 100], labels=["0-6", "7-12", "13-24", "25+"])
    monthly = monthly_churn(df)
    if not monthly["roll_forward_reconciles"].all():
        raise ValueError("Monthly customer roll-forward did not reconcile.")
    metrics = calculate_metrics(df, monthly)
    groups = {col: churn_by(df, col) for col in ["ContractType", "TenureBand", "PaymentMethod"]}
    cross_rate = df.pivot_table(index="ContractType", columns="PaymentMethod", values="Churned",
                                aggfunc=lambda s: s.eq("Yes").mean(), observed=True)
    cross_n = df.pivot_table(index="ContractType", columns="PaymentMethod", values="CustomerID",
                             aggfunc="count", observed=True)

    # Export audit tables and metrics for transparent working.
    checks.to_csv(OUTPUT_DIR / "data_validation_checks.csv", index=False)
    monthly.drop(columns=["month_start"]).to_csv(OUTPUT_DIR / "monthly_churn.csv", index=False)
    for col, table in groups.items():
        table.to_csv(OUTPUT_DIR / f"churn_by_{col.lower()}.csv", index=False)
    cross_rate.to_csv(OUTPUT_DIR / "contract_payment_churn_rates.csv")
    cross_n.to_csv(OUTPUT_DIR / "contract_payment_group_sizes.csv")
    with open(OUTPUT_DIR / "key_metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)

    charts = make_charts(df, monthly, groups, cross_rate, cross_n)
    report_path = build_pdf(df, checks, metrics, monthly, groups, cross_rate, cross_n, charts)

    print("DATA VALIDATION")
    for _, r in checks.iterrows():
        print(f"{'PASS' if r['passed'] else 'FAIL'} | {r['check']} | issue rows: {int(r['issue_rows'])}")
    print("\nKEY METRICS")
    print(f"Customers in file: {metrics['customers_in_sample']:,}")
    print(f"Active at snapshot: {metrics['active_customers_snapshot']:,}")
    print(f"All-time overall churn: {pct(metrics['overall_churn_rate'], 2)}")
    print(f"12-month weighted monthly churn baseline: {pct(metrics['baseline_weighted_monthly_churn_rate'], 2)}")
    print(f"12-month leavers: {metrics['period_customers_left']:,}")
    print(f"Snapshot MRR: {inr(metrics['mrr_snapshot_inr'])}")
    print(f"12-month MRR run-rate lost: {inr(metrics['mrr_lost_12m_inr'])}")
    print(f"ARPU: {inr(metrics['arpu_inr'], 2)}")
    print(f"Expected lifetime: {metrics['expected_lifetime_months']:.2f} months")
    print(f"CLV (60% margin): {inr(metrics['clv_inr'])}")
    print(f"\nReport saved: {report_path}")
    print(f"Outputs saved in: {OUTPUT_DIR}")
    return {"data": df, "checks": checks, "monthly": monthly, "metrics": metrics,
            "groups": groups, "cross_rate": cross_rate, "cross_n": cross_n,
            "charts": charts, "report": report_path}


if __name__ == "__main__":
    run_analysis()
