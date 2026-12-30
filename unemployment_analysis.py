"""
CodeAlpha Data Science Internship - Task 2: Unemployment Analysis with Python
=============================================================================
Analyses monthly unemployment rate data across 28 Indian states and union
territories (May 2019 to June 2020), covering data cleaning, exploratory
analysis, COVID-19 lockdown impact, Rural vs. Urban comparison, seasonal
patterns, and policy insights.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats

matplotlib.use("Agg")

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
OUTPUT_DIR = BASE_DIR / "outputs"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

RAW_CSV = DATA_DIR / "Unemployment in India.csv"
CLEAN_CSV = DATA_DIR / "unemployment_cleaned.csv"

sns.set_theme(style="whitegrid", context="notebook")
NAVY = "#1B365D"
TEAL = "#2E86AB"
AMBER = "#D97706"
CORAL = "#DC2626"
GREEN = "#15803D"
MUTED = "#64748B"


def load_and_clean() -> tuple[pd.DataFrame, dict]:
    """Load the raw CSV, inspect issues, clean columns/rows, and save cleaned copy."""
    print("=" * 70)
    print("1. DATA LOADING & CLEANING")
    print("=" * 70)

    raw_df = pd.read_csv(RAW_CSV)
    raw_shape = raw_df.shape
    raw_cols = list(raw_df.columns)
    all_null_rows = int(raw_df.isna().all(axis=1).sum())

    print(f"Raw shape          : {raw_shape[0]} rows x {raw_shape[1]} columns")
    print(f"Raw column names   : {raw_cols}")
    print(f"Blank separator rows: {all_null_rows}")

    # Drop completely blank separator rows
    df = raw_df.dropna(how="all").copy()

    # Strip extra leading/trailing spaces in column names and text fields
    df.columns = [c.strip() for c in df.columns]
    for col in ["Region", "Date", "Frequency", "Area"]:
        df[col] = df[col].astype(str).str.strip()

    # Rename long columns to clean snake_case names
    df = df.rename(
        columns={
            "Region": "region",
            "Date": "date",
            "Frequency": "frequency",
            "Estimated Unemployment Rate (%)": "unemployment_rate",
            "Estimated Employed": "employed",
            "Estimated Labour Participation Rate (%)": "labour_participation_rate",
            "Area": "area",
        }
    )

    # Convert date column using day-first format (DD-MM-YYYY)
    df["date"] = pd.to_datetime(df["date"], dayfirst=True)
    df["year"] = df["date"].dt.year
    df["month"] = df["date"].dt.month
    df["month_label"] = df["date"].dt.strftime("%b %Y")
    df["month_name"] = df["date"].dt.strftime("%b")
    df["employed_millions"] = df["employed"] / 1e6

    # Label COVID-19 timeline phases
    def assign_period(dt: pd.Timestamp) -> str:
        if dt <= pd.Timestamp("2020-02-29"):
            return "Pre-COVID (May 2019-Feb 2020)"
        if dt == pd.Timestamp("2020-03-31"):
            return "Transition (Mar 2020)"
        if dt <= pd.Timestamp("2020-05-31"):
            return "Lockdown Peak (Apr-May 2020)"
        return "Early Unlock (Jun 2020)"

    df["period"] = df["date"].apply(assign_period)

    duplicates = int(df.duplicated().sum())
    missing_after = int(df.isna().sum().sum())
    df = df.sort_values(["region", "area", "date"]).reset_index(drop=True)

    df.to_csv(CLEAN_CSV, index=False)

    print(f"Clean shape        : {df.shape[0]} rows x {df.shape[1]} columns")
    print(f"Duplicates         : {duplicates}")
    print(f"Missing values     : {missing_after}")
    print(f"Unique states/UTs  : {df['region'].nunique()}")
    print(f"Date range         : {df['date'].min().date()} to {df['date'].max().date()} ({df['date'].nunique()} months)")
    print(f"Area counts        : {df['area'].value_counts().to_dict()}")
    print(f"[INFO] Saved cleaned dataset to: {CLEAN_CSV}")

    # Missing state-month coverage notes
    counts = df.groupby(["region", "area"]).size()
    incomplete = [
        {"region": reg, "area": area, "months_present": int(cnt)}
        for (reg, area), cnt in counts[counts < 14].items()
    ]

    info = {
        "raw_rows": int(raw_shape[0]),
        "raw_cols": int(raw_shape[1]),
        "blank_rows_removed": all_null_rows,
        "clean_rows": int(df.shape[0]),
        "duplicates": duplicates,
        "missing_values": missing_after,
        "unique_regions": int(df["region"].nunique()),
        "date_start": str(df["date"].min().date()),
        "date_end": str(df["date"].max().date()),
        "unique_months": int(df["date"].nunique()),
        "rural_rows": int((df["area"] == "Rural").sum()),
        "urban_rows": int((df["area"] == "Urban").sum()),
        "incomplete_series": incomplete,
    }
    return df, info


def analyze_and_plot(df: pd.DataFrame, data_info: dict) -> dict:
    """Compute summary metrics, COVID impact, state rankings, seasonality, and save 6 charts."""
    print("\n" + "=" * 70)
    print("2. EXPLORATORY DATA ANALYSIS & COVID-19 IMPACT")
    print("=" * 70)

    print("\nSummary statistics (numeric columns):")
    print(
        df[["unemployment_rate", "employed_millions", "labour_participation_rate"]]
        .describe()
        .round(2)
        .to_string()
    )

    # Monthly averages: Overall, Rural, Urban
    monthly_area = (
        df.pivot_table(
            index="date",
            columns="area",
            values="unemployment_rate",
            aggfunc="mean",
        )
        .sort_index()
    )
    monthly_area["Overall"] = df.groupby("date")["unemployment_rate"].mean()
    monthly_area = monthly_area[["Overall", "Rural", "Urban"]]

    print("\nMonthly Average Unemployment Rate (%):")
    print(monthly_area.round(2).to_string())

    # Total estimated employed across reporting states each month (note: state coverage varies slightly)
    monthly_emp = df.groupby("date")["employed_millions"].sum()
    monthly_lpr = df.groupby("date")["labour_participation_rate"].mean()

    # Period-level comparison
    period_order = [
        "Pre-COVID (May 2019-Feb 2020)",
        "Transition (Mar 2020)",
        "Lockdown Peak (Apr-May 2020)",
        "Early Unlock (Jun 2020)",
    ]
    period_summary = (
        df.groupby("period")
        .agg(
            records=("unemployment_rate", "size"),
            mean_unemp=("unemployment_rate", "mean"),
            median_unemp=("unemployment_rate", "median"),
            mean_lpr=("labour_participation_rate", "mean"),
        )
        .reindex(period_order)
    )
    print("\nPeriod Summary (Overall):")
    print(period_summary.round(2).to_string())

    period_area = (
        df.pivot_table(
            index="period",
            columns="area",
            values="unemployment_rate",
            aggfunc="mean",
        )
        .reindex(period_order)
    )
    period_area["Overall"] = period_summary["mean_unemp"]
    period_area = period_area[["Overall", "Rural", "Urban"]]

    print("\nPeriod Mean Unemployment Rate (%) by Area:")
    print(period_area.round(2).to_string())

    # Total employment comparison on common states present in Feb, Apr, May, Jun 2020
    common_keys = set(
        df[df["date"] == "2020-02-29"].set_index(["region", "area"]).index
    )
    for dt in ["2020-04-30", "2020-05-31", "2020-06-30"]:
        common_keys &= set(df[df["date"] == dt].set_index(["region", "area"]).index)

    common_df = df[df.set_index(["region", "area"]).index.isin(common_keys)]
    common_emp_monthly = common_df.groupby("date")["employed_millions"].sum()
    emp_feb = float(common_emp_monthly.loc["2020-02-29"])
    emp_apr = float(common_emp_monthly.loc["2020-04-30"])
    emp_may = float(common_emp_monthly.loc["2020-05-31"])
    emp_jun = float(common_emp_monthly.loc["2020-06-30"])
    print(
        f"\nTotal Employed across {len(common_keys)} common state-area series:"
        f" Feb 2020 = {emp_feb:.1f}M | Apr 2020 = {emp_apr:.1f}M ({emp_apr-emp_feb:+.1f}M, {(emp_apr/emp_feb-1)*100:+.1f}%)"
        f" | May 2020 = {emp_may:.1f}M | Jun 2020 = {emp_jun:.1f}M"
    )

    # Statistical test: Pre-COVID vs. Lockdown Peak (Apr-May 2020) using Welch's t-test
    pre_vals = df[df["period"] == "Pre-COVID (May 2019-Feb 2020)"]["unemployment_rate"]
    lock_vals = df[df["period"] == "Lockdown Peak (Apr-May 2020)"]["unemployment_rate"]
    t_stat, p_val = stats.ttest_ind(lock_vals, pre_vals, equal_var=False)
    print(
        f"\nWelch's t-test (Lockdown Peak vs Pre-COVID): t = {t_stat:.2f}, p = {p_val:.2e}"
    )

    # Check zero-unemployment entries and highest spike
    zero_count = int((df["unemployment_rate"] == 0).sum())
    max_row = df.loc[df["unemployment_rate"].idxmax()]
    print(
        f"Peak single observation: {max_row['region']} ({max_row['area']}) on "
        f"{max_row['date'].strftime('%b %Y')} = {max_row['unemployment_rate']:.2f}%"
    )
    print(f"Rows with 0.00% unemployment: {zero_count}")

    # State-level overall averages & lockdown spike (Pre-COVID vs Apr-May 2020)
    state_overall = (
        df.groupby("region")["unemployment_rate"]
        .mean()
        .sort_values(ascending=False)
    )
    state_pre = (
        df[df["period"] == "Pre-COVID (May 2019-Feb 2020)"]
        .groupby("region")["unemployment_rate"]
        .mean()
    )
    state_lock = (
        df[df["period"] == "Lockdown Peak (Apr-May 2020)"]
        .groupby("region")["unemployment_rate"]
        .mean()
    )
    state_comp = pd.DataFrame({"pre_covid": state_pre, "lockdown_peak": state_lock}).dropna()
    state_comp["spike_pp"] = state_comp["lockdown_peak"] - state_comp["pre_covid"]
    state_comp_sorted = state_comp.sort_values("spike_pp", ascending=False)

    print("\nTop 5 States/UTs by Overall Average Unemployment (%):")
    print(state_overall.head(5).round(2).to_string())
    print("\nBottom 5 States/UTs by Overall Average Unemployment (%):")
    print(state_overall.tail(5).round(2).to_string())
    print("\nTop 10 Largest COVID-19 Lockdown Spikes (percentage points):")
    print(state_comp_sorted.head(10).round(2).to_string())

    # Pre-COVID monthly seasonality check (May 2019 - Feb 2020 only, to avoid COVID distortion)
    pre_df = df[df["period"] == "Pre-COVID (May 2019-Feb 2020)"].copy()
    pre_monthly = (
        pre_df.groupby(["date", "month_label"])["unemployment_rate"]
        .mean()
        .reset_index()
        .sort_values("date")
    )
    print("\nPre-COVID Monthly Mean Unemployment (checking normal drift, no 2020 shock):")
    print(pre_monthly[["month_label", "unemployment_rate"]].round(2).to_string(index=False))

    # ================= PLOT 1: Monthly Trend =================
    fig, ax = plt.subplots(figsize=(11, 5.5))
    ax.axvspan(
        pd.Timestamp("2020-03-16"),
        pd.Timestamp("2020-06-15"),
        color="#FEE2E2",
        alpha=0.65,
        label="COVID-19 Lockdown Window (Apr-May Peak)",
    )
    ax.plot(
        monthly_area.index,
        monthly_area["Urban"],
        marker="o",
        linewidth=2.3,
        color=CORAL,
        label="Urban",
    )
    ax.plot(
        monthly_area.index,
        monthly_area["Overall"],
        marker="s",
        linewidth=2.5,
        color=NAVY,
        label="Overall Mean",
    )
    ax.plot(
        monthly_area.index,
        monthly_area["Rural"],
        marker="^",
        linewidth=2.3,
        color=TEAL,
        label="Rural",
    )

    # Annotate key points cleanly
    ax.annotate(
        f"Urban peak\n{monthly_area.loc['2020-05-31','Urban']:.1f}%",
        xy=(pd.Timestamp("2020-05-31"), monthly_area.loc["2020-05-31", "Urban"]),
        xytext=(-68, 8),
        textcoords="offset points",
        fontsize=8.5,
        fontweight="bold",
        color=CORAL,
        arrowprops=dict(arrowstyle="->", color=CORAL, lw=1.0),
    )
    ax.annotate(
        f"Overall\n{monthly_area.loc['2020-05-31','Overall']:.1f}%",
        xy=(pd.Timestamp("2020-05-31"), monthly_area.loc["2020-05-31", "Overall"]),
        xytext=(12, -2),
        textcoords="offset points",
        fontsize=8.5,
        fontweight="bold",
        color=NAVY,
    )
    ax.annotate(
        f"Jun 2020\nrebound:\n{monthly_area.loc['2020-06-30','Overall']:.1f}%",
        xy=(pd.Timestamp("2020-06-30"), monthly_area.loc["2020-06-30", "Overall"]),
        xytext=(-12, -46),
        textcoords="offset points",
        ha="center",
        fontsize=8.1,
        color=NAVY,
        arrowprops=dict(arrowstyle="->", color=NAVY, lw=0.9),
    )

    ax.set_title(
        "Monthly Average Unemployment Rate in India (May 2019 - June 2020)",
        fontsize=13.5,
        fontweight="bold",
        pad=14,
    )
    ax.set_ylabel("Unemployment Rate (%)")
    ax.set_xlabel("Month")
    ax.set_ylim(0, 34)
    ax.set_xlim(pd.Timestamp("2019-05-12"), pd.Timestamp("2020-07-24"))
    ax.set_xticks(monthly_area.index)
    ax.set_xticklabels([d.strftime("%b\n%Y") for d in monthly_area.index], fontsize=8.8)
    ax.legend(loc="upper left", frameon=True, facecolor="white")
    plt.tight_layout()
    fig.savefig(OUTPUT_DIR / "01_monthly_unemployment_trend.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # ================= PLOT 2: COVID Impact Comparison (2 panels) =================
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 5.2))
    short_labels = ["Pre-COVID\n(May'19-Feb'20)", "Transition\n(Mar 2020)", "Lockdown Peak\n(Apr-May 2020)", "Early Unlock\n(Jun 2020)"]
    x = np.arange(len(short_labels))
    w = 0.25

    b_ov = ax1.bar(x - w, period_area["Overall"], w, label="Overall", color=NAVY)
    b_ru = ax1.bar(x, period_area["Rural"], w, label="Rural", color=TEAL)
    b_ur = ax1.bar(x + w, period_area["Urban"], w, label="Urban", color=CORAL)

    for bars in (b_ov, b_ru, b_ur):
        for bar in bars:
            h = bar.get_height()
            ax1.annotate(
                f"{h:.1f}%",
                xy=(bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=7.3,
                fontweight="bold",
            )

    ax1.set_xticks(x)
    ax1.set_xticklabels(short_labels, fontsize=8.5)
    ax1.set_ylabel("Mean Unemployment Rate (%)")
    ax1.set_ylim(0, 32)
    ax1.set_title("Unemployment Rate by COVID-19 Phase", fontweight="bold", pad=10)
    ax1.legend(loc="upper left", fontsize=8.5)

    # Panel 2: Total Employed across common state-area series (Feb-Jun 2020)
    months_emp = ["2020-02-29", "2020-03-31", "2020-04-30", "2020-05-31", "2020-06-30"]
    emp_labels = ["Feb\n2020", "Mar\n2020", "Apr\n2020", "May\n2020", "Jun\n2020"]
    emp_vals = [float(common_emp_monthly.loc[m]) for m in months_emp]
    bar_colors = [TEAL, "#64748B", CORAL, AMBER, GREEN]
    bars_e = ax2.bar(emp_labels, emp_vals, color=bar_colors, width=0.58)
    for bar, val in zip(bars_e, emp_vals):
        ax2.annotate(
            f"{val:.0f}M",
            xy=(bar.get_x() + bar.get_width() / 2, val),
            xytext=(0, 4),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="bold",
        )
    ax2.set_ylabel("Estimated Employed (Millions)")
    ax2.set_ylim(0, max(emp_vals) * 1.18)
    ax2.set_title(f"Estimated Employed ({len(common_keys)} Common Series)", fontweight="bold", pad=10)

    fig.suptitle("Impact of COVID-19 Lockdown on Unemployment & Employment", fontsize=13.5, fontweight="bold", y=1.02)
    plt.tight_layout()
    fig.savefig(OUTPUT_DIR / "02_covid_impact_comparison.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # ================= PLOT 3: State/UT Overall Average =================
    fig, ax = plt.subplots(figsize=(10, 8.2))
    s_sorted = state_overall.sort_values(ascending=True)
    overall_avg = float(df["unemployment_rate"].mean())
    colors_bar = [CORAL if v >= 15 else (TEAL if v >= overall_avg else "#60A5FA") for v in s_sorted.values]
    bars = ax.barh(s_sorted.index, s_sorted.values, color=colors_bar, height=0.72)
    ax.axvline(overall_avg, color=NAVY, linestyle="--", linewidth=1.6, label=f"Dataset Mean ({overall_avg:.1f}%)")
    for bar in bars:
        val = bar.get_width()
        ax.annotate(
            f"{val:.1f}%",
            xy=(val, bar.get_y() + bar.get_height() / 2),
            xytext=(4, 0),
            textcoords="offset points",
            va="center",
            fontsize=8.2,
        )
    ax.set_xlabel("Average Unemployment Rate (%)")
    ax.set_xlim(0, s_sorted.max() + 4.5)
    ax.set_title("Average Unemployment Rate by State / UT (May 2019 - June 2020)", fontsize=13, fontweight="bold", pad=12)
    ax.legend(loc="lower right")
    plt.tight_layout()
    fig.savefig(OUTPUT_DIR / "03_state_avg_unemployment.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # ================= PLOT 4: Top 12 Biggest COVID-19 Lockdown Spikes =================
    top12 = state_comp_sorted.head(12).iloc[::-1]
    fig, ax = plt.subplots(figsize=(10.2, 6.4))
    y_pos = np.arange(len(top12))
    for i, (state, row) in enumerate(top12.iterrows()):
        ax.plot([row["pre_covid"], row["lockdown_peak"]], [i, i], color="#94A3B8", linewidth=2.4, zorder=1)
        ax.annotate(
            f"+{row['spike_pp']:.1f} pp",
            xy=(row["lockdown_peak"] + 1.4, i),
            va="center",
            fontsize=8.2,
            fontweight="bold",
            color=CORAL,
        )
    ax.scatter(top12["pre_covid"], y_pos, color=TEAL, s=85, zorder=3, label="Pre-COVID Mean (May'19-Feb'20)")
    ax.scatter(top12["lockdown_peak"], y_pos, color=CORAL, s=85, zorder=3, label="Lockdown Peak Mean (Apr-May 2020)")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(top12.index, fontsize=9.5)
    ax.set_xlabel("Unemployment Rate (%)")
    ax.set_xlim(-1, top12["lockdown_peak"].max() + 14)
    ax.set_title("Top 12 States / UTs by COVID-19 Unemployment Spike (Percentage Points)", fontsize=12.8, fontweight="bold", pad=12)
    ax.legend(loc="lower right")
    plt.tight_layout()
    fig.savefig(OUTPUT_DIR / "04_state_covid_spike.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # ================= PLOT 5: Heatmap (State x Month) =================
    heat = df.pivot_table(index="region", columns="date", values="unemployment_rate", aggfunc="mean")
    heat = heat.reindex(state_overall.index)  # sorted highest avg at top
    col_labels = [d.strftime("%b\n%y") for d in heat.columns]

    fig, ax = plt.subplots(figsize=(12, 8.6))
    ax.set_facecolor("#E2E8F0")
    sns.heatmap(
        heat,
        cmap="YlOrRd",
        vmin=0,
        vmax=55,
        annot=True,
        fmt=".0f",
        linewidths=0.4,
        linecolor="white",
        xticklabels=col_labels,
        cbar_kws={"label": "Unemployment Rate (%)"},
        annot_kws={"size": 7.5},
        ax=ax,
    )
    ax.set_title("State / UT Unemployment Rate (%) by Month — Lockdown Shock Wave", fontsize=13.2, fontweight="bold", pad=12)
    ax.set_xlabel("")
    ax.set_ylabel("")
    plt.tight_layout()
    fig.savefig(OUTPUT_DIR / "05_unemployment_heatmap_state_month.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # ================= PLOT 6: LPR vs Unemployment Rate =================
    fig, ax = plt.subplots(figsize=(9.5, 5.8))
    phase_palette = {
        "Pre-COVID (May 2019-Feb 2020)": TEAL,
        "Transition (Mar 2020)": "#64748B",
        "Lockdown Peak (Apr-May 2020)": CORAL,
        "Early Unlock (Jun 2020)": GREEN,
    }
    for ph in period_order:
        sub = df[df["period"] == ph]
        ax.scatter(
            sub["labour_participation_rate"],
            sub["unemployment_rate"],
            color=phase_palette[ph],
            alpha=0.68 if ph != "Pre-COVID (May 2019-Feb 2020)" else 0.45,
            s=42 if ph != "Lockdown Peak (Apr-May 2020)" else 62,
            edgecolors="white",
            linewidth=0.4,
            label=ph,
        )
    ax.set_xlabel("Labour Participation Rate (%)")
    ax.set_ylabel("Unemployment Rate (%)")
    ax.set_title("Labour Participation Rate vs. Unemployment Rate by Phase", fontsize=13, fontweight="bold", pad=12)
    ax.legend(loc="upper right", fontsize=8.5, frameon=True, facecolor="white")
    plt.tight_layout()
    fig.savefig(OUTPUT_DIR / "06_lpr_vs_unemployment.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    print(f"\n[INFO] Saved all 6 charts to: {OUTPUT_DIR}")

    summary = {
        "data_cleaning": data_info,
        "overall_stats": {
            "mean_unemp": round(float(df["unemployment_rate"].mean()), 2),
            "median_unemp": round(float(df["unemployment_rate"].median()), 2),
            "std_unemp": round(float(df["unemployment_rate"].std()), 2),
            "min_unemp": round(float(df["unemployment_rate"].min()), 2),
            "max_unemp": round(float(df["unemployment_rate"].max()), 2),
            "rural_mean_unemp": round(float(df[df["area"] == "Rural"]["unemployment_rate"].mean()), 2),
            "urban_mean_unemp": round(float(df[df["area"] == "Urban"]["unemployment_rate"].mean()), 2),
            "zero_unemp_rows": zero_count,
            "peak_observation": {
                "region": str(max_row["region"]),
                "area": str(max_row["area"]),
                "date": str(max_row["date"].date()),
                "rate": round(float(max_row["unemployment_rate"]), 2),
            },
        },
        "monthly_means": {
            d.strftime("%Y-%m"): {
                "overall": round(float(row["Overall"]), 2),
                "rural": round(float(row["Rural"]), 2),
                "urban": round(float(row["Urban"]), 2),
                "lpr_mean": round(float(monthly_lpr.loc[d]), 2),
                "employed_total_m": round(float(monthly_emp.loc[d]), 2),
            }
            for d, row in monthly_area.iterrows()
        },
        "period_summary": {
            p: {
                "records": int(period_summary.loc[p, "records"]),
                "overall_mean": round(float(period_area.loc[p, "Overall"]), 2),
                "rural_mean": round(float(period_area.loc[p, "Rural"]), 2),
                "urban_mean": round(float(period_area.loc[p, "Urban"]), 2),
                "lpr_mean": round(float(period_summary.loc[p, "mean_lpr"]), 2),
            }
            for p in period_order
        },
        "common_series_employment_millions": {
            "n_common_series": len(common_keys),
            "feb_2020": round(emp_feb, 2),
            "mar_2020": round(float(common_emp_monthly.loc["2020-03-31"]), 2),
            "apr_2020": round(emp_apr, 2),
            "may_2020": round(emp_may, 2),
            "jun_2020": round(emp_jun, 2),
            "drop_feb_to_apr_m": round(emp_apr - emp_feb, 2),
            "drop_feb_to_apr_pct": round((emp_apr / emp_feb - 1) * 100, 2),
        },
        "welch_ttest_lockdown_vs_precovid": {
            "t_statistic": round(float(t_stat), 3),
            "p_value": float(f"{p_val:.3e}"),
        },
        "top_5_states_overall": {k: round(float(v), 2) for k, v in state_overall.head(5).items()},
        "bottom_5_states_overall": {k: round(float(v), 2) for k, v in state_overall.tail(5).items()},
        "top_10_covid_spikes": [
            {
                "region": str(reg),
                "pre_covid": round(float(row["pre_covid"]), 2),
                "lockdown_peak": round(float(row["lockdown_peak"]), 2),
                "spike_pp": round(float(row["spike_pp"]), 2),
            }
            for reg, row in state_comp_sorted.head(10).iterrows()
        ],
    }
    return summary


def main() -> None:
    df, data_info = load_and_clean()
    summary = analyze_and_plot(df, data_info)
    metrics_path = OUTPUT_DIR / "metrics_summary.json"
    metrics_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[INFO] Saved metrics summary to: {metrics_path}")
    print("\nDone!")


if __name__ == "__main__":
    main()
