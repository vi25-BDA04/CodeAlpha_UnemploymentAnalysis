# Project Documentation: Unemployment Analysis with Python (Task 2)

**Internship:** CodeAlpha Data Science Internship
**Task:** Task 2 - Unemployment Analysis with Python
**Project Folder:** `CodeAlpha_UnemploymentAnalysis/`

---

## 1. Objective

The goal of this task is to analyze monthly unemployment rate data in India (percentage of the labour force that is unemployed) across states and union territories using Python. Specifically, the analysis covers:

- Cleaning and preparing raw survey CSV data
- Visualizing overall, Rural, and Urban unemployment trends
- Quantifying the impact of the COVID-19 lockdown on unemployment, employment, and labour participation
- Checking monthly/seasonal patterns and noting data limitations
- Highlighting evidence-based economic and social policy insights

---

## 2. Dataset & Cleaning Steps

- **Source file:** `data/Unemployment in India.csv`
- **Raw shape:** 768 rows x 7 columns
- **Issues found and fixed:**
  1. **28 completely blank separator rows** (`NaN` in all columns) dropped -> **740 clean rows**.
  2. **Leading/trailing whitespace** stripped from column names (e.g., `' Date'`, `' Estimated Unemployment Rate (%)'`) and string values (`Region`, `Date`, `Frequency`, `Area`).
  3. **Date parsing:** converted from text strings (`DD-MM-YYYY`) into datetime values using `dayfirst=True`.
  4. **Helper columns added:** `year`, `month`, `month_label`, `employed_millions`, and COVID-19 `period` labels.
- **Duplicates & nulls after cleaning:** `0` duplicates, `0` missing values.
- **Coverage:** 28 states/UTs, 14 monthly dates (`2019-05-31` to `2020-06-30`), `381` Urban rows and `359` Rural rows.
- **Incomplete series noted:** Assam Rural (`12`), Chandigarh Urban (`12`), Goa Rural/Urban (`12` each), Jammu & Kashmir Rural (`11`) / Urban (`10`), Meghalaya Urban (`13`), Puducherry Rural (`12`), Sikkim Rural (`5`) / Urban (`12`), and Uttarakhand Rural (`13`).

Cleaned output saved to: `data/unemployment_cleaned.csv`.

---

## 3. Summary Statistics

| Metric | Unemployment Rate (%) | Estimated Employed (M) | Labour Participation Rate (%) |
| :--- | :---: | :---: | :---: |
| Mean | 11.79 | 7.20 | 42.63 |
| Std Dev | 10.72 | 8.09 | 8.11 |
| Min | 0.00 | 0.05 | 13.33 |
| Median (50%) | 8.35 | 4.74 | 41.16 |
| Max | 76.74 | 45.78 | 72.57 |

- **Peak single observation:** Puducherry (Urban) in April 2020 at **76.74%**.
- **Zero-unemployment readings:** `11` state-months reported `0.00%` (mostly smaller bases such as Puducherry and Sikkim, reflecting survey sampling noise).

---

## 4. COVID-19 Lockdown Impact

### 4.1 Phase Comparison

| Phase | Records | Overall Mean (%) | Rural Mean (%) | Urban Mean (%) | Mean LPR (%) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Pre-COVID (May 2019-Feb 2020) | 536 | 9.51 | 8.09 | 10.84 | 43.89 |
| Transition (Mar 2020) | 52 | 10.70 | 9.68 | 11.57 | 43.08 |
| **Lockdown Peak (Apr-May 2020)** | **102** | **24.26** | **21.48** | **26.93** | **36.82** |
| Early Unlock (Jun 2020) | 50 | 11.90 | 11.83 | 11.98 | 40.55 |

- **Statistical significance:** Welch's *t*-test comparing Lockdown Peak (`Apr-May 2020`) vs. Pre-COVID (`May 2019-Feb 2020`) yields **`t = 8.41`**, **`p = 1.85e-13`**.
- **June 2020 recovery:** Unemployment dropped sharply from its May peak (`24.88%`) to `11.90%`, but remained **+2.39 pp** above the pre-COVID baseline while LPR stayed **-3.34 pp** lower.

### 4.2 Total Employment Drop (45 Common State-Area Series)

To avoid distorting totals with missing state-months, employment totals were compared across the **45 state-area series present in every month from Feb to Jun 2020**:

- **Feb 2020:** `390.1M`
- **Mar 2020:** `376.8M`
- **Apr 2020:** `268.5M` (**`-121.6M` / `-31.2%` vs. Feb 2020**)
- **May 2020:** `285.8M`
- **Jun 2020:** `359.2M` (still `-30.9M` below Feb 2020)

---

## 5. State / UT Findings

### 5.1 Highest & Lowest Overall Averages (May 2019 - June 2020)

- **Top 5 Highest:** Tripura (`28.35%`), Haryana (`26.28%`), Jharkhand (`20.58%`), Bihar (`18.92%`), Himachal Pradesh (`18.54%`).
- **Top 5 Lowest:** Meghalaya (`4.80%`), Odisha (`5.66%`), Assam (`6.43%`), Uttarakhand (`6.58%`), Gujarat (`6.66%`).

### 5.2 Top 10 Largest COVID-19 Lockdown Spikes (Apr-May 2020 vs. Pre-COVID)

| State / UT | Pre-COVID Mean (%) | Lockdown Peak Mean (%) | Spike (pp) |
| :--- | :---: | :---: | :---: |
| Puducherry | 1.59 | 75.42 | +73.82 |
| Jharkhand | 14.28 | 57.12 | +42.84 |
| Tamil Nadu | 2.84 | 40.85 | +38.02 |
| Bihar | 13.83 | 47.25 | +33.41 |
| Karnataka | 3.23 | 24.47 | +21.24 |
| Haryana | 22.94 | 40.30 | +17.36 |
| Madhya Pradesh | 4.74 | 21.85 | +17.11 |
| Andhra Pradesh | 5.04 | 21.99 | +16.95 |
| Telangana | 4.66 | 21.40 | +16.74 |
| Kerala | 6.99 | 21.45 | +14.46 |

---

## 6. Seasonal Pattern Check & Limitations

During the 10 pre-COVID months (`May 2019 - Feb 2020`), national average unemployment moved in a narrow **1.09 pp band** (`8.87%` in May 2019 to `9.96%` in Feb 2020), slightly lower in monsoon months (`May-Sep 2019`: `8.87%-9.64%`) and slightly higher in autumn/winter (`Oct 2019-Feb 2020`: `9.50%-9.96%`).

**Limitation:** Only 14 months are present, so only May and June appear twice—and the 2020 repeats reflect lockdown/reopening rather than normal seasonality. A 3+ year dataset is needed to identify true recurring seasonal cycles.

---

## 7. Policy Recommendations

1. **Urban job-security buffers:** Because Urban unemployment surged higher (`26.93%` avg; `28.40%` May peak) than Rural (`21.48%`), expanding urban wage-guarantee programs and portable benefits can protect informal and service-sector workers.
2. **Structural support for chronically high states:** Tripura, Haryana, Jharkhand, Bihar, and Himachal Pradesh require long-term local industry, MSME credit, and vocational training programs.
3. **Rapid crisis transfers for shock-sensitive economies:** States with steep sudden spikes (Jharkhand, Tamil Nadu, Bihar, Puducherry) highlight the need for fast direct wage/cash transfers during lockdowns.
4. **Track LPR alongside unemployment rate:** Because LPR fell `7.07 pp` during lockdown, monitoring both metrics avoids undercounting people who stopped seeking work.

---

## 8. Visualizations Generated (`outputs/`)

- `01_monthly_unemployment_trend.png`
- `02_covid_impact_comparison.png`
- `03_state_avg_unemployment.png`
- `04_state_covid_spike.png`
- `05_unemployment_heatmap_state_month.png`
- `06_lpr_vs_unemployment.png`
