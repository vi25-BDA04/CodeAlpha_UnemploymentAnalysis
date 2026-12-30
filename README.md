# CodeAlpha - Unemployment Analysis with Python (Task 2)

This project cleans, explores, and visualizes monthly unemployment rate data across **28 Indian states and union territories** (May 2019 to June 2020) to measure the impact of the **COVID-19 lockdown**, compare **Rural vs. Urban** trends, and highlight practical policy takeaways.

> Completed as Task 2 for the **CodeAlpha Data Science Internship**.

---

## Project Structure

```text
CodeAlpha_UnemploymentAnalysis/
|-- data/
|   |-- Unemployment in India.csv          # Original dataset
|   `-- unemployment_cleaned.csv           # Cleaned dataset (740 rows)
|-- outputs/
|   |-- 01_monthly_unemployment_trend.png  # Overall, Rural & Urban monthly trend
|   |-- 02_covid_impact_comparison.png     # Phase rates + employed total (45 series)
|   |-- 03_state_avg_unemployment.png      # Average unemployment by State / UT
|   |-- 04_state_covid_spike.png           # Top 12 COVID-19 lockdown spikes
|   |-- 05_unemployment_heatmap_state_month.png
|   |-- 06_lpr_vs_unemployment.png         # LPR vs. unemployment by phase
|   `-- metrics_summary.json               # Saved summary metrics
|-- Unemployment_Analysis.ipynb            # Step-by-step notebook with outputs
|-- unemployment_analysis.py               # Standalone Python script
|-- requirements.txt                       # Python dependencies
|-- README.md                              # Project notes
|-- DOCUMENTATION.md                       # Full task documentation
|-- Task2_Unemployment_Analysis_Report.pdf
`-- Task2_Unemployment_Analysis_Report.docx
```

---

## Key Findings

- **Data cleaning:** `768` raw rows reduced to `740` clean rows after dropping `28` blank separator rows, stripping spaces from column names/text, and parsing dates (`DD-MM-YYYY`). Zero duplicates or nulls remain.
- **Severe COVID-19 spike:** Mean unemployment jumped from **9.51%** (Pre-COVID: May 2019-Feb 2020) to **24.26%** (Lockdown Peak: Apr-May 2020; **+14.75 pp**, Welch's *t* = `8.41`, *p* = `1.85e-13`), before rebounding to **11.90%** in June 2020.
- **Urban hit harder than Rural:** During lockdown peak, Urban averaged **26.93%** (reaching **28.40%** in May 2020), while Rural averaged **21.48%**.
- **Hidden job loss in LPR & employment:** Average Labour Participation Rate dropped **7.07 pp** (`43.89% -> 36.82%`), and estimated employment across **45 common state-area series** fell by **121.6M** (`390.1M -> 268.5M`, **-31.2%**) from February to April 2020.
- **Highest overall unemployment:** Tripura (`28.35%`), Haryana (`26.28%`), Jharkhand (`20.58%`), Bihar (`18.92%`), and Himachal Pradesh (`18.54%`).
- **Largest lockdown spikes:** Puducherry (`+73.82 pp`, small workforce base), Jharkhand (`+42.84 pp`), Tamil Nadu (`+38.02 pp`), and Bihar (`+33.41 pp`).

---

## How to Run

```bash
pip install -r requirements.txt
python unemployment_analysis.py
```

Or open `Unemployment_Analysis.ipynb` in VS Code / Jupyter Notebook to run every step cell by cell.
