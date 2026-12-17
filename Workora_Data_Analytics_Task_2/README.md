# Workora Data Analytics - Task 2: Customer Churn Analysis

**Prepared by:** Keshav Chavhan  
**Dataset:** `data/zephyrlink_customers_nov2026.csv` (5,000 fictional customer accounts)  
**Snapshot:** 30 November 2026  
**Analysis window:** 1 December 2025 to 30 November 2026

## Deliverables

- `outputs/Workora_Task_2_Customer_Churn_Analytics_Report.pdf` - completed analytics report with findings, formulas, tables, charts and recommendations.
- `notebooks/churn_analysis_completed.ipynb` - completed analysis notebook.
- `src/churn_analysis.py` and `run_analysis.py` - reproducible Python source code.
- `outputs/charts/` - monthly churn trend, segment bar plots, tenure box plot, contract/payment heatmap and churn-reason chart.
- `outputs/*.csv` and `outputs/key_metrics.json` - audit checks and working tables.
- `reference_materials/` - original task guide, report template, workbook and starter notebook supplied in the task kit.

## Run in VS Code on Windows (recommended)

The included batch file avoids PowerShell's `Activate.ps1` execution-policy problem. You do not need to activate the environment manually.

1. Extract the project ZIP.
2. Open the extracted `Workora_Data_Analytics_Task_2` folder in VS Code.
3. Open **Terminal -> New Terminal** and run:

```powershell
.\run_task2.bat
```

The batch file creates `.venv` if needed, installs dependencies, runs the analysis and recreates the PDF report and output tables.

### Manual PowerShell commands (no activation required)

```powershell
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe run_analysis.py
```

### Manual CMD commands (no activation required)

```cmd
py -m venv .venv
.venv\Scripts\python.exe -m pip install --upgrade pip
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe run_analysis.py
```

## Open the completed notebook

After the environment and packages have been installed, run:

```powershell
.\.venv\Scripts\python.exe -m notebook notebooks\churn_analysis_completed.ipynb
```

Or double-click `start_notebook.bat` in File Explorer.

## Main metrics and definitions

- Overall churn rate = all accounts with `Churned = Yes` / all accounts.
- Monthly churn = customers with a `ChurnDate` inside the month / customers active on the first day of the month.
- 12-month weighted monthly baseline = total monthly leavers / sum of each month's active-at-start count. This is not the simple mean of monthly rates.
- MRR at snapshot = sum of `MonthlyChargeINR` for accounts still active on 30 November 2026.
- MRR run-rate lost = sum of the monthly charges attached to accounts that left during Dec 2025-Nov 2026.
- ARPU = snapshot MRR / active accounts.
- Expected lifetime = 1 / weighted monthly churn rate.
- CLV = ARPU x 60% gross margin / weighted monthly churn rate.

## Result snapshot

The analysis currently produces 5,000 accounts, 1,057 all-time leavers (21.14% overall churn), 646 leavers in the 12-month window and a weighted monthly churn baseline of approximately 1.80%. Snapshot MRR is approximately INR 3.76 million; indicative CLV at a 60% margin is approximately INR 31.7 thousand.

## Sharing before submission

Upload the PDF report and completed notebook (or the full project ZIP) to your cloud storage. Set **General access -> Anyone with the link -> Viewer**. Open each shared link in a private/incognito window while signed out. This project package does not create a public cloud link automatically.

## Important dataset note

Zephyrlink Fibre and the customer records are fictional practice material supplied in the Workora task kit. Do not use the results for real commercial decisions.
