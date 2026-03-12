
# Churn Pipeline (v2) — Chunked Scoring + Excel E2E Builder

This starter implements an end-to-end churn pipeline with:
- Excel-based panel builder (reads multiple sheets from one workbook)
- Time-aware model selection + artifacts (AUC/F1/Recall, ROC/PR, confusions)
- Forecasting (SES/SARIMA) for monthly revenue/shipments
- Chunked, append-to-CSV monthly scoring (per-customer or per-batch)
- JSON + text logging and monthly audit CSV

## 1) Setup
```bash
python -m venv venv
# Windows: venv\Scriptsctivate
# macOS/Linux: source venv/bin/activate
pip install -r requirements.txt
```

Place your Excel file at: `data/customer_data.xlsx` or update `pipeline/config.py`.

## 2) Build the panel and run the pipeline
```bash
python main.py
```

Artifacts:
- Panel: `cust_month_wi.csv`
- Model selection: `logs/model_selection_summary.csv`, `logs/model_report.json`, `logs/roc_curve_test.png`, `logs/pr_curve_test.png`, `logs/confusion_matrix_test.csv`, `logs/confusion_matrix_by_month.csv`
- Monthly outputs: `outputs/predictions_2025-01.csv` ... `outputs/predictions_2025-06.csv`
- Audit: `logs/audit_scoring.csv`

## 3) Chunked / per-customer scoring
In `main.py`, tune:
```python
BATCH_SIZE = 1000  # set 1 for per-customer, or higher for chunking
```

## 4) Excel sheet names
Update in `pipeline/config.py` if your workbook uses different sheet names:
```python
EXCEL_BOOK_PATH = "data/customer_data.xlsx"
SHEET_PROCOST = "procost"
SHEET_ABANDONED_CALLS = "Abamdoned_call_data"
SHEET_CLAIMS = "claim_data"
SHEET_RFM = "rfmlp-recency"
SHEET_ACTIVITY = "activity"
SHEET_OPPORTUNITY = "opportunity"
SHEET_CRM_MAP = None
```

## 5) Force retrain or rebuild artifacts
In `pipeline/config.py`:
```python
FORCE_RETRAIN = False
REGENERATE_MODEL_ARTIFACTS = True
```

## 6) Requirements
- pandas, numpy, scikit-learn, statsmodels, joblib, matplotlib, openpyxl

## 7) Notes
- The scorer appends each chunk to the monthly CSV; we compute monthly KPIs after finishing the month.
- Forecasts are appended back to a temporary panel to keep rolling baselines correct for future months.
- The ML probability at month t uses features at t-1 (no leakage).
