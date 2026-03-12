
from __future__ import annotations
import pandas as pd

# --------- RAW SOURCE (Excel workbook) ---------
EXCEL_BOOK_PATH = "data/customer_data.xlsx"  # change to your actual path

# Sheet names (case-sensitive)
SHEET_PROCOST         = "procost"
SHEET_ABANDONED_CALLS = "Abamdoned_call_data"
SHEET_CLAIMS          = "claim_data"
SHEET_RFM             = "rfmlp-recency"
SHEET_ACTIVITY        = "activity"
SHEET_OPPORTUNITY     = "opportunity"
SHEET_CRM_MAP         = None  # e.g., "crm_customer_map" if present

# CSV fallbacks (unused when EXCEL_BOOK_PATH is set)
PROCOST_PATH              = None
ABANDONED_CALLS_PATH      = None
CLAIMS_PATH               = None
RFM_PATH                  = None
ACTIVITY_PATH             = None
OPPORTUNITY_PATH          = None
CRM_MAP_PATH              = None

# --------- Panel output path ---------
PANEL_PATH = "cust_month_wi.csv"

# --------- Paths for models & outputs ---------
MODEL_DIR  = "models"
OUTPUT_DIR = "outputs"

# --------- Scoring horizon ---------
RETRO_MONTHS = [pd.Period("2025-01", freq="M"), pd.Period("2025-02", freq="M")]
FUTURE_MONTHS = [pd.Period("2025-03", freq="M"), pd.Period("2025-04", freq="M"),
                 pd.Period("2025-05", freq="M"), pd.Period("2025-06", freq="M")]

# --------- WI rule config ---------
WI_THRESHOLD = 0.30
BASELINE_WINDOW = 3
MIN_HISTORY = 2

# --------- Ensemble config ---------
# final_score = ALPHA*ml_prob + BETA*rule_flag + GAMMA*rev_gap_norm
ALPHA = 0.60
BETA  = 0.25
GAMMA = 0.15
FINAL_THRESHOLD = 0.50

DATE_PARSE_DAYFIRST = False

# --------- ML config ---------
FEATURES = [
    'monthly_revenue','monthly_shipments','rev_baseline','shp_baseline','rev_norm','shp_norm','WI',
    'rev_t1','shp_t1','WI_t1','rev_mom_pct','shp_mom_pct',
    'rev_roll3_mean','rev_roll3_std','shp_roll3_mean','shp_roll3_std',
    'rev_to_base','shp_to_base',
    'aband_calls_t1','claims_cnt_t1','paid_amt_t1','ack_amt_t1',
    'meetings_t1','emails_t1','calls_t1','opportunities_t1','won_t1','lost_t1','open_t1',
    'calls_per_100_ship',
    'RECENCY','FREQUENCY','MONETARY','LONGEVITY','PROFIT'
]
TARGET = "churn_next"

TRAIN_WINDOWS = [2, 3, 6]

# --------- Forecasting config ---------
SEASONAL_PERIOD = 12
SES_SMOOTHING   = 0.3
TRY_SARIMA      = True
TRY_SARIMAX     = False

# --------- Model selector runtime flags ---------
FORCE_RETRAIN = False
REGENERATE_MODEL_ARTIFACTS = True
