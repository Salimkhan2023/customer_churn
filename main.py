from __future__ import annotations
import os
os.environ.setdefault("MPLBACKEND", "Agg")  # force headless backend for matplotlib


import uuid, warnings, os
from pathlib import Path
import json
import pandas as pd

from pipeline import config as C
from pipeline.utils import ensure_dir
from pipeline.panel_loader import load_panel
from pipeline.model_selector import get_or_train_model
from pipeline.scorer import score_month
from pipeline.logger import get_logger
from pipeline.panel_builder_e2e import build_and_save_panel
from pipeline.audit import append_scoring_audit

def setup_environment():
    ensure_dir(C.OUTPUT_DIR); ensure_dir(C.MODEL_DIR); ensure_dir("logs")

def chunked(lst, batch_size):
    for i in range(0, len(lst), batch_size):
        yield lst[i:i+batch_size]

def compute_month_audit(out_path: str, run_id: str, ym: str):
    if not os.path.exists(out_path):
        return
    df = pd.read_csv(out_path)
    n_customers = len(df)
    n_rule1 = int((df['rule_flag']==1).sum()) if 'rule_flag' in df.columns else 0
    n_final1 = int((df['final_pred']==1).sum()) if 'final_pred' in df.columns else 0
    avg_ml = float(df['ml_prob_t'].mean()) if 'ml_prob_t' in df.columns and n_customers else 0.0
    avg_final = float(df['final_score'].mean()) if 'final_score' in df.columns and n_customers else 0.0
    append_scoring_audit(os.path.join('logs','audit_scoring.csv'), run_id, ym, n_customers, n_rule1, n_final1, avg_ml, avg_final, C.WI_THRESHOLD, C.FINAL_THRESHOLD, C.ALPHA, C.BETA, C.GAMMA)

def main():
    setup_environment()
    run_id = str(uuid.uuid4())[:8]
    log = get_logger("main", log_dir="logs", level=20, run_id=run_id)
    warnings.filterwarnings("once", category=UserWarning)
    warnings.filterwarnings("once", category=RuntimeWarning)

    log.info("===== Pipeline start =====")
    log.info("Building panel from Excel workbook if configured ...")
    build_and_save_panel(C.PANEL_PATH)

    log.info("[1/4] Loading panel ...")
    panel = load_panel(); log.info("Panel loaded: rows=%d, cols=%d", panel.shape[0], panel.shape[1])
    all_customers = panel['CUSTOMER_ID'].unique().tolist()

    log.info("[2/4] Training or loading best ML model ...")
    best_pack = get_or_train_model()
    report_path = Path("logs/model_report.json")
    if report_path.exists():
        rep = json.loads(report_path.read_text(encoding='utf-8'))
        log.info("BEST MODEL SUMMARY → model=%s | window=%s | AUC=%.3f | F1=%.3f | Recall=%.3f | Acc=%.3f",
                 rep.get("best_model"), rep.get("train_window"), rep.get("metrics",{}).get("auc"), rep.get("metrics",{}).get("f1"), rep.get("metrics",{}).get("recall"), rep.get("metrics",{}).get("accuracy"))
        log.info("Artifacts: %s", rep.get("artifacts"))

    # Helper to start fresh CSV per month
    def start_fresh_month_file(ym):
        out_path = os.path.join(C.OUTPUT_DIR, f"predictions_{str(ym)}.csv")
        if os.path.exists(out_path): os.remove(out_path)
        return out_path

    BATCH_SIZE = 1000  # change as needed; set to 1 for per-customer

    log.info("[3/4] Scoring backtest months (Jan–Feb 2025) in chunks ...")
    for m in C.RETRO_MONTHS:
        out_path = start_fresh_month_file(m)
        for batch in chunked(all_customers, BATCH_SIZE):
            score_month(panel, best_pack, m, run_id=run_id, customers=batch, append=True)
        compute_month_audit(out_path, run_id, str(m))
        log.info("Completed %s", out_path)

    log.info("[4/4] Scoring forecast months (Mar–Jun 2025) in chunks ...")
    temp_panel = panel.copy()
    for m in C.FUTURE_MONTHS:
        out_path = start_fresh_month_file(m)
        for batch in chunked(all_customers, BATCH_SIZE):
            score_month(temp_panel, best_pack, m, run_id=run_id, customers=batch, append=True)
        # Append forecasts back for rolling baselines
        pred = pd.read_csv(out_path)
        pred['YEAR_MONTH'] = pd.PeriodIndex(pred['YEAR_MONTH'], freq='M')
        add = pred[['CUSTOMER_ID','YEAR_MONTH','rev_forecast','shp_forecast']].rename(columns={'rev_forecast':'monthly_revenue','shp_forecast':'monthly_shipments'})
        temp_panel = pd.concat([temp_panel, add], ignore_index=True)
        compute_month_audit(out_path, run_id, str(m))
        log.info("Completed %s", out_path)

    log.info("===== Pipeline complete. See outputs/ & logs/ =====")

if __name__ == "__main__":
    main()
