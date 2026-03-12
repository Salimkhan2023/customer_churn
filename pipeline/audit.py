
from __future__ import annotations
import os
import pandas as pd

def append_scoring_audit(csv_path: str,
                         run_id: str,
                         year_month: str,
                         n_customers: int,
                         n_rule_flag_1: int,
                         n_final_pred_1: int,
                         avg_ml_prob: float,
                         avg_final_score: float,
                         wi_threshold: float,
                         final_threshold: float,
                         alpha: float,
                         beta: float,
                         gamma: float):
    os.makedirs(os.path.dirname(csv_path), exist_ok=True)
    row = {
        "run_id": run_id,
        "year_month": year_month,
        "n_customers_scored": n_customers,
        "n_rule_flag_1": n_rule_flag_1,
        "n_final_pred_1": n_final_pred_1,
        "avg_ml_prob": round(avg_ml_prob, 6) if pd.notna(avg_ml_prob) else None,
        "avg_final_score": round(avg_final_score, 6) if pd.notna(avg_final_score) else None,
        "wi_threshold": wi_threshold,
        "final_threshold": final_threshold,
        "alpha": alpha,
        "beta": beta,
        "gamma": gamma
    }
    df = pd.DataFrame([row])
    header = not os.path.exists(csv_path)
    df.to_csv(csv_path, index=False, mode='a', header=header)
