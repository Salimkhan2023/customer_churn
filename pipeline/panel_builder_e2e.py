from __future__ import annotations

import os
import numpy as np
import pandas as pd

from typing import Optional, Dict, Tuple

from . import config as C
from .logger import get_logger
from .utils import ensure_dir

_log = get_logger("panel_builder")


# -----------------------------
# Helpers
# -----------------------------
def _read_excel_sheet(book_path: str, sheet_name: str, required: bool, kind: str) -> Optional[pd.DataFrame]:
    if sheet_name is None:
        _log.warning("[%s] sheet_name not provided; skipping.", kind)
        return None
    if not book_path or not os.path.exists(book_path):
        if required:
            raise FileNotFoundError(f"[{kind}] Excel book not found: {book_path}")
        _log.warning("[%s] Excel book missing; skipping.", kind)
        return None
    try:
        df = pd.read_excel(book_path, sheet_name=sheet_name, engine="openpyxl")
        _log.info("[%s] loaded from Excel: %s::%s (rows=%d, cols=%d)",
                  kind, book_path, sheet_name, df.shape[0], df.shape[1])
        return df
    except Exception as e:
        if required:
            raise
        _log.warning("[%s] failed to read sheet %s (%s); skipping.", kind, sheet_name, e)
        return None


def _monthify(df: pd.DataFrame, date_col: str, new_col: str = "YEAR_MONTH") -> pd.DataFrame:
    """Parse dates (with optional dayfirst) and create YEAR_MONTH Period[M]."""
    if date_col not in df.columns:
        raise RuntimeError(f"Date column '{date_col}' not in dataframe.")
    ser = pd.to_datetime(
        df[date_col], errors="coerce",
        dayfirst=getattr(C, "DATE_PARSE_DAYFIRST", False)
    )
    df[new_col] = ser.dt.to_period("M")
    return df


def _standardize_columns_upper(df: pd.DataFrame) -> pd.DataFrame:
    df.columns = [c.strip().upper().replace(" ", "_") for c in df.columns]
    return df


def trailing_mean_last_k(s: pd.Series, k: int, min_hist: int) -> pd.Series:
    """Rolling trailing mean of t-1..t-k; NaN if insufficient history."""
    return s.shift(1).rolling(window=k, min_periods=min_hist).mean()


def _agg_ops(pro: pd.DataFrame) -> pd.DataFrame:
    """Monthly revenue and unique shipment counts from PROCOST."""
    pro = pro.dropna(subset=["CUSTOMER_ID", "DATE_BILL"]).copy()
    pro = _monthify(pro, "DATE_BILL")
    agg = (pro.groupby(["CUSTOMER_ID", "YEAR_MONTH"], as_index=False)
             .agg(monthly_revenue=("ABF_REV", "sum"),
                  monthly_shipments=("PRONUMBER", "nunique")))
    return agg


def _agg_calls(call: Optional[pd.DataFrame]) -> pd.DataFrame:
    if call is None or call.empty:
        return pd.DataFrame(columns=["CUSTOMER_ID", "YEAR_MONTH", "aband_calls"])
    # Attempt to find date & metric columns
    date_col = "CALL_DATE" if "CALL_DATE" in call.columns else \
               next((c for c in call.columns if "DATE" in c.upper()), None)
    if not date_col:
        _log.warning("[calls] Date column not found; skipping.")
        return pd.DataFrame(columns=["CUSTOMER_ID", "YEAR_MONTH", "aband_calls"])
    call = call.dropna(subset=["CUSTOMER_ID"]).copy()
    call = _monthify(call, date_col)
    metric_col = "ABANDONED_CALLS" if "ABANDONED_CALLS" in call.columns else \
                 next((c for c in call.columns if c not in ["CUSTOMER_ID", date_col, "YEAR_MONTH"]), None)
    if not metric_col:
        _log.warning("[calls] Metric column not found; defaulting to zero.")
        return pd.DataFrame(columns=["CUSTOMER_ID", "YEAR_MONTH", "aband_calls"])
    call[metric_col] = pd.to_numeric(call[metric_col], errors="coerce").fillna(0)
    agg = (call.groupby(["CUSTOMER_ID", "YEAR_MONTH"], as_index=False)
              .agg(aband_calls=(metric_col, "sum")))
    return agg


def _agg_claims(claim: Optional[pd.DataFrame]) -> pd.DataFrame:
    if claim is None or claim.empty:
        return pd.DataFrame(columns=["CUSTOMER_ID", "YEAR_MONTH", "claims_cnt", "paid_amt", "ack_amt"])
    # find date col
    date_col = "RECEIVED_DATE" if "RECEIVED_DATE" in claim.columns else \
               next((c for c in claim.columns if "DATE" in c.upper()), None)
    if not date_col:
        _log.warning("[claims] Date column not found; skipping.")
        return pd.DataFrame(columns=["CUSTOMER_ID", "YEAR_MONTH", "claims_cnt", "paid_amt", "ack_amt"])
    claim = claim.dropna(subset=["CUSTOMER_ID"]).copy()
    claim = _monthify(claim, date_col)

    # known payment/ack fields (support multiple aliases)
    paid_candidates = ["PAID_AMT", "PAID_AMOUNT", "PAID", "PAIDVALUE"]
    ack_candidates  = ["ACK_AMT", "ACK_AMOUNT", "ACK", "ACKVALUE"]
    paid_col = next((c for c in paid_candidates if c in claim.columns), None)
    ack_col  = next((c for c in ack_candidates  if c in claim.columns), None)

    claim["has_claim"] = 1
    if paid_col: claim[paid_col] = pd.to_numeric(claim[paid_col], errors="coerce").fillna(0)
    if ack_col:  claim[ack_col]  = pd.to_numeric(claim[ack_col],  errors="coerce").fillna(0)

    aggdict = {"claims_cnt": ("has_claim", "sum")}
    if paid_col: aggdict["paid_amt"] = (paid_col, "sum")
    if ack_col:  aggdict["ack_amt"]  = (ack_col,  "sum")

    agg = (claim.groupby(["CUSTOMER_ID", "YEAR_MONTH"], as_index=False)
                .agg(**aggdict))

    # ensure columns exist
    for c in ["paid_amt", "ack_amt"]:
        if c not in agg.columns:
            agg[c] = 0.0
    return agg


def _build_spine_per_customer(ops_pairs: pd.DataFrame) -> pd.DataFrame:
    """
    Build per-customer continuous span: for each customer, months = min..max YEAR_MONTH over all provided pairs.
    This reproduces the earlier E2E behavior that yielded non-round totals (e.g., ~359 rows).
    """
    spans = (ops_pairs.groupby("CUSTOMER_ID")["YEAR_MONTH"]
             .agg(start="min", end="max")
             .reset_index())
    frames = []
    for _, r in spans.iterrows():
        if pd.isna(r["start"]) or pd.isna(r["end"]):
            continue
        months = pd.period_range(r["start"], r["end"], freq="M")
        if len(months) == 0:
            continue
        frames.append(pd.DataFrame({"CUSTOMER_ID": r["CUSTOMER_ID"], "YEAR_MONTH": months}))
    spine = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=["CUSTOMER_ID", "YEAR_MONTH"])
    _log.info("[spine:per_customer] customers=%d | rows=%d", ops_pairs["CUSTOMER_ID"].nunique(), len(spine))
    return spine


def _derive_acct_to_cust_from_procost(pro: pd.DataFrame) -> pd.DataFrame:
    if "ACCT_NUM" in pro.columns and "CUSTOMER_ID" in pro.columns:
        tmp = pro.dropna(subset=["ACCT_NUM", "CUSTOMER_ID"]).copy()
        if not tmp.empty:
            tmp["ACCT_NUM"] = tmp["ACCT_NUM"].astype(str).str.strip()
            dfm = (tmp.groupby("ACCT_NUM")["CUSTOMER_ID"]
                     .agg(lambda s: s.value_counts().idxmax())
                     .reset_index())
            _log.info("[crm_map:fallback] derived ACCT_NUM->CUSTOMER_ID rows=%d", len(dfm))
            return dfm
    _log.warning("[crm_map:fallback] ACCT_NUM or CUSTOMER_ID missing in PROCOST; cannot derive.")
    return pd.DataFrame(columns=["ACCT_NUM", "CUSTOMER_ID"])


def _load_crm_map_external() -> Optional[pd.DataFrame]:
    # prefer config path if present, else look for 'data/crm_customer_map.csv'
    candidates = []
    if getattr(C, "CRM_MAP_PATH", None):
        candidates.append(C.CRM_MAP_PATH)
    candidates.append(os.path.join("data", "crm_customer_map.csv"))
    candidates.append("crm_customer_map.csv")

    for path in candidates:
        if path and os.path.exists(path):
            df = pd.read_csv(path)
            df.columns = [c.strip().upper().replace(" ", "_") for c in df.columns]
            _log.info("[crm_map:external] loaded %s rows=%d", path, len(df))
            return df
    _log.warning("[crm_map:external] no external map found.")
    return None


def _enrich_crm_to_customer(activity: pd.DataFrame,
                            opty: pd.DataFrame,
                            pro: pd.DataFrame,
                            crm_map: Optional[pd.DataFrame]) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Map ACTIVITY and OPPORTUNITY frames to CUSTOMER_ID via:
      1) Preferred: crm_map using SF_ACCOUNTID (if present),
      2) Fallback: ACCT_NUM -> most frequent CUSTOMER_ID derived from PROCOST.
    Returns (activity_enriched, opty_enriched).
    """
    # Ensure date→YEAR_MONTH exists
    if "ACTIVITY_DATE" in activity.columns:
        activity = _monthify(activity, "ACTIVITY_DATE")
    if "OPTY_DATE" in opty.columns:
        opty = _monthify(opty, "OPTY_DATE")

    # Prepare fallback from PROCOST if needed
    acct_to_cust = pd.DataFrame(columns=["ACCT_NUM", "CUSTOMER_ID"])
    if crm_map is None:
        acct_to_cust = _derive_acct_to_cust_from_procost(pro)
    else:
        # external crm map may include ACCT_NUM and/or SF_ACCOUNTID
        if "ACCT_NUM" in crm_map.columns and "CUSTOMER_ID" in crm_map.columns:
            acct_to_cust = crm_map[["ACCT_NUM", "CUSTOMER_ID"]].dropna().drop_duplicates()
            acct_to_cust["ACCT_NUM"] = acct_to_cust["ACCT_NUM"].astype(str).str.strip()

    # --- Activity mapping
    act_enriched = activity.copy()
    act_enriched["CUSTOMER_ID"] = np.nan

    if crm_map is not None and "SF_ACCOUNTID" in activity.columns and "SF_ACCOUNTID" in crm_map.columns:
        act_enriched = activity.merge(
            crm_map[["SF_ACCOUNTID", "CUSTOMER_ID"]].drop_duplicates(),
            on="SF_ACCOUNTID", how="left", validate="m:1"
        )
        cov = act_enriched["CUSTOMER_ID"].notna().mean()
        _log.info("[activity] mapped via SF_ACCOUNTID coverage=%.1f%%", 100 * cov)
        # Fill remaining via ACCT_NUM if possible
        if "ACCT_NUM" in activity.columns and not acct_to_cust.empty:
            miss = act_enriched["CUSTOMER_ID"].isna()
            if miss.any():
                tmp = act_enriched.loc[miss, ["ACCT_NUM"]].copy()
                tmp["ACCT_NUM"] = tmp["ACCT_NUM"].astype(str).str.strip()
                act_enriched.loc[miss, "CUSTOMER_ID"] = tmp.merge(
                    acct_to_cust, on="ACCT_NUM", how="left"
                )["CUSTOMER_ID"].values
            cov2 = act_enriched["CUSTOMER_ID"].notna().mean()
            if cov2 > cov:
                _log.info("[activity] ACCT_NUM fallback coverage=%.1f%%", 100 * cov2)
    elif "ACCT_NUM" in activity.columns and not acct_to_cust.empty:
        tmp = activity.copy()
        tmp["ACCT_NUM"] = tmp["ACCT_NUM"].astype(str).str.strip()
        act_enriched = tmp.merge(acct_to_cust, on="ACCT_NUM", how="left", validate="m:1")
        cov = act_enriched["CUSTOMER_ID"].notna().mean()
        _log.info("[activity] mapped via ACCT_NUM coverage=%.1f%%", 100 * cov)
    else:
        _log.warning("[activity] could not map to CUSTOMER_ID; coverage=0%%")

    # --- Opportunity mapping
    opty_enriched = opty.copy()
    opty_enriched["CUSTOMER_ID"] = np.nan

    if crm_map is not None and "SF_ACCOUNTID" in opty.columns and "SF_ACCOUNTID" in crm_map.columns:
        opty_enriched = opty.merge(
            crm_map[["SF_ACCOUNTID", "CUSTOMER_ID"]].drop_duplicates(),
            on="SF_ACCOUNTID", how="left", validate="m:1"
        )
        cov = opty_enriched["CUSTOMER_ID"].notna().mean()
        _log.info("[opportunity] mapped via SF_ACCOUNTID coverage=%.1f%%", 100 * cov)
        if "ACCT_NUM" in opty.columns and not acct_to_cust.empty:
            miss = opty_enriched["CUSTOMER_ID"].isna()
            if miss.any():
                tmp = opty_enriched.loc[miss, ["ACCT_NUM"]].copy()
                tmp["ACCT_NUM"] = tmp["ACCT_NUM"].astype(str).str.strip()
                opty_enriched.loc[miss, "CUSTOMER_ID"] = tmp.merge(
                    acct_to_cust, on="ACCT_NUM", how="left"
                )["CUSTOMER_ID"].values
            cov2 = opty_enriched["CUSTOMER_ID"].notna().mean()
            if cov2 > cov:
                _log.info("[opportunity] ACCT_NUM fallback coverage=%.1f%%", 100 * cov2)
    elif "ACCT_NUM" in opty.columns and not acct_to_cust.empty:
        tmp = opty.copy()
        tmp["ACCT_NUM"] = tmp["ACCT_NUM"].astype(str).str.strip()
        opty_enriched = tmp.merge(acct_to_cust, on="ACCT_NUM", how="left", validate="m:1")
        cov = opty_enriched["CUSTOMER_ID"].notna().mean()
        _log.info("[opportunity] mapped via ACCT_NUM coverage=%.1f%%", 100 * cov)
    else:
        _log.warning("[opportunity] could not map to CUSTOMER_ID; coverage=0%%")

    return act_enriched, opty_enriched


def _aggregate_activity(act_enriched: pd.DataFrame) -> pd.DataFrame:
    """
    Aggregate ACTIVITY to CUSTOMER_ID×YEAR_MONTH. Supports:
      - numeric columns: TOTAL_ACTIVITY_COUNT, MEETING_COUNT, EMAIL_COUNT, CALL_COUNT
      - or TYPE strings (count keywords: meeting/email/call) + total count
    """
    if act_enriched is None or act_enriched.empty:
        return pd.DataFrame(columns=["CUSTOMER_ID", "YEAR_MONTH", "total_activity", "meetings", "emails", "calls"])
    if "YEAR_MONTH" not in act_enriched.columns:
        _log.warning("[activity] YEAR_MONTH missing; skipping.")
        return pd.DataFrame(columns=["CUSTOMER_ID", "YEAR_MONTH", "total_activity", "meetings", "emails", "calls"])

    numeric_cols = ["TOTAL_ACTIVITY_COUNT", "MEETING_COUNT", "EMAIL_COUNT", "CALL_COUNT"]
    if all(c in act_enriched.columns for c in numeric_cols):
        agg = (act_enriched.dropna(subset=["CUSTOMER_ID", "YEAR_MONTH"])
               .groupby(["CUSTOMER_ID", "YEAR_MONTH"], as_index=False)
               .agg(total_activity=("TOTAL_ACTIVITY_COUNT", "sum"),
                    meetings=("MEETING_COUNT", "sum"),
                    emails=("EMAIL_COUNT", "sum"),
                    calls=("CALL_COUNT", "sum")))
        return agg

    # TYPE-based fallback
    if "TYPE" in act_enriched.columns:
        tmp = act_enriched.dropna(subset=["CUSTOMER_ID", "YEAR_MONTH"]).copy()
        tmp["TYPE"] = tmp["TYPE"].astype(str).str.lower()
        agg = (tmp.groupby(["CUSTOMER_ID", "YEAR_MONTH"], as_index=False)
               .agg(total_activity=("TYPE", "size"),
                    meetings=("TYPE", lambda s: (s.str.contains("meeting")).sum()),
                    emails=("TYPE", lambda s: (s.str.contains("email")).sum()),
                    calls=("TYPE", lambda s: (s.str.contains("call")).sum())))
        return agg

    # No usable fields
    _log.warning("[activity] No numeric count columns or TYPE found; default zeros.")
    return pd.DataFrame(columns=["CUSTOMER_ID", "YEAR_MONTH", "total_activity", "meetings", "emails", "calls"])


def _aggregate_opportunity(opty_enriched: pd.DataFrame) -> pd.DataFrame:
    """
    Aggregate OPPORTUNITY to CUSTOMER_ID×YEAR_MONTH. Supports:
      - numeric columns: OPPORTUNITY_COUNT, OPPORTUNITY_WON, OPPORTUNITY_LOST, OPPORTUNITY_OPEN
      - or STAGE strings (won/lost/open) + total count
    """
    if opty_enriched is None or opty_enriched.empty:
        return pd.DataFrame(columns=["CUSTOMER_ID", "YEAR_MONTH", "opportunities", "won", "lost", "open"])
    if "YEAR_MONTH" not in opty_enriched.columns:
        _log.warning("[opportunity] YEAR_MONTH missing; skipping.")
        return pd.DataFrame(columns=["CUSTOMER_ID", "YEAR_MONTH", "opportunities", "won", "lost", "open"])

    numeric_cols = ["OPPORTUNITY_COUNT", "OPPORTUNITY_WON", "OPPORTUNITY_LOST", "OPPORTUNITY_OPEN"]
    if all(c in opty_enriched.columns for c in numeric_cols):
        agg = (opty_enriched.dropna(subset=["CUSTOMER_ID", "YEAR_MONTH"])
               .groupby(["CUSTOMER_ID", "YEAR_MONTH"], as_index=False)
               .agg(opportunities=("OPPORTUNITY_COUNT", "sum"),
                    won=("OPPORTUNITY_WON", "sum"),
                    lost=("OPPORTUNITY_LOST", "sum"),
                    open=("OPPORTUNITY_OPEN", "sum")))
        return agg

    # STAGE-based fallback
    if "STAGE" in opty_enriched.columns:
        tmp = opty_enriched.dropna(subset=["CUSTOMER_ID", "YEAR_MONTH"]).copy()
        tmp["STAGE"] = tmp["STAGE"].astype(str).str.lower()
        agg = (tmp.groupby(["CUSTOMER_ID", "YEAR_MONTH"], as_index=False)
               .agg(opportunities=("STAGE", "size"),
                    won=("STAGE", lambda s: (s.str.contains("won")).sum()),
                    lost=("STAGE", lambda s: (s.str.contains("lost")).sum()),
                    open=("STAGE", lambda s: (s.str.contains("open")).sum())))
        return agg

    # No usable fields
    _log.warning("[opportunity] No numeric count columns or STAGE found; default zeros.")
    return pd.DataFrame(columns=["CUSTOMER_ID", "YEAR_MONTH", "opportunities", "won", "lost", "open"])


# -----------------------------
# Main builder
# -----------------------------
def build_and_save_panel(write_path: Optional[str] = None) -> str:
    """
    Build the end-to-end customer-month panel and write to CSV (C.PANEL_PATH by default).
    Returns the path written.
    """
    write_path = write_path or C.PANEL_PATH
    ensure_dir(os.path.dirname(write_path) or ".")

    # ---- Load Excel ----
    book = getattr(C, "EXCEL_BOOK_PATH", None)
    if not book:
        raise FileNotFoundError("config.EXCEL_BOOK_PATH not set. Please provide the workbook path.")

    pro   = _read_excel_sheet(book, getattr(C, "SHEET_PROCOST", "procost"), True,  "procost")
    call  = _read_excel_sheet(book, getattr(C, "SHEET_ABANDONED_CALLS", "Abamdoned_call_data"), False, "calls")
    claim = _read_excel_sheet(book, getattr(C, "SHEET_CLAIMS", "claim_data"), False, "claims")
    rfmlp = _read_excel_sheet(book, getattr(C, "SHEET_RFM", "rfmlp-recency"), False, "rfm")
    act   = _read_excel_sheet(book, getattr(C, "SHEET_ACTIVITY", "activity"), False, "activity")
    opty  = _read_excel_sheet(book, getattr(C, "SHEET_OPPORTUNITY", "opportunity"), False, "opportunity")

    # Standardize headers to UPPER_SNAKE
    for df in [pro, call, claim, rfmlp, act, opty]:
        if df is not None:
            _standardize_columns_upper(df)

    # ---- Ops aggregates ----
    # Parse PROCOST 'DATE_BILL'
    if "DATE_BILL" not in pro.columns:
        raise RuntimeError("[procost] DATE_BILL column missing.")
    pro["DATE_BILL"] = pd.to_datetime(
        pro["DATE_BILL"], errors="coerce",
        dayfirst=getattr(C, "DATE_PARSE_DAYFIRST", False)
    )
    if "ABF_REV" not in pro.columns or "PRONUMBER" not in pro.columns or "CUSTOMER_ID" not in pro.columns:
        raise RuntimeError("[procost] Required columns missing: ABF_REV / PRONUMBER / CUSTOMER_ID.")

    pro_agg = _agg_ops(pro)
    call_agg = _agg_calls(call)
    claim_agg = _agg_claims(claim)

    # ---- Spine = per-customer continuous span across ops/calls/claims ----
    pairs = []
    if not pro_agg.empty:   pairs.append(pro_agg[["CUSTOMER_ID", "YEAR_MONTH"]])
    if not call_agg.empty:  pairs.append(call_agg[["CUSTOMER_ID", "YEAR_MONTH"]])
    if not claim_agg.empty: pairs.append(claim_agg[["CUSTOMER_ID", "YEAR_MONTH"]])

    if not pairs:
        _log.warning("No ops/service/claims pairs found; creating empty panel.")
        pd.DataFrame(columns=["CUSTOMER_ID", "YEAR_MONTH"]).to_csv(write_path, index=False)
        return write_path

    all_pairs = pd.concat(pairs, ignore_index=True).drop_duplicates()
    spine = _build_spine_per_customer(all_pairs)

    # ---- Merge ops/service/claims ----
    cm = spine.merge(pro_agg, on=["CUSTOMER_ID", "YEAR_MONTH"], how="left")
    cm["monthly_revenue"] = pd.to_numeric(cm["monthly_revenue"], errors="coerce").fillna(0.0)
    cm["monthly_shipments"] = pd.to_numeric(cm["monthly_shipments"], errors="coerce").fillna(0.0)

    cm = cm.merge(call_agg, on=["CUSTOMER_ID", "YEAR_MONTH"], how="left")
    if "aband_calls" in cm.columns:
        cm["aband_calls"] = pd.to_numeric(cm["aband_calls"], errors="coerce").fillna(0.0)
    else:
        cm["aband_calls"] = 0.0

    cm = cm.merge(claim_agg, on=["CUSTOMER_ID", "YEAR_MONTH"], how="left")
    for c in ["claims_cnt", "paid_amt", "ack_amt"]:
        if c in cm.columns:
            cm[c] = pd.to_numeric(cm[c], errors="coerce").fillna(0.0)
        else:
            cm[c] = 0.0

    # Sort by time
    cm = cm.sort_values(["CUSTOMER_ID", "YEAR_MONTH"]).reset_index(drop=True)

    # ---- CRM mapping ----
    crm_map = None
    if getattr(C, "SHEET_CRM_MAP", None):
        crm_map = _read_excel_sheet(book, C.SHEET_CRM_MAP, False, "crm_map")
        if crm_map is not None:
            crm_map = _standardize_columns_upper(crm_map)
    if crm_map is None:
        crm_map = _load_crm_map_external()

    act = act if act is not None else pd.DataFrame()
    opty = opty if opty is not None else pd.DataFrame()

    # Normalize date columns in CRM for monthification
    if "ACTIVITY_DATE" in act.columns:
        act["ACTIVITY_DATE"] = pd.to_datetime(
            act["ACTIVITY_DATE"], errors="coerce",
            dayfirst=getattr(C, "DATE_PARSE_DAYFIRST", False)
        )
    if "OPTY_DATE" in opty.columns:
        opty["OPTY_DATE"] = pd.to_datetime(
            opty["OPTY_DATE"], errors="coerce",
            dayfirst=getattr(C, "DATE_PARSE_DAYFIRST", False)
        )

    act_enriched, opty_enriched = _enrich_crm_to_customer(act, opty, pro, crm_map)
    act_m  = _aggregate_activity(act_enriched)
    opty_m = _aggregate_opportunity(opty_enriched)

    # Merge CRM monthly features
    if not act_m.empty:
        cm = cm.merge(act_m, on=["CUSTOMER_ID", "YEAR_MONTH"], how="left")
    if not opty_m.empty:
        cm = cm.merge(opty_m, on=["CUSTOMER_ID", "YEAR_MONTH"], how="left")

    # Fill missing CRM features with zeros
    for c in ["total_activity", "meetings", "emails", "calls", "opportunities", "won", "lost", "open"]:
        if c not in cm.columns:
            cm[c] = 0.0
        cm[c] = pd.to_numeric(cm[c], errors="coerce").fillna(0.0)

    _log.info("CRM features merged. Panel shape now: rows=%d, cols=%d", cm.shape[0], cm.shape[1])

    # ---- Baselines / WI / churn ----
    # Re-aggregate raw procost for baseline inputs at t
    pro_base = pro.dropna(subset=["CUSTOMER_ID", "DATE_BILL"]).copy()
    pro_base["YEAR_MONTH"] = pro_base["DATE_BILL"].dt.to_period("M")
    base_month = (pro_base.groupby(["CUSTOMER_ID", "YEAR_MONTH"], as_index=False)
                  .agg(rev_for_base=("ABF_REV", "sum"),
                       shp_for_base=("PRONUMBER", "nunique")))

    cm = cm.merge(base_month, on=["CUSTOMER_ID", "YEAR_MONTH"], how="left")

    k = getattr(C, "BASELINE_WINDOW", 3)
    h = getattr(C, "MIN_HISTORY", 2)
    cm["rev_baseline"] = cm.groupby("CUSTOMER_ID")["rev_for_base"].transform(lambda s: trailing_mean_last_k(s, k=k, min_hist=h))
    cm["shp_baseline"] = cm.groupby("CUSTOMER_ID")["shp_for_base"].transform(lambda s: trailing_mean_last_k(s, k=k, min_hist=h))

    cm["rev_norm"] = np.where(cm["rev_baseline"] > 0, cm["monthly_revenue"] / cm["rev_baseline"], np.nan)
    cm["shp_norm"] = np.where(cm["shp_baseline"] > 0, cm["monthly_shipments"] / cm["shp_baseline"], np.nan)

    w_rev = getattr(C, "WEIGHT_REV", 0.8)
    w_shp = getattr(C, "WEIGHT_SHP", 0.2)
    cm["WI"] = w_rev * cm["rev_norm"] + w_shp * cm["shp_norm"]

    cm["churn"] = (cm["WI"] <= getattr(C, "WI_THRESHOLD", 0.30)).astype("Int64")

    # Lags (t-1) for service & CRM (as in your E2E)
    lag_cols = ["aband_calls", "claims_cnt", "paid_amt", "ack_amt",
                "meetings", "emails", "calls", "opportunities", "won", "lost", "open"]
    for c in lag_cols:
        cm[f"{c}_t1"] = cm.groupby("CUSTOMER_ID")[c].shift(1)

    # RFM snapshot: last snapshot per customer from rfmlp
    if rfmlp is not None and not rfmlp.empty and {"CUSTOMER_ID"}.issubset(rfmlp.columns):
        # Try common RFM column names
        rfm_cols = ["RECENCY", "FREQUENCY", "MONETARY", "LONGEVITY", "PROFIT"]
        missing = [c for c in rfm_cols if c not in rfmlp.columns]
        if missing:
            _log.warning("[rfm] missing expected columns %s; attaching only available ones.", missing)
        # If DATE_BILL available, take the last snapshot per customer
        if "DATE_BILL" in rfmlp.columns:
            rfmlp["DATE_BILL"] = pd.to_datetime(
                rfmlp["DATE_BILL"], errors="coerce",
                dayfirst=getattr(C, "DATE_PARSE_DAYFIRST", False)
            )
            rf_last = (rfmlp.dropna(subset=["CUSTOMER_ID"])
                            .sort_values("DATE_BILL")
                            .groupby("CUSTOMER_ID")
                            .tail(1))
        else:
            rf_last = rfmlp.dropna(subset=["CUSTOMER_ID"]).copy()
            rf_last = rf_last.groupby("CUSTOMER_ID").last().reset_index()

        attach_cols = ["CUSTOMER_ID"] + [c for c in rfm_cols if c in rf_last.columns]
        cm = cm.merge(rf_last[attach_cols], on="CUSTOMER_ID", how="left")

    # Final sanitation: ±∞ → NaN, numeric coercion
    num_cols = cm.select_dtypes(include=[np.number]).columns
    cm[num_cols] = cm[num_cols].replace([np.inf, -np.inf], np.nan)

    # Save
    cm_out = cm.copy()
    cm_out["YEAR_MONTH"] = cm_out["YEAR_MONTH"].astype(str)
    cm_out = cm_out.sort_values(["CUSTOMER_ID", "YEAR_MONTH"]).reset_index(drop=True)

    cm_out.to_csv(write_path, index=False)
    _log.info("Panel written to: %s (rows=%d, cols=%d)", write_path, cm_out.shape[0], cm_out.shape[1])

    return write_path


if __name__ == "__main__":
    out = build_and_save_panel(C.PANEL_PATH)
    print("Wrote:", out)