from __future__ import annotations
import matplotlib
matplotlib.use("Agg")

import os, json, warnings, joblib, numpy as np, pandas as pd, matplotlib.pyplot as plt
from sklearn.exceptions import FitFailedWarning
from sklearn.model_selection import TimeSeriesSplit, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    make_scorer, roc_auc_score, f1_score, recall_score, precision_score,
    average_precision_score, accuracy_score, confusion_matrix, roc_curve, precision_recall_curve
)
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, HistGradientBoostingClassifier

from . import config as C
from .panel_loader import load_panel
from .logger import get_logger

_log = get_logger("model_selector")

def _save_roc_pr_curves(y_true, y_prob, out_roc: str, out_pr: str) -> tuple[float, float]:
    os.makedirs(os.path.dirname(out_roc), exist_ok=True)
    if len(np.unique(y_true)) > 1:
        fpr, tpr, _ = roc_curve(y_true, y_prob); auc = roc_auc_score(y_true, y_prob)
        plt.figure(figsize=(5.2,4)); plt.plot(fpr,tpr,label=f"AUC={auc:.3f}"); plt.plot([0,1],[0,1],'k--',alpha=.4)
        plt.title("ROC Curve (2-month test)"); plt.xlabel("FPR"); plt.ylabel("TPR"); plt.legend(loc="lower right"); plt.tight_layout(); plt.savefig(out_roc, dpi=150); plt.close()
    else:
        auc = float('nan')
    prec, rec, _ = precision_recall_curve(y_true, y_prob); ap = average_precision_score(y_true, y_prob)
    plt.figure(figsize=(5.2,4)); plt.plot(rec,prec,label=f"AP={ap:.3f}"); plt.title("Precision-Recall Curve (2-month test)")
    plt.xlabel("Recall"); plt.ylabel("Precision"); plt.legend(loc="upper right"); plt.tight_layout(); plt.savefig(out_pr, dpi=150); plt.close()
    return float(auc), float(ap)

def _save_confusion(y_true, y_pred, out_csv: str):
    os.makedirs(os.path.dirname(out_csv), exist_ok=True)
    cm = confusion_matrix(y_true, y_pred, labels=[0,1])
    tn, fp, fn, tp = cm.ravel() if cm.size==4 else (0,0,0,0)
    pd.DataFrame([{"TN":tn,"FP":fp,"FN":fn,"TP":tp}]).to_csv(out_csv, index=False)
    return tn, fp, fn, tp

def _save_confusion_by_month(meta_df: pd.DataFrame, y_true, y_pred, out_csv: str):
    os.makedirs(os.path.dirname(out_csv), exist_ok=True)
    rows=[]; ym = meta_df['YEAR_MONTH'].values
    for m in np.unique(ym):
        mask = (ym==m); cm = confusion_matrix(np.array(y_true)[mask], np.array(y_pred)[mask], labels=[0,1])
        tn, fp, fn, tp = cm.ravel() if cm.size==4 else (0,0,0,0)
        rows.append({"YEAR_MONTH": str(m), "TN":tn, "FP":fp, "FN":fn, "TP":tp})
    pd.DataFrame(rows).to_csv(out_csv, index=False)

def _plot_confusion_heatmap(tn, fp, fn, tp, out_png: str):
    os.makedirs(os.path.dirname(out_png), exist_ok=True)
    cm = np.array([[tn,fp],[fn,tp]]); import matplotlib.pyplot as plt
    plt.figure(figsize=(4.5,4)); plt.imshow(cm, cmap='Blues')
    for i in range(2):
        for j in range(2):
            plt.text(j,i,cm[i,j],ha='center',va='center',color='black',fontsize=12)
    plt.xticks([0,1],["Pred 0","Pred 1"]); plt.yticks([0,1],["True 0","True 1"])
    plt.title("Confusion Matrix (2-month test)"); plt.tight_layout(); plt.savefig(out_png, dpi=150); plt.close()

def valid_timeseries_splits(X: pd.DataFrame, y: pd.Series, n_splits: int = 3):
    tscv = TimeSeriesSplit(n_splits=n_splits); splits=[]
    for tr_idx, va_idx in tscv.split(X):
        ytr = y.iloc[tr_idx] if hasattr(y,'iloc') else y[tr_idx]
        yva = y.iloc[va_idx] if hasattr(y,'iloc') else y[va_idx]
        if (np.unique(ytr).size>=2) and (np.unique(yva).size>=2):
            splits.append((tr_idx,va_idx))
    return splits

def get_or_train_model(model_path: str = os.path.join(C.MODEL_DIR, "best_model.joblib"), force: bool = C.FORCE_RETRAIN, regenerate_artifacts: bool = C.REGENERATE_MODEL_ARTIFACTS):
    os.makedirs(C.MODEL_DIR, exist_ok=True); os.makedirs('logs', exist_ok=True); os.makedirs('outputs', exist_ok=True)
    auc_scorer = make_scorer(roc_auc_score, needs_proba=True)

    def _write_artifacts_from_pack(best_pack: dict, df: pd.DataFrame):
        mdf = df[~df[C.TARGET].isna()].copy(); months_sorted = sorted(mdf['YEAR_MONTH'].unique()); TEST_MONTHS=2
        test_months = months_sorted[-TEST_MONTHS:]; test_mask = mdf['YEAR_MONTH'].isin(test_months)
        feature_cols = best_pack['feature_cols']; X_test = mdf.loc[test_mask, feature_cols]; y_test = mdf.loc[test_mask, C.TARGET].astype(int)
        meta_test = mdf.loc[test_mask, ['CUSTOMER_ID','YEAR_MONTH']].reset_index(drop=True)
        est = best_pack['estimator']
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            proba = est.predict_proba(X_test)[:,1] if hasattr(est,'predict_proba') else est.decision_function(X_test)
        y_pred = (proba>=0.5).astype(int)
        test_pred_path = os.path.join('outputs','test_predictions.csv')
        pd.DataFrame({
            'CUSTOMER_ID': meta_test['CUSTOMER_ID'], 'YEAR_MONTH': meta_test['YEAR_MONTH'], 'y_true': y_test.values, 'y_prob': proba, 'y_pred': y_pred
        }).to_csv(test_pred_path, index=False)
        acc=accuracy_score(y_test,y_pred); prec=precision_score(y_test,y_pred,zero_division=0); rec=recall_score(y_test,y_pred,zero_division=0); f1=f1_score(y_test,y_pred,zero_division=0)
        auc = roc_auc_score(y_test, proba) if y_test.nunique()>1 else float('nan'); ap=average_precision_score(y_test, proba)
        roc_png=os.path.join('logs','roc_curve_test.png'); pr_png=os.path.join('logs','pr_curve_test.png'); _save_roc_pr_curves(y_test.values, proba, roc_png, pr_png)
        cm_csv=os.path.join('logs','confusion_matrix_test.csv'); tn,fp,fn,tp=_save_confusion(y_test.values, y_pred, cm_csv)
        cm_by_m_csv=os.path.join('logs','confusion_matrix_by_month.csv'); _save_confusion_by_month(meta_test, y_test.values, y_pred, cm_by_m_csv)
        cm_png=os.path.join('logs','confusion_matrix_heatmap.png'); _plot_confusion_heatmap(tn,fp,fn,tp, cm_png)
        report={
            'best_model': best_pack.get('model'), 'train_window': best_pack.get('train_window'), 'params': best_pack.get('params'), 'feature_count': len(feature_cols), 'test_months': list(map(str,test_months)),
            'metrics': {'accuracy':acc,'precision':prec,'recall':rec,'f1':f1,'auc':auc,'average_precision':ap,'tn':int(tn),'fp':int(fp),'fn':int(fn),'tp':int(tp)},
            'artifacts': {
                'selection_summary_csv': os.path.join('logs','model_selection_summary.csv'),
                'test_predictions_csv': test_pred_path,
                'confusion_matrix_csv': cm_csv,
                'confusion_matrix_by_month_csv': cm_by_m_csv,
                'roc_png': roc_png,
                'pr_png': pr_png,
                'confusion_heatmap_png': cm_png,
                'model_path': model_path
            }
        }
        report_path=os.path.join('logs','model_report.json'); open(report_path,'w',encoding='utf-8').write(json.dumps(report, indent=2)); _log.info("Saved best model report => %s", report_path)
        return report_path

    if os.path.exists(model_path) and not force:
        best_pack = joblib.load(model_path); _log.info("Loading existing best model from %s", model_path)
        if regenerate_artifacts:
            df = load_panel(); _write_artifacts_from_pack(best_pack, df)
        return best_pack

    _log.info("Starting model selection...")
    df = load_panel(); df = df.sort_values(['CUSTOMER_ID','YEAR_MONTH']).reset_index(drop=True)
    uniq = set(df[C.TARGET].dropna().unique().tolist())
    if not uniq.issubset({0,1}):
        raise RuntimeError(f"Target {C.TARGET} must be binary (0/1). Found: {sorted(uniq)}")
    feats_all = [c for c in C.FEATURES if c in df.columns]
    mdf = df[~df[C.TARGET].isna()].copy(); months_sorted = sorted(mdf['YEAR_MONTH'].unique()); TEST_MONTHS=2
    if len(months_sorted) < TEST_MONTHS + 2:
        raise RuntimeError("Not enough months for time-aware selection (need at least 4 labeled months).")
    test_months = months_sorted[-TEST_MONTHS:]; train_end = months_sorted[-(TEST_MONTHS+1)]
    test_mask = mdf['YEAR_MONTH'].isin(test_months); meta_test = mdf.loc[test_mask, ['CUSTOMER_ID','YEAR_MONTH']].reset_index(drop=True)

    num_imputer = SimpleImputer(strategy='median'); scaler = StandardScaler()
    pipe_lr = Pipeline([('imputer', num_imputer), ('scaler', scaler), ('clf', LogisticRegression(solver='saga', penalty='elasticnet', max_iter=4000, random_state=42))])
    lr_grid = {'clf__C': [0.1, 1.0, 10.0], 'clf__l1_ratio': [0.0, 0.5, 1.0]}
    pipe_rf = Pipeline([('imputer', num_imputer), ('clf', RandomForestClassifier(random_state=42, n_jobs=-1))])
    rf_grid = {'clf__n_estimators': [300, 500], 'clf__max_depth': [None, 5, 10], 'clf__min_samples_leaf': [1, 5]}
    pipe_gb = Pipeline([('imputer', num_imputer), ('clf', GradientBoostingClassifier(random_state=42))])
    gb_grid = {'clf__n_estimators': [200, 400], 'clf__learning_rate': [0.05, 0.1], 'clf__max_depth': [2, 3]}
    pipe_hg = Pipeline([('imputer', num_imputer), ('clf', HistGradientBoostingClassifier(random_state=42))])
    hg_grid = {'clf__max_depth': [None, 6, 10], 'clf__learning_rate': [0.05, 0.1], 'clf__max_iter': [200, 400]}

    models = [('LR', pipe_lr, lr_grid), ('RF', pipe_rf, rf_grid), ('GB', pipe_gb, gb_grid), ('HGB', pipe_hg, hg_grid)]

    summary_rows=[]; best_tuple=(-1,-1,-1); best_pack=None
    for k in C.TRAIN_WINDOWS:
        idx_end = months_sorted.index(train_end); start = max(0, idx_end - k + 1); train_periods = months_sorted[start: idx_end+1]
        train_mask = mdf['YEAR_MONTH'].isin(train_periods)
        X_train_full = mdf.loc[train_mask, feats_all]; valid_cols = [c for c in feats_all if X_train_full[c].notna().any()]
        if len(valid_cols) < 5:
            _log.debug("Skipping window=%s (usable features=%d < 5)", k, len(valid_cols)); continue
        # X_train = mdf.loc[train_mask, valid_cols]; y_train = mdf.loc[train_mask, C.TARGET].astype(int)
        # X_test  = mdf.loc[test_mask, valid_cols]; y_test  = mdf.loc[test_mask, C.TARGET].astype(int)

        # After you build X_train and X_test (right after selecting valid_cols)
        X_train = mdf.loc[train_mask, valid_cols].replace([np.inf, -np.inf], np.nan)
        y_train = mdf.loc[train_mask, C.TARGET].astype(int)

        X_test  = mdf.loc[test_mask,  valid_cols].replace([np.inf, -np.inf], np.nan)
        y_test  = mdf.loc[test_mask,  C.TARGET].astype(int)
        if (len(X_train) < 30) or (y_train.nunique() < 2):
            _log.debug("Skipping window=%s (n_train=%d, classes=%d)", k, len(X_train), y_train.nunique()); continue
        cv_splits = valid_timeseries_splits(X_train, y_train, n_splits=3)
        if not cv_splits:
            _log.debug("Skipping window=%s (no valid CV folds with >=2 classes)", k); continue
        for name, pipe, grid in models:
            gs = GridSearchCV(estimator=pipe, param_grid=grid, scoring=auc_scorer, cv=cv_splits, n_jobs=-1, refit=True, verbose=0, error_score=np.nan)
            with warnings.catch_warnings():
                warnings.simplefilter('ignore', category=FitFailedWarning)
                warnings.simplefilter('ignore', category=UserWarning)
                
                warnings.filterwarnings(
                "ignore",
                message=".*'penalty' was deprecated.*",
                category=FutureWarning,
                module=r"sklearn\.linear_model\._logistic"
                )
                warnings.filterwarnings(
                "ignore",
                message=".*'n_jobs' has no effect.*",
                category=FutureWarning,
                module=r"sklearn\.linear_model\._logistic"
                )

                gs.fit(X_train, y_train)
            est = gs.best_estimator_
            with warnings.catch_warnings():
                warnings.simplefilter('ignore', category=UserWarning)
                proba = est.predict_proba(X_test)[:,1] if hasattr(est,'predict_proba') else est.decision_function(X_test)
            y_pred = (proba>=0.5).astype(int)
            auc = roc_auc_score(y_test, proba) if y_test.nunique()>1 else np.nan
            ap  = average_precision_score(y_test, proba); f1 = f1_score(y_test, y_pred, zero_division=0)
            rec = recall_score(y_test, y_pred, zero_division=0); prec = precision_score(y_test, y_pred, zero_division=0); acc = accuracy_score(y_test, y_pred)
            summary_rows.append({"train_window":k,"model":name,"best_params":gs.best_params_,"TEST_AUC":auc,"TEST_AP":ap,"TEST_F1@0.5":f1,"TEST_Recall@0.5":rec,"TEST_Precision@0.5":prec,"TEST_Accuracy@0.5":acc,"train_rows":int(len(X_train)),"test_rows":int(len(X_test))})
            sel = (np.nan_to_num(auc, nan=-1.0), f1, rec)
            if sel > best_tuple:
                best_tuple = sel
                best_pack = {"train_window":k, "model":name, "params":gs.best_params_, "estimator":est, "feature_cols":valid_cols, "test_meta":meta_test.copy(), "y_test": y_test.values, "y_prob": proba, "y_pred": y_pred}

    sel_path = os.path.join('logs','model_selection_summary.csv');
    pd.DataFrame(summary_rows).sort_values(["TEST_AUC","TEST_F1@0.5","TEST_Recall@0.5"], ascending=[False,False,False]).to_csv(sel_path, index=False)
    _log.info("Saved model selection summary => %s", sel_path)
    if best_pack is None:
        raise RuntimeError("Could not train a valid model. Check data sufficiency / label balance.")
    joblib.dump(best_pack, model_path)
    pred_df = best_pack['test_meta'].copy(); pred_df['y_true']=best_pack['y_test']; pred_df['y_prob']=best_pack['y_prob']; pred_df['y_pred']=best_pack['y_pred']
    test_pred_path = os.path.join('outputs','test_predictions.csv'); pred_df.to_csv(test_pred_path, index=False)
    y_true = best_pack['y_test']; y_prob = best_pack['y_prob']; y_pred = best_pack['y_pred']
    acc=accuracy_score(y_true,y_pred); prec=precision_score(y_true,y_pred,zero_division=0); rec=recall_score(y_true,y_pred,zero_division=0); f1=f1_score(y_true,y_pred,zero_division=0)
    auc = roc_auc_score(y_true, y_prob) if len(np.unique(y_true))>1 else np.nan; ap=average_precision_score(y_true, y_prob)
    roc_png=os.path.join('logs','roc_curve_test.png'); pr_png=os.path.join('logs','pr_curve_test.png'); _save_roc_pr_curves(y_true, y_prob, roc_png, pr_png)
    cm_csv=os.path.join('logs','confusion_matrix_test.csv'); tn,fp,fn,tp=_save_confusion(y_true, y_pred, cm_csv)
    cm_by_m_csv=os.path.join('logs','confusion_matrix_by_month.csv'); _save_confusion_by_month(best_pack['test_meta'], y_true, y_pred, cm_by_m_csv)
    cm_png=os.path.join('logs','confusion_matrix_heatmap.png'); _plot_confusion_heatmap(tn,fp,fn,tp, cm_png)
    report={
        'best_model': best_pack['model'], 'train_window': best_pack['train_window'], 'params': best_pack['params'], 'feature_count': len(best_pack['feature_cols']), 'test_months': list(map(str, test_months)),
        'metrics': {'accuracy':acc,'precision':prec,'recall':rec,'f1':f1,'auc':auc,'average_precision':ap,'tn':int(tn),'fp':int(fp),'fn':int(fn),'tp':int(tp)},
        'artifacts': {'selection_summary_csv': sel_path, 'test_predictions_csv': test_pred_path, 'confusion_matrix_csv': cm_csv, 'confusion_matrix_by_month_csv': cm_by_m_csv, 'roc_png': roc_png, 'pr_png': pr_png, 'confusion_heatmap_png': cm_png, 'model_path': model_path}
    }
    report_path=os.path.join('logs','model_report.json'); open(report_path,'w',encoding='utf-8').write(json.dumps(report, indent=2)); _log.info("Saved best model report => %s", report_path)
    _log.info("Best: model=%s | window=%s | AUC=%.3f | F1@0.5=%.3f | Recall@0.5=%.3f | Acc=%.3f", report['best_model'], report['train_window'], auc, f1, rec, acc)
    return best_pack
