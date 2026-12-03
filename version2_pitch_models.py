"""Compare global and pitch-specific LightGBM models using Version 2 features.

Run `python version2_pitch_models.py` from the project directory with the
TrackMan export configured in PITCH_CSV. The export supplies pitcher IDs,
corrected pitch types, pitch measurements, run values, and pitch calls.

Each target gets its own training rows and pitcher-grouped folds. For each
pitch type, the hybrid uses the separate model if it beats the global model
on the same held-out pitches. Run value uses RMSE, then MAE. Called strikes
plus whiffs (CSW) uses AUC, with log loss for ties or unavailable AUC.

Start with run_summary.json for overall metrics and
model_comparison_by_pitchtype_*.csv for each pitch type's selected_strategy.
The oof_predictions_*.csv files contain validation predictions. The
scored_pitches.csv and leaderboard files use models refit on all eligible rows.

Validation is retrospective. Approach-angle adjustments and pitcher averages
are computed before the fold split. The same out-of-fold predictions guide
model selection and summarize hybrid performance.
"""

from __future__ import annotations

import os
import sys
import json
import warnings

import numpy as np
import pandas as pd
import lightgbm as lgb
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import GroupKFold
from sklearn.metrics import mean_squared_error, mean_absolute_error, roc_auc_score, log_loss

warnings.simplefilter("ignore", category=FutureWarning)

PITCH_CSV = "austinTrackmanData.csv"
RUN_VALUE_COL = "xRV of Event (Count Ind)"
EVENT_SOURCE_COL = "PitchCall"
CSW_EVENTS = ["StrikeCalled", "StrikeSwinging"]

FEATURE_COLS = {
    "RelSpeed": "RelSpeed",
    "RelHeight": "RelHeight",
    "RelSide": "RelSide",
    "Extension": "Extension",
    "InducedVertBreak": "InducedVertBreak",
    "HorzBreak": "HorzBreak",
    "HorzApprAngle": "HorzApprAngle",
}

DELTA_FEATURES = ["HorzBreak", "InducedVertBreak", "RelSpeed",
                  "VertApprAngle", "HorzApprAngle"]

INTERACTION_PAIRS = [
    ("RelSpeed", "InducedVertBreak"),
    ("InducedVertBreak", "HorzBreak"),
    ("SpinRate", "InducedVertBreak"),
    ("RelSpeed", "VertApprAngle"),
]

VAA_COL = "VertApprAngle"
REL_HEIGHT_COL = "RelHeight"
PITCHER_HAND_COL = "PitcherThrows"
BATTER_HAND_COL = "BatterSide"
HAND_SIGNED_FEATURES = ["HorzBreak", "RelSide", "HorzApprAngle"]
PITCHER_ID_COL = "Pitcher"
PITCH_TYPE_COL = "CorrectedPitchType"

N_SPLITS = 5
RANDOM_STATE = 42
SCALE_MEAN = 100.0
SCALE_SD = 10.0
MIN_PITCHES_PER_GROUP = 50
MIN_PITCHES_PER_PITCHER = 200
TOP_N_PRINT = 10

OUT_DIR = "pitch_grade_output_separate_pitch_models"

# The first candidate uses Version 2 settings. The others vary tree size and regularization.
PARAM_CANDIDATES = [
    {"learning_rate": 0.01, "num_leaves": 63, "min_child_samples": 200,
     "subsample": 0.8, "colsample_bytree": 0.8, "reg_alpha": 0.0, "reg_lambda": 1.0},
    {"learning_rate": 0.03, "num_leaves": 31, "min_child_samples": 100,
     "subsample": 0.85, "colsample_bytree": 0.85, "reg_alpha": 0.0, "reg_lambda": 1.0},
    {"learning_rate": 0.03, "num_leaves": 31, "min_child_samples": 50,
     "subsample": 0.85, "colsample_bytree": 1.0, "reg_alpha": 0.1, "reg_lambda": 1.0},
    {"learning_rate": 0.05, "num_leaves": 15, "min_child_samples": 50,
     "subsample": 0.9, "colsample_bytree": 0.9, "reg_alpha": 0.1, "reg_lambda": 1.0},
    {"learning_rate": 0.03, "num_leaves": 63, "min_child_samples": 50,
     "subsample": 0.8, "colsample_bytree": 0.8, "reg_alpha": 0.0, "reg_lambda": 5.0},
    {"learning_rate": 0.03, "num_leaves": 31, "min_child_samples": 25,
     "subsample": 0.85, "colsample_bytree": 1.0, "reg_alpha": 0.1, "reg_lambda": 1.0},
    {"learning_rate": 0.02, "num_leaves": 15, "min_child_samples": 100,
     "subsample": 0.8, "colsample_bytree": 0.8, "reg_alpha": 0.0, "reg_lambda": 5.0},
    {"learning_rate": 0.03, "num_leaves": 63, "min_child_samples": 100,
     "subsample": 0.8, "colsample_bytree": 0.8, "reg_alpha": 1.0, "reg_lambda": 5.0},
]

COMMON_LGB_PARAMS = {
    "n_estimators": 3000,
    "subsample_freq": 1,
    "random_state": RANDOM_STATE,
    "n_jobs": -1,
    "verbose": -1,
}


def info(msg): print(f"[info] {msg}", flush=True)
def warn(msg): print(f"[WARN] {msg}", flush=True)
def fail(msg): print(f"[FATAL] {msg}", flush=True); sys.exit(1)


def hand_sign(series):
    s = series.astype(str).str.strip().str.lower()
    return np.where(s.isin(["right", "r"]), 1.0,
                    np.where(s.isin(["left", "l"]), -1.0, 0.0))


def safe_name(s):
    return "".join(c if c.isalnum() else "_" for c in str(s)).strip("_") or "unknown"


def full_params(candidate):
    p = dict(COMMON_LGB_PARAMS)
    p.update(candidate)
    return p


def height_adjusted_vaa(df):
    if VAA_COL not in df.columns or REL_HEIGHT_COL not in df.columns:
        return None
    v = pd.to_numeric(df[VAA_COL], errors="coerce")
    h = pd.to_numeric(df[REL_HEIGHT_COL], errors="coerce")
    mask = v.notna() & h.notna()
    if mask.sum() < 100:
        return None
    slope, intercept = np.polyfit(h[mask].values, v[mask].values, 1)
    resid = v - (slope * h + intercept)
    info(f"Height-adjusted VAA: slope={slope:.4f} intercept={intercept:.4f}")
    return resid


def load_and_prepare(target_col):
    """
    Build Version 2 features using pitches with a valid value for this target.
    """
    if not os.path.exists(PITCH_CSV):
        fail(f"Pitch CSV not found at '{PITCH_CSV}'.")
    info(f"Loading {PITCH_CSV} for {target_col} ...")
    df = pd.read_csv(PITCH_CSV, low_memory=False).copy()
    df["_row_id"] = np.arange(len(df), dtype=np.int64)  # Source row key for joining scores
    info(f"Loaded {len(df):,} rows, {df.shape[1] - 1} original columns.")

    if RUN_VALUE_COL not in df.columns:
        fail(f"RUN_VALUE_COL '{RUN_VALUE_COL}' not in CSV.")
    df["run_value"] = pd.to_numeric(df[RUN_VALUE_COL], errors="coerce")

    if EVENT_SOURCE_COL not in df.columns:
        fail(f"EVENT_SOURCE_COL '{EVENT_SOURCE_COL}' not in CSV.")

    # Keep missing and blank pitch calls out of the CSW target.
    ev = df[EVENT_SOURCE_COL].astype("string").str.strip()
    valid_csw = ev.notna() & ev.ne("")
    if not any(e in set(ev.dropna().unique()) for e in CSW_EVENTS):
        warn(f"None of CSW_EVENTS {CSW_EVENTS} found. Seen: {sorted(set(ev.dropna().unique()))[:15]}")
    df["csw"] = np.where(valid_csw, ev.isin(CSW_EVENTS).astype(int), np.nan)

    df = df.dropna(subset=[target_col]).reset_index(drop=True)
    info(f"{target_col}: {len(df):,} rows after target-specific filtering.")

    # Build Version 2 features from the rows available for this target.
    feature_names = []
    present = {f: c for f, c in FEATURE_COLS.items() if c in df.columns}
    for f in FEATURE_COLS:
        if f not in present:
            warn(f"Feature '{FEATURE_COLS[f]}' missing -- skipping.")
    for f, c in present.items():
        df[f] = pd.to_numeric(df[c], errors="coerce")
        feature_names.append(f)
    if not feature_names:
        fail("No feature columns found.")

    if PITCHER_HAND_COL in df.columns:
        # Orient horizontal measurements consistently across pitcher handedness.
        psign = hand_sign(df[PITCHER_HAND_COL])
        for f in HAND_SIGNED_FEATURES:
            if f in df.columns:
                df[f] = df[f] * psign
    else:
        warn(f"PITCHER_HAND_COL '{PITCHER_HAND_COL}' missing.")

    new_cols = {}
    # Use the residual from regressing vertical approach angle on release height.
    resid = height_adjusted_vaa(df)
    if resid is not None:
        new_cols["VertApprAngle_hadj"] = resid.values
        feature_names.append("VertApprAngle_hadj")

    has_type = PITCH_TYPE_COL in df.columns
    has_pitcher = PITCHER_ID_COL in df.columns
    # Measure each pitch against that pitcher's average for the same pitch type.
    for f in DELTA_FEATURES:
        if f not in df.columns:
            warn(f"Delta base feature '{f}' missing -- skipping its delta.")
            continue
        if has_type and has_pitcher:
            self_mean = df.groupby([PITCHER_ID_COL, PITCH_TYPE_COL])[f].transform("mean")
            new_cols[f"{f}_vs_self"] = (df[f] - self_mean).values
            feature_names.append(f"{f}_vs_self")
        else:
            warn(f"Cannot build '{f}_vs_self' (need pitcher and pitch-type columns).")

    for a, b in INTERACTION_PAIRS:
        if a in df.columns and b in df.columns:
            name = f"{a}_x_{b}"
            new_cols[name] = (df[a] * df[b]).values
            feature_names.append(name)
        else:
            warn(f"Interaction ({a}, {b}) skipped -- a base feature is missing.")

    if BATTER_HAND_COL in df.columns:
        new_cols["batter_is_rhh"] = (hand_sign(df[BATTER_HAND_COL]) > 0).astype(int)
        feature_names.append("batter_is_rhh")
    else:
        warn(f"BATTER_HAND_COL '{BATTER_HAND_COL}' missing.")

    if new_cols:
        df = pd.concat([df, pd.DataFrame(new_cols, index=df.index)], axis=1).copy()
    if "RelSpeed" in df.columns:
        df = df.dropna(subset=["RelSpeed"]).reset_index(drop=True)

    info(f"Final feature set ({len(feature_names)}): {feature_names}")
    if target_col == "csw":
        info(f"CSW rate among valid PitchCall rows: {df['csw'].mean():.3%}")
    return df, feature_names


# Shared out-of-fold splits for global and pitch-specific models
def assign_fold_ids(df, target_col):
    if PITCHER_ID_COL in df.columns:
        groups = df[PITCHER_ID_COL].astype(str).values
    else:
        warn(f"PITCHER_ID_COL '{PITCHER_ID_COL}' missing -- pseudo groups.")
        groups = (np.arange(len(df)) % (N_SPLITS * 50)).astype(str)

    n_splits = min(N_SPLITS, len(np.unique(groups)))
    if n_splits < 2:
        return None

    fold_id = np.full(len(df), -1, dtype=int)
    splitter = GroupKFold(n_splits=n_splits)
    for fold_num, (_, va) in enumerate(splitter.split(df, df[target_col], groups)):
        fold_id[va] = fold_num
    return fold_id


def subset_folds(fold_ids):
    folds = []
    for fold in sorted(np.unique(fold_ids)):
        va = np.flatnonzero(fold_ids == fold)
        tr = np.flatnonzero(fold_ids != fold)
        if len(tr) and len(va):
            folds.append((tr, va, int(fold)))
    return folds


def metric_summary(y, pred, is_clf):
    y = np.asarray(y)
    pred = np.asarray(pred, dtype=float)
    mask = pd.notna(y) & np.isfinite(pred)
    y, pred = y[mask], pred[mask]
    if len(y) == 0:
        return {}
    if is_clf:
        auc = roc_auc_score(y, pred) if len(np.unique(y)) > 1 else np.nan
        return {"auc": float(auc) if np.isfinite(auc) else np.nan,
                "log_loss": float(log_loss(y, pred, labels=[0, 1]))}
    return {"rmse": float(np.sqrt(mean_squared_error(y, pred))),
            "mae": float(mean_absolute_error(y, pred))}


def candidate_trainable(df, folds, target_col, candidate, is_clf):
    # Require usable training folds and both classes for CSW.
    if len(folds) < 2:
        return False
    if min(len(tr) for tr, _, _ in folds) < 2 * int(candidate["min_child_samples"]):
        return False
    if is_clf:
        y = df[target_col]
        if any(y.iloc[tr].nunique() < 2 for tr, _, _ in folds):
            return False
    return True


def tune_and_oof(df, feature_names, fold_ids, target_col, is_clf, label):
    """
    Rank candidates using grouped out-of-fold predictions.
    Minimize RMSE for run value, breaking ties with MAE.
    Maximize AUC for CSW, using log loss if AUC is tied or unavailable.
    """
    X = df[feature_names]
    y = df[target_col].astype(int if is_clf else float).reset_index(drop=True)
    folds = subset_folds(np.asarray(fold_ids))
    if len(folds) < 2:
        warn(f"{label}: fewer than two usable folds.")
        return None

    print(f"\n{'=' * 72}\nHyperparameter search: {label}\n{'=' * 72}")
    search_rows, outputs = [], []

    for candidate_num, candidate in enumerate(PARAM_CANDIDATES, start=1):
        if not candidate_trainable(df, folds, target_col, candidate, is_clf):
            search_rows.append({"candidate": candidate_num, "status": "skipped_untrainable", **candidate})
            continue

        oof = np.full(len(df), np.nan)
        best_iters, fold_rows = [], []
        failed = False

        for tr, va, fold_num in folds:
            Est = lgb.LGBMClassifier if is_clf else lgb.LGBMRegressor
            obj = "binary" if is_clf else "regression"
            eval_metric = "binary_logloss" if is_clf and y.iloc[va].nunique() < 2 else ("auc" if is_clf else "rmse")
            m = Est(objective=obj, **full_params(candidate))
            try:
                m.fit(X.iloc[tr], y.iloc[tr], eval_set=[(X.iloc[va], y.iloc[va])],
                      eval_metric=eval_metric,
                      callbacks=[lgb.early_stopping(150, verbose=False), lgb.log_evaluation(0)])
            except Exception as exc:
                warn(f"{label}: candidate {candidate_num}, fold {fold_num} failed: {exc}")
                failed = True
                break

            pred = m.predict_proba(X.iloc[va])[:, 1] if is_clf else m.predict(X.iloc[va])
            best_iter = int(m.best_iteration_ or COMMON_LGB_PARAMS["n_estimators"])
            oof[va] = pred
            best_iters.append(best_iter)
            fold_rows.append({"fold": fold_num, "best_iteration": best_iter,
                              **metric_summary(y.iloc[va], pred, is_clf)})

        if failed or not np.isfinite(oof).any():
            search_rows.append({"candidate": candidate_num, "status": "failed", **candidate})
            continue

        metrics = metric_summary(y, oof, is_clf)
        search_rows.append({"candidate": candidate_num, "status": "ok",
                            "median_best_iteration": int(np.median(best_iters)),
                            **candidate, **metrics})
        outputs.append({"candidate": candidate_num, "params": dict(candidate), "oof": oof,
                        "best_iters": best_iters, "fold_rows": fold_rows, "metrics": metrics})

        if is_clf:
            print(f"candidate {candidate_num}: AUC={metrics.get('auc', np.nan):.4f} | "
                  f"LogLoss={metrics.get('log_loss', np.nan):.4f} | median_iter={int(np.median(best_iters))}")
        else:
            print(f"candidate {candidate_num}: RMSE={metrics.get('rmse', np.nan):.6f} | "
                  f"MAE={metrics.get('mae', np.nan):.6f} | median_iter={int(np.median(best_iters))}")

    if not outputs:
        warn(f"{label}: no hyperparameter candidate could be trained.")
        return {"search_df": pd.DataFrame(search_rows), "best": None}

    if is_clf:
        with_auc = [x for x in outputs if np.isfinite(x["metrics"].get("auc", np.nan))]
        best = (max(with_auc, key=lambda x: (x["metrics"]["auc"], -x["metrics"]["log_loss"]))
                if with_auc else min(outputs, key=lambda x: x["metrics"]["log_loss"]))
    else:
        best = min(outputs, key=lambda x: (x["metrics"]["rmse"], x["metrics"]["mae"]))

    print(f"Selected candidate {best['candidate']} for {label}: {best['params']}")
    return {"search_df": pd.DataFrame(search_rows), "best": best}


def separate_beats_global(global_metrics, separate_metrics, is_clf):
    if is_clf:
        ga, sa = global_metrics.get("auc", np.nan), separate_metrics.get("auc", np.nan)
        if np.isfinite(ga) and np.isfinite(sa) and sa != ga:
            return sa > ga
        return separate_metrics.get("log_loss", np.inf) < global_metrics.get("log_loss", np.inf)
    gr, sr = global_metrics.get("rmse", np.inf), separate_metrics.get("rmse", np.inf)
    if sr != gr:
        return sr < gr
    return separate_metrics.get("mae", np.inf) < global_metrics.get("mae", np.inf)


def train_full(df, feature_names, target_col, is_clf, params, n_estimators):
    X = df[feature_names]
    y = df[target_col].astype(int if is_clf else float)
    Est = lgb.LGBMClassifier if is_clf else lgb.LGBMRegressor
    p = full_params(params)
    p["n_estimators"] = int(max(1, n_estimators))
    m = Est(objective="binary" if is_clf else "regression", **p)
    m.fit(X, y)
    return m


def predict_model(model, df, feature_names, is_clf):
    X = df[feature_names]
    return model.predict_proba(X)[:, 1] if is_clf else model.predict(X)


def scale_grade(pred, invert):
    # Standardize grades to a mean of 100 and a standard deviation of 10.
    v = -np.asarray(pred) if invert else np.asarray(pred)
    z = (v - v.mean()) / (v.std(ddof=0) + 1e-12)
    return SCALE_MEAN + SCALE_SD * z


def output_dir(scope, target_col):
    return (os.path.join(OUT_DIR, target_col) if scope == "GLOBAL"
            else os.path.join(OUT_DIR, "pitch_models", safe_name(scope), target_col))


def save_model_artifacts(model, feature_names, target_col, label, scope, search_df, fold_rows):
    sub = output_dir(scope, target_col)
    os.makedirs(sub, exist_ok=True)
    model.booster_.save_model(os.path.join(sub, f"lightgbm_{target_col}.txt"))
    search_df.to_csv(os.path.join(sub, f"hyperparameter_search_{target_col}.csv"), index=False)
    pd.DataFrame(fold_rows).to_csv(os.path.join(sub, f"cv_performance_{target_col}.csv"), index=False)

    imp = pd.Series(model.booster_.feature_importance(importance_type="gain"),
                    index=feature_names).sort_values()
    imp.to_csv(os.path.join(sub, f"feature_importance_{target_col}.csv"), header=["gain"])
    plt.figure(figsize=(9, max(3, 0.35 * len(imp))))
    imp.plot(kind="barh")
    plt.title(f"Feature importance (gain) -- {label}")
    plt.tight_layout()
    plt.savefig(os.path.join(sub, f"feature_importance_{target_col}.png"), dpi=130)
    plt.close()


def save_global_pitchtype_importance(model, df, feature_names, target_col, label):
    # Plot feature contributions by pitch type for the global model.
    X = df[feature_names]
    contribs = np.asarray(model.booster_.predict(X, pred_contrib=True))[:, :len(feature_names)]
    abs_df = pd.DataFrame(np.abs(contribs), columns=feature_names)
    abs_df["_pt"] = df[PITCH_TYPE_COL].values
    counts = abs_df["_pt"].value_counts()
    keep = counts[counts >= MIN_PITCHES_PER_GROUP].index.tolist()
    abs_df = abs_df[abs_df["_pt"].isin(keep)]
    if not keep:
        return
    mat = abs_df.groupby("_pt").mean().T
    mat = mat.loc[mat.mean(axis=1).sort_values(ascending=False).index]
    norm = mat / (mat.sum(axis=0) + 1e-12)
    sub = output_dir("GLOBAL", target_col)
    mat.to_csv(os.path.join(sub, f"pitchtype_importance_raw_{target_col}.csv"))
    norm.to_csv(os.path.join(sub, f"pitchtype_importance_share_{target_col}.csv"))
    fig, ax = plt.subplots(figsize=(1.3 * norm.shape[1] + 4, 0.4 * norm.shape[0] + 2))
    im = ax.imshow(norm.values, aspect="auto", cmap="viridis")
    ax.set_xticks(range(norm.shape[1])); ax.set_xticklabels(norm.columns, rotation=45, ha="right")
    ax.set_yticks(range(norm.shape[0])); ax.set_yticklabels(norm.index)
    ax.set_title(f"Feature importance share by pitch type -- {label}")
    fig.colorbar(im, ax=ax, label="share of |contribution| within pitch type")
    plt.tight_layout()
    plt.savefig(os.path.join(sub, f"pitchtype_importance_{target_col}.png"), dpi=130)
    plt.close()


# Global and pitch-specific model comparison
def run_target(df, feature_names, target_col, is_clf, invert):
    target_name = "CSW+" if is_clf else "Stuff+ (run value)"
    fold_ids = assign_fold_ids(df, target_col)
    if fold_ids is None:
        fail(f"{target_name}: not enough pitcher groups for grouped CV.")
    df = df.copy()
    df["_fold"] = fold_ids

    # Fit the global benchmark on all eligible pitches.
    global_tune = tune_and_oof(df, feature_names, fold_ids, target_col, is_clf,
                               label=f"GLOBAL {target_name}")
    if global_tune is None or global_tune["best"] is None:
        fail(f"Could not train GLOBAL {target_name}.")
    gb = global_tune["best"]
    global_model = train_full(df, feature_names, target_col, is_clf, gb["params"],
                              int(np.median(gb["best_iters"])))
    save_model_artifacts(global_model, feature_names, target_col, f"GLOBAL {target_name}",
                         "GLOBAL", global_tune["search_df"], gb["fold_rows"])
    save_global_pitchtype_importance(global_model, df, feature_names, target_col,
                                     f"GLOBAL {target_name}")

    global_oof = gb["oof"]
    global_full = predict_model(global_model, df, feature_names, is_clf)
    separate_oof = np.full(len(df), np.nan)
    hybrid_oof = global_oof.copy()
    hybrid_full = global_full.copy()
    strategy_col = np.full(len(df), "global", dtype=object)
    comparison_rows = []

    # Reuse the global fold assignments within each pitch type.
    for pitch_type in sorted(df[PITCH_TYPE_COL].dropna().unique(), key=lambda x: str(x)):
        mask = df[PITCH_TYPE_COL].eq(pitch_type).to_numpy()
        pt_df = df.loc[mask].copy().reset_index(drop=True)
        pt_folds = df.loc[mask, "_fold"].to_numpy()
        info(f"{target_name} / {pitch_type}: {len(pt_df):,} rows.")

        pt_tune = tune_and_oof(pt_df, feature_names, pt_folds, target_col, is_clf,
                               label=f"{pitch_type} {target_name}")
        if pt_tune is None or pt_tune["best"] is None:
            warn(f"{pitch_type} {target_name}: no reliable separate model; GLOBAL fallback.")
            comparison_rows.append({PITCH_TYPE_COL: pitch_type, "target": target_col,
                                    "n_rows": len(pt_df), "separate_available": False,
                                    "selected_strategy": "global_fallback"})
            strategy_col[mask] = "global_fallback"
            continue

        pb = pt_tune["best"]
        separate_oof[mask] = pb["oof"]
        y_pt = pt_df[target_col].to_numpy()
        gm = metric_summary(y_pt, global_oof[mask], is_clf)
        sm = metric_summary(y_pt, pb["oof"], is_clf)
        use_separate = separate_beats_global(gm, sm, is_clf)
        strategy = "separate" if use_separate else "global"

        row = {PITCH_TYPE_COL: pitch_type, "target": target_col, "n_rows": len(pt_df),
               "separate_available": True, "selected_strategy": strategy,
               "selected_candidate": pb["candidate"],
               "median_best_iteration": int(np.median(pb["best_iters"]))}
        row.update({f"global_{k}": v for k, v in gm.items()})
        row.update({f"separate_{k}": v for k, v in sm.items()})
        if is_clf:
            row["delta_auc_separate_minus_global"] = sm.get("auc", np.nan) - gm.get("auc", np.nan)
            row["delta_log_loss_separate_minus_global"] = sm.get("log_loss", np.nan) - gm.get("log_loss", np.nan)
        else:
            row["delta_rmse_separate_minus_global"] = sm.get("rmse", np.nan) - gm.get("rmse", np.nan)
            row["delta_mae_separate_minus_global"] = sm.get("mae", np.nan) - gm.get("mae", np.nan)
        comparison_rows.append(row)

        pt_model = train_full(pt_df, feature_names, target_col, is_clf, pb["params"],
                              int(np.median(pb["best_iters"])))
        save_model_artifacts(pt_model, feature_names, target_col, f"{pitch_type} {target_name}",
                             pitch_type, pt_tune["search_df"], pb["fold_rows"])

        # Use the pitch-specific model only if it wins on out-of-fold performance.
        if use_separate:
            hybrid_oof[mask] = pb["oof"]
            hybrid_full[mask] = predict_model(pt_model, pt_df, feature_names, is_clf)
            strategy_col[mask] = "separate"
        else:
            strategy_col[mask] = "global"

    comparison_df = pd.DataFrame(comparison_rows)
    comparison_df.to_csv(os.path.join(OUT_DIR, f"model_comparison_by_pitchtype_{target_col}.csv"), index=False)

    # Save held-out predictions for the model comparison.
    oof = df[["_row_id", PITCHER_ID_COL, PITCH_TYPE_COL, "_fold", target_col]].copy()
    oof["global_oof_pred"] = global_oof
    oof["separate_oof_pred"] = separate_oof
    oof["selected_strategy"] = strategy_col
    oof["hybrid_oof_pred"] = hybrid_oof
    oof.to_csv(os.path.join(OUT_DIR, f"oof_predictions_{target_col}.csv"), index=False)

    global_metrics = metric_summary(df[target_col], global_oof, is_clf)
    hybrid_metrics = metric_summary(df[target_col], hybrid_oof, is_clf)
    info(f"{target_name} GLOBAL OOF: {global_metrics}")
    info(f"{target_name} HYBRID OOF: {hybrid_metrics}")

    return {
        "df": df,
        "final_pred": hybrid_full,
        "final_grade": scale_grade(hybrid_full, invert),
        "global_oof_metrics": global_metrics,
        "hybrid_oof_metrics": hybrid_metrics,
        "global_best_params": gb["params"],
        "global_best_iteration": int(np.median(gb["best_iters"])),
    }


def weighted_mean(g, value_col, weight_col):
    valid = g[value_col].notna() & g[weight_col].gt(0)
    if not valid.any():
        return np.nan
    return float(np.average(g.loc[valid, value_col], weights=g.loc[valid, weight_col]))


def build_pitchtype_leaderboards(grp):
    bt_dir = os.path.join(OUT_DIR, "leaderboards_by_pitchtype")
    os.makedirs(bt_dir, exist_ok=True)
    combined_rows = []
    for pt, g in grp.groupby(PITCH_TYPE_COL):
        g_stuff = g.sort_values("stuff_plus", ascending=False).reset_index(drop=True)
        g_stuff.insert(0, "rank_stuff", np.arange(1, len(g_stuff) + 1))
        rank_map = {p: i + 1 for i, p in enumerate(g.sort_values("csw_plus", ascending=False)[PITCHER_ID_COL])}
        g_stuff["rank_csw"] = g_stuff[PITCHER_ID_COL].map(rank_map)
        g_stuff.to_csv(os.path.join(bt_dir, f"{safe_name(pt)}.csv"), index=False)
        combined_rows.append(g_stuff)
        print(f"\nTop {TOP_N_PRINT} '{pt}' by Stuff+:", flush=True)
        print(g_stuff.head(TOP_N_PRINT).to_string(index=False), flush=True)
        print(f"Top {TOP_N_PRINT} '{pt}' by CSW+:", flush=True)
        print(g.sort_values("csw_plus", ascending=False).head(TOP_N_PRINT).to_string(index=False), flush=True)
    if combined_rows:
        pd.concat(combined_rows, ignore_index=True).to_csv(
            os.path.join(OUT_DIR, "leaderboards_by_pitchtype_all.csv"), index=False)


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    print("=" * 78, flush=True)
    print(" Version 3: tuned global + pitch-specific hybrid", flush=True)
    print(" Version 2 feature architecture intentionally preserved", flush=True)
    print("=" * 78, flush=True)

    df_rv, rv_features = load_and_prepare("run_value")
    df_csw, csw_features = load_and_prepare("csw")

    rv = run_target(df_rv, rv_features, "run_value", is_clf=False, invert=True)
    csw = run_target(df_csw, csw_features, "csw", is_clf=True, invert=False)

    # Join both targets' scores by original CSV row.
    meta_cols = ["_row_id", PITCHER_ID_COL, PITCH_TYPE_COL, "run_value", "csw"]
    scored = pd.concat([rv["df"][meta_cols], csw["df"][meta_cols]], ignore_index=True)
    scored = scored.drop_duplicates("_row_id").set_index("_row_id")
    scored["stuff_plus"] = np.nan; scored["csw_plus"] = np.nan
    scored["rv_model_pred"] = np.nan; scored["csw_model_pred"] = np.nan

    rv_map = pd.DataFrame({"_row_id": rv["df"]["_row_id"], "stuff_plus": rv["final_grade"],
                           "rv_model_pred": rv["final_pred"]}).set_index("_row_id")
    csw_map = pd.DataFrame({"_row_id": csw["df"]["_row_id"], "csw_plus": csw["final_grade"],
                            "csw_model_pred": csw["final_pred"]}).set_index("_row_id")
    scored.update(rv_map); scored.update(csw_map); scored = scored.reset_index()
    scored.to_csv(os.path.join(OUT_DIR, "scored_pitches.csv"), index=False)

    # Apply the minimum sample size separately to Stuff+ and CSW+.
    grp = (scored.groupby([PITCHER_ID_COL, PITCH_TYPE_COL])
                 .agg(pitches=("_row_id", "size"),
                      rv_pitches=("stuff_plus", "count"),
                      csw_pitches=("csw_plus", "count"),
                      stuff_plus=("stuff_plus", "mean"),
                      csw_plus=("csw_plus", "mean")).reset_index())
    grp.loc[grp["rv_pitches"] < MIN_PITCHES_PER_GROUP, "stuff_plus"] = np.nan
    grp.loc[grp["csw_pitches"] < MIN_PITCHES_PER_GROUP, "csw_plus"] = np.nan
    grp = grp[grp["stuff_plus"].notna() | grp["csw_plus"].notna()].copy()
    grp["stuff_plus"] = grp["stuff_plus"].round(1); grp["csw_plus"] = grp["csw_plus"].round(1)
    grp.to_csv(os.path.join(OUT_DIR, "pitcher_pitch_grades.csv"), index=False)

    # Weight each pitch-type grade by the number of pitches scored for that target.
    lb = (grp.groupby(PITCHER_ID_COL)
             .apply(lambda g: pd.Series({
                 "pitches": int(g["pitches"].sum()),
                 "rv_pitches": int(g["rv_pitches"].sum()),
                 "csw_pitches": int(g["csw_pitches"].sum()),
                 "pitch_types": int(g[PITCH_TYPE_COL].nunique()),
                 "stuff_plus": weighted_mean(g, "stuff_plus", "rv_pitches"),
                 "csw_plus": weighted_mean(g, "csw_plus", "csw_pitches"),
             })).reset_index())
    lb = lb[lb["pitches"] >= MIN_PITCHES_PER_PITCHER].copy()
    lb["stuff_plus"] = lb["stuff_plus"].round(1); lb["csw_plus"] = lb["csw_plus"].round(1)
    lb = lb.sort_values("stuff_plus", ascending=False)
    lb.to_csv(os.path.join(OUT_DIR, "pitcher_leaderboard.csv"), index=False)

    print(f"\nTop 25 pitchers by hybrid Stuff+ (min {MIN_PITCHES_PER_PITCHER} pitches):", flush=True)
    print(lb.head(25).to_string(index=False), flush=True)
    print("\nTop 25 pitchers by hybrid CSW+:", flush=True)
    print(lb.sort_values("csw_plus", ascending=False).head(25).to_string(index=False), flush=True)
    build_pitchtype_leaderboards(grp)

    with open(os.path.join(OUT_DIR, "run_summary.json"), "w") as f:
        json.dump({
            "version": "3",
            "comparison_goal": "Version 2 features; tuned global vs tuned pitch-specific models",
            "target_filtering": "RV and CSW filtered independently",
            "missing_pitchcall": "missing PitchCall -> missing CSW label",
            "feature_engineering": "Version 2 feature definitions intentionally preserved",
            "modeling_strategy": "separate model replaces global only when same-row OOF performance is better",
            "rv_global_best_params": rv["global_best_params"],
            "rv_global_best_iteration": rv["global_best_iteration"],
            "rv_global_oof_metrics": rv["global_oof_metrics"],
            "rv_hybrid_oof_metrics": rv["hybrid_oof_metrics"],
            "csw_global_best_params": csw["global_best_params"],
            "csw_global_best_iteration": csw["global_best_iteration"],
            "csw_global_oof_metrics": csw["global_oof_metrics"],
            "csw_hybrid_oof_metrics": csw["hybrid_oof_metrics"],
        }, f, indent=2)

    print(f"\nDone. See '{OUT_DIR}'.", flush=True)
    print("Most important comparison files:", flush=True)
    print("  model_comparison_by_pitchtype_run_value.csv", flush=True)
    print("  model_comparison_by_pitchtype_csw.csv", flush=True)
    print("  oof_predictions_run_value.csv", flush=True)
    print("  oof_predictions_csw.csv", flush=True)
    print("  run_summary.json", flush=True)


if __name__ == "__main__":
    main()
