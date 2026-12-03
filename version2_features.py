"""Test feature subsets using the full pitch-physics candidate pool

Compare the baseline, all 35 candidates, and smaller ranked subsets
Use saved pitcher folds and existing Optuna settings for separate RV/CSW models
Rank features within training pitchers and evaluate on held-out development pitchers
Reserved test pitchers are never evaluated

Inputs: cleaned TrackMan CSV, saved splits, and saved Optuna parameters
Outputs: CSV/JSON reports, feature rankings, and figures, not pitcher grades
Use --plots-only to create figures from existing reports without training

Includes approach angles and flight measurements excluded by the no-location script
Direct plate-location columns and outcome measurements remain excluded from inputs
Self-relative inputs use each pitcher's full available batch of pitches
Historical full-data tuning means these remain development results
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import log_loss, mean_absolute_error, mean_squared_error, roc_auc_score
from sklearn.model_selection import GroupKFold

# Column names used to identify pitchers, pitch types, and the run-value target
PITCHER = "Pitcher"
TYPE = "CorrectedPitchType"
RV_SOURCE = "xRV of Event (Count Ind)"
# Keep random shuffles repeatable
SEED = 2026

# Exact frozen V4/V2 feature architecture for the control model
V4_BASE = [
    "RelSpeed", "RelHeight", "RelSide", "Extension",
    "InducedVertBreak", "HorzBreak", "HorzApprAngle",
]
V4_DELTAS = [
    "HorzBreak", "InducedVertBreak", "RelSpeed",
    "VertApprAngle", "HorzApprAngle",
]
V4_PAIRS = [
    ("RelSpeed", "InducedVertBreak"),
    ("InducedVertBreak", "HorzBreak"),
    ("SpinRate", "InducedVertBreak"),
    ("RelSpeed", "VertApprAngle"),
]

# Broad PRE-OUTCOME physics pool. Deliberately excludes PitchCall, PlayResult,
# ExitSpeed, hit trajectories, RunsScored, KorBB, and direct plate location
RAW_CANDIDATES = [
    # Velocity / flight timing
    "RelSpeed", "EffectiveVelo", "ZoneSpeed", "SpeedDrop", "ZoneTime",
    # Release geometry
    "RelHeight", "RelSide", "Extension", "VertRelAngle", "HorzRelAngle",
    # Movement
    "InducedVertBreak", "HorzBreak", "VertBreak", "pfxx", "pfxz",
    # Spin
    "SpinRate", "SpinAxis",
    # Approach
    "VertApprAngle", "HorzApprAngle",
    # Initial velocity / acceleration components
    "vx0", "vy0", "vz0", "ax0", "ay0", "az0",
]

# Try these subset sizes and cap them at the number of available features
TOP_K_DEFAULT = [5, 8, 10, 12, 15, 20]


# Save a dictionary or list as a readable JSON file
def dump(path: Path, value) -> None:
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


# Create a file fingerprint so the saved folds are used with the correct dataset
def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


# Convert measurements to numbers and mark invalid or infinite values as missing
def numeric(df: pd.DataFrame, cols: list[str]) -> None:
    for col in cols:
        df[col] = pd.to_numeric(df[col], errors="coerce").replace([np.inf, -np.inf], np.nan)


# Read the data and build targets and all allowed features
def prepare(path: Path) -> tuple[pd.DataFrame, list[str], list[str]]:
    df = pd.read_csv(path, low_memory=False)

    # Stop early if an input column needed by the experiment is missing
    required = set(
        RAW_CANDIDATES
        + V4_BASE + V4_DELTAS
        + ["SpinRate", PITCHER, TYPE, RV_SOURCE, "PitchCall", "PitcherThrows", "BatterSide"]
    )
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    for col in [PITCHER, TYPE]:
        if df[col].isna().any() or df[col].astype(str).str.strip().eq("").any():
            raise ValueError(f"{col} must be present on every row")

    df = df.copy()
    # Keep each pitch’s original row number for identification
    df["source_row"] = np.arange(len(df))
    if "PitchUID" not in df:
        df["PitchUID"] = df["source_row"].astype(str)

    numeric_cols = sorted(set(RAW_CANDIDATES + V4_BASE + V4_DELTAS + ["SpinRate"]))
    numeric(df, numeric_cols)

    # RV is the numeric run-value target
    df["run_value"] = pd.to_numeric(df[RV_SOURCE], errors="coerce").replace([np.inf, -np.inf], np.nan)
    # CSW is 1 for a called or swinging strike and missing when the call is unknown
    calls = df["PitchCall"].astype("string").str.strip()
    df["csw"] = np.where(
        calls.notna() & calls.ne(""),
        calls.isin(["StrikeCalled", "StrikeSwinging"]).astype(int),
        np.nan,
    )

    # Mirror horizontal pitch measurements so arm-side/glove-side meaning is consistent
    throws = df["PitcherThrows"].astype("string").str.strip().str.upper()
    if not throws.isin(["R", "L", "RIGHT", "LEFT"]).all():
        raise ValueError("Unknown or missing PitcherThrows")
    pitcher_sign = np.where(throws.isin(["L", "LEFT"]), -1.0, 1.0)
    for feature in ["HorzBreak", "RelSide", "HorzApprAngle", "HorzRelAngle", "pfxx", "x0", "vx0", "ax0"]:
        if feature in df.columns:
            df[feature] = pd.to_numeric(df[feature], errors="coerce") * pitcher_sign

    bats = df["BatterSide"].astype("string").str.strip().str.upper()
    if not bats.isin(["R", "L", "RIGHT", "LEFT"]).all():
        raise ValueError("Unknown or missing BatterSide")
    df["batter_is_rhh"] = bats.isin(["R", "RIGHT"]).astype(int)

    # Compare each pitch with the same pitcher’s average for that pitch type
    v4_features = V4_BASE.copy()
    for feature in V4_DELTAS:
        name = feature + "_vs_self"
        df[name] = df[feature] - df.groupby([PITCHER, TYPE])[feature].transform("mean")
        v4_features.append(name)

    # Build the original allowed interaction terms for the starting model
    for a, b in V4_PAIRS:
        name = a + "_x_" + b
        df[name] = df[a] * df[b]
        v4_features.append(name)

    v4_features += ["batter_is_rhh", "VertApprAngle_hadj"]

    # New physically interpretable candidates
    # Combine horizontal and vertical movement into its size and direction
    df["MovementMagnitude"] = np.sqrt(df["InducedVertBreak"] ** 2 + df["HorzBreak"] ** 2)
    df["MovementAngle"] = np.arctan2(df["InducedVertBreak"], df["HorzBreak"])
    # Encode spin direction with sine and cosine so 0 and 360 degrees stay close
    spin_rad = np.deg2rad(df["SpinAxis"])
    df["SpinAxisSin"] = np.sin(spin_rad)
    df["SpinAxisCos"] = np.cos(spin_rad)

    # Test the physical inputs together with movement summaries and self-relative differences
    self_features = [f + "_vs_self" for f in V4_DELTAS]
    candidate_features = [
        f for f in RAW_CANDIDATES if f != "SpinAxis"
    ] + [
        "SpinAxisSin", "SpinAxisCos", "MovementMagnitude", "MovementAngle",
        "batter_is_rhh", "VertApprAngle_hadj",
    ] + self_features

    # Remove duplicates while preserving order
    candidate_features = list(dict.fromkeys(candidate_features))

    # Match V4: pitches without release speed are outside the modeling universe
    df = df.dropna(subset=["RelSpeed"]).reset_index(drop=True)
    return df, v4_features, candidate_features


# Learn the angle adjustment using only the current training pitches
def vaa_fit(df: pd.DataFrame) -> list[float]:
    valid = df[["RelHeight", "VertApprAngle"]].dropna()
    if len(valid) < 2 or valid["RelHeight"].nunique() < 2:
        raise ValueError("Insufficient release-height variation to fit VAA adjustment")
    return np.polyfit(valid["RelHeight"], valid["VertApprAngle"], 1).tolist()


# Apply the training-derived angle adjustment and select the requested inputs
def matrix(df: pd.DataFrame, features: list[str], state: list[float]) -> pd.DataFrame:
    frame = df.copy()
    frame["VertApprAngle_hadj"] = frame["VertApprAngle"] - (
        state[0] * frame["RelHeight"] + state[1]
    )
    return frame[features]


# Reuse V4’s pitcher groups and verify they belong to this exact input file
def load_frozen_splits(df: pd.DataFrame, path: Path, fingerprint: str) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(
            f"Frozen V4 split manifest not found: {path}\n"
            "Run V4 first, then point --splits to its splits.json."
        )
    saved = json.loads(path.read_text())
    config = saved.get("config", {})
    if config.get("data_sha256") != fingerprint:
        raise ValueError("Frozen V4 splits were created from a different input dataset")
    mapping = pd.DataFrame(saved["pitchers"])
    required = {PITCHER, "split", "fold"}
    if not required.issubset(mapping.columns):
        raise ValueError(f"Split manifest is missing {sorted(required - set(mapping.columns))}")
    merged = df.merge(mapping[[PITCHER, "split", "fold"]], on=PITCHER, how="left", validate="many_to_one")
    if merged[["split", "fold"]].isna().any().any():
        raise ValueError("Some pitchers are missing from the frozen split manifest")
    return merged


# Calculate prediction errors for RV or ranking and probability scores for CSW
def score(y: pd.Series, pred: np.ndarray, target: str) -> dict[str, float | None]:
    if target == "csw":
        return {
            "auc": float(roc_auc_score(y, pred)) if y.nunique() > 1 else None,
            "log_loss": float(log_loss(y, pred, labels=[0, 1])),
        }
    return {
        "rmse": float(np.sqrt(mean_squared_error(y, pred))),
        "mae": float(mean_absolute_error(y, pred)),
    }


# Use lower RMSE for RV and higher AUC for CSW when ranking features
def primary_metric(y: pd.Series, pred: np.ndarray, target: str) -> float:
    if target == "csw":
        if y.nunique() < 2:
            return np.nan
        return float(roc_auc_score(y, pred))
    return float(np.sqrt(mean_squared_error(y, pred)))


# Return CSW probabilities or predicted run values
def predict(model, x: pd.DataFrame, target: str) -> np.ndarray:
    return model.predict_proba(x)[:, 1] if target == "csw" else model.predict(x)


# Choose a classifier for CSW and a regressor for RV
def model_class(target: str):
    return lgb.LGBMClassifier if target == "csw" else lgb.LGBMRegressor


# Train one model and stop adding trees when validation performance stalls
def fit_model(train, valid, features, target, params, patience):
    state = vaa_fit(train)
    cls = model_class(target)
    model = cls(**params)
    model.fit(
        matrix(train, features, state),
        train[target],
        eval_set=[(matrix(valid, features, state), valid[target])],
        eval_metric="auc" if target == "csw" else "rmse",
        callbacks=[lgb.early_stopping(patience, verbose=False)],
    )
    return model, state


# Rank inputs without using the pitchers held out for the outer comparison
def permutation_importance_inner(
    outer_train: pd.DataFrame,
    features: list[str],
    target: str,
    params: dict,
    inner_folds: int,
    repeats: int,
    patience: int,
    outer_fold: int,
) -> pd.DataFrame:
    """Rank features using only outer-training pitchers."""
    eligible = outer_train.dropna(subset=[target]).copy()
    pitchers = eligible[PITCHER].nunique()
    n_inner = min(inner_folds, pitchers)
    if n_inner < 2:
        raise ValueError("Need at least two pitchers for inner grouped CV")

    rows = []
    # Keep each pitcher entirely in either training or validation in these smaller folds
    splitter = GroupKFold(n_splits=n_inner)
    for inner_fold, (tr_idx, va_idx) in enumerate(splitter.split(eligible, groups=eligible[PITCHER])):
        tr = eligible.iloc[tr_idx]
        va = eligible.iloc[va_idx]
        if target == "csw" and (tr[target].nunique() < 2 or va[target].nunique() < 2):
            continue

        model, state = fit_model(tr, va, features, target, params, patience)
        x_val = matrix(va, features, state)
        base_pred = predict(model, x_val, target)
        # Measure performance before shuffling any inputs
        base = primary_metric(va[target], base_pred, target)

        # Shuffle one input at a time and repeat to reduce random variation
        for j, feature in enumerate(features):
            values = []
            for repeat in range(repeats):
                # Use a separate repeatable shuffle for each feature, fold, and repeat
                rng = np.random.default_rng(SEED + 100000 * outer_fold + 1000 * inner_fold + 31 * j + repeat)
                x_perm = x_val.copy()
                x_perm[feature] = rng.permutation(x_perm[feature].to_numpy())
                perm_pred = predict(model, x_perm, target)
                perm = primary_metric(va[target], perm_pred, target)
                # Positive always means "performance got worse when shuffled"
                importance = (base - perm) if target == "csw" else (perm - base)
                values.append(float(importance))
            rows.append({
                "outer_fold": outer_fold,
                "inner_fold": inner_fold,
                "feature": feature,
                "baseline_primary_metric": base,
                "mean_importance": float(np.mean(values)),
                "std_importance": float(np.std(values, ddof=0)),
            })
    return pd.DataFrame(rows)


# Train and score one chosen list of inputs on the held-out pitchers
def evaluate_feature_set(train, valid, features, target, params, patience) -> dict:
    model, state = fit_model(train, valid, features, target, params, patience)
    pred = predict(model, matrix(valid, features, state), target)
    return {
        "n": len(valid),
        "n_features": len(features),
        "best_iteration": int(model.best_iteration_ or params["n_estimators"]),
        **score(valid[target], pred, target),
    }


# Summarize the fold scores for one model or subset size
def pooled_summary(rows: pd.DataFrame, target: str) -> dict:
    # Report the average score and spread across folds rather than pooling pitch predictions
    metric_cols = ["auc", "log_loss"] if target == "csw" else ["rmse", "mae"]
    out = {"folds": int(rows["outer_fold"].nunique())}
    for metric in metric_cols:
        vals = rows[metric].dropna().astype(float)
        out[f"{metric}_mean"] = float(vals.mean())
        out[f"{metric}_sd"] = float(vals.std(ddof=0))
    return out


# Run all comparisons separately for RV and CSW
def run_target(dev, v4_features, candidates, target, params, args):
    # Keep only pitches with an outcome available for this target
    eligible = dev.dropna(subset=[target]).copy()
    if target == "csw" and eligible[target].nunique() < 2:
        raise ValueError("CSW development data contains only one class")

    baseline_rows = []
    all_rows = []
    importance_frames = []
    topk_rows = []
    selected_by_fold = {}

    # Hold out one saved pitcher group at a time for the main comparison
    for outer_fold in sorted(eligible["fold"].astype(int).unique()):
        train = eligible[eligible["fold"] != outer_fold]
        valid = eligible[eligible["fold"] == outer_fold]
        if train.empty or valid.empty:
            raise ValueError(f"Empty outer fold {outer_fold}")

        print(f"\n[{target}] OUTER FOLD {outer_fold}", flush=True)

        # 1) Score the reduced V4 starting model on this fold
        base_result = evaluate_feature_set(train, valid, v4_features, target, params, args.patience)
        baseline_rows.append({"outer_fold": outer_fold, "feature_set": "V4_baseline", **base_result})
        print(f"  V4 baseline: {base_result}", flush=True)

        # 2) Score a model using every allowed candidate feature
        all_result = evaluate_feature_set(train, valid, candidates, target, params, args.patience)
        all_rows.append({"outer_fold": outer_fold, "feature_set": "all_candidates", **all_result})
        print(f"  all candidates: {all_result}", flush=True)

        # 3) Rank features using smaller validation groups inside the training pitchers
        imp = permutation_importance_inner(
            train, candidates, target, params,
            args.inner_folds, args.permutation_repeats,
            args.patience, outer_fold,
        )
        importance_frames.append(imp)
        ranking = (
            imp.groupby("feature", as_index=False)["mean_importance"].mean()
            .sort_values(["mean_importance", "feature"], ascending=[False, True])
        )
        ranked_features = ranking["feature"].tolist()
        selected_by_fold[str(outer_fold)] = ranked_features

        print("  top inner-CV features:", ", ".join(ranked_features[:10]), flush=True)

        # 4) Check each subset on held-out pitchers and use that fold for early stopping
        for k in args.top_k:
            k_eff = min(k, len(ranked_features))
            selected = ranked_features[:k_eff]
            result = evaluate_feature_set(train, valid, selected, target, params, args.patience)
            topk_rows.append({
                "outer_fold": outer_fold,
                "k": k_eff,
                "features": "|".join(selected),
                **result,
            })
            print(f"  top-{k_eff}: {result}", flush=True)

    # Save detailed results after every outer fold for this target has finished
    baseline_df = pd.DataFrame(baseline_rows)
    all_df = pd.DataFrame(all_rows)
    importance_df = pd.concat(importance_frames, ignore_index=True)
    topk_df = pd.DataFrame(topk_rows)

    baseline_df.to_csv(args.output / f"v4_baseline_outer_metrics_{target}.csv", index=False)
    all_df.to_csv(args.output / f"all_candidates_outer_metrics_{target}.csv", index=False)
    importance_df.to_csv(args.output / f"nested_feature_importance_{target}.csv", index=False)
    topk_df.to_csv(args.output / f"top_k_outer_metrics_{target}.csv", index=False)

    # Average the feature rankings across inner folds for descriptive reporting
    imp_summary = (
        importance_df.groupby("feature")
        .agg(
            mean_importance=("mean_importance", "mean"),
            sd_importance=("mean_importance", "std"),
            min_importance=("mean_importance", "min"),
            max_importance=("mean_importance", "max"),
            n_inner_results=("mean_importance", "size"),
        )
        .reset_index()
        .sort_values(["mean_importance", "feature"], ascending=[False, True])
    )
    imp_summary["rank"] = np.arange(1, len(imp_summary) + 1)
    imp_summary.to_csv(args.output / f"nested_feature_importance_summary_{target}.csv", index=False)

    # Compare the average performance of each tested subset size
    summaries = []
    for k, group in topk_df.groupby("k"):
        summaries.append({"k": int(k), **pooled_summary(group, target)})
    topk_summary = pd.DataFrame(summaries).sort_values("k")
    topk_summary.to_csv(args.output / f"top_k_summary_{target}.csv", index=False)

    dump(args.output / f"rankings_by_outer_fold_{target}.json", selected_by_fold)

    return {
        "v4_baseline": pooled_summary(baseline_df, target),
        "all_candidates": pooled_summary(all_df, target),
        "top_k": topk_summary.to_dict("records"),
        "global_importance_ranking_for_description_only": imp_summary[["rank", "feature", "mean_importance"]].to_dict("records"),
    }


def save_figures(output: Path, target: str) -> None:
    """Build figures from saved reports without changing training or selection"""
    top = pd.read_csv(output / f"top_k_summary_{target}.csv").sort_values("k")
    baseline = pd.read_csv(output / f"v4_baseline_outer_metrics_{target}.csv")
    all_features = pd.read_csv(output / f"all_candidates_outer_metrics_{target}.csv")
    importance = pd.read_csv(output / f"nested_feature_importance_summary_{target}.csv")
    subsets = pd.read_csv(output / f"top_k_outer_metrics_{target}.csv")
    title = "RV" if target == "run_value" else "CSW"
    metrics = [("rmse", "RMSE", False), ("mae", "MAE", False)] if target == "run_value" else [
        ("auc", "AUC", True), ("log_loss", "Log loss", False)]
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax, (metric, label, higher) in zip(axes, metrics):
        values = top[f"{metric}_mean"]
        best = values.idxmax() if higher else values.idxmin()
        ax.errorbar(top.k, values, yerr=top[f"{metric}_sd"], fmt="o-",
                    capsize=4, color="#326aa8", label="Top-k mean ± fold SD")
        ax.axhline(baseline[metric].mean(), color="#777777", linestyle="--", label="V4 baseline mean")
        ax.axhline(all_features[metric].mean(), color="#c07728", linestyle=":", label="All candidates mean")
        ax.scatter([top.loc[best, "k"]], [values.loc[best]], color="#21834c", s=90, zorder=5)
        ax.text(.03, .96, f"Best top-{int(top.loc[best, 'k'])}: {values.loc[best]:.6f}",
                transform=ax.transAxes, va="top", fontsize=9)
        ax.set(title=f"{label} ({'higher' if higher else 'lower'} is better)",
               xlabel="Number of selected features", ylabel=label, xticks=top.k)
        ax.grid(alpha=.2)
        ax.legend(fontsize=8)
    fig.suptitle(f"{title}: feature-subset performance on development pitchers")
    fig.text(.5, .015, "Features may differ by fold • SD describes fold variation, not a confidence interval", ha="center", fontsize=9)
    fig.tight_layout(rect=(0, .045, 1, .94))
    fig.savefig(output / f"subset_performance_{target}.png", dpi=180)
    plt.close(fig)

    ranked = importance.sort_values("mean_importance", ascending=False).head(20).iloc[::-1]
    fig, ax = plt.subplots(figsize=(11, 8))
    ax.barh(ranked.feature, ranked.mean_importance, color="#326aa8")
    ax.axvline(0, color="#777777", linewidth=.8)
    ax.set(title=f"{title}: top features by mean permutation importance",
           xlabel="Increase in RMSE when shuffled" if target == "run_value" else "Decrease in AUC when shuffled")
    ax.grid(axis="x", alpha=.2)
    fig.text(.5, .015, "Averaged across inner folds • Correlated features affect rankings • Not causal effects", ha="center", fontsize=9)
    fig.tight_layout(rect=(0, .04, 1, 1))
    fig.savefig(output / f"feature_importance_{target}.png", dpi=180)
    plt.close(fig)

    # Show how consistently features enter the winning primary-metric subset
    primary, _, higher = metrics[0]
    best_index = top[f"{primary}_mean"].idxmax() if higher else top[f"{primary}_mean"].idxmin()
    k = int(top.loc[best_index, "k"])
    selected = subsets[subsets.k == k]
    folds = sorted(selected.outer_fold.unique())
    present = {int(row.outer_fold): set(row.features.split("|")) for row in selected.itertuples()}
    features = sorted(set.union(*present.values()), key=lambda f: (-sum(f in v for v in present.values()), f))
    grid = np.array([[int(f in present[int(fold)]) for fold in folds] for f in features])
    fig, ax = plt.subplots(figsize=(8, max(5, len(features) * .28)))
    ax.imshow(grid, cmap="Blues", vmin=0, vmax=1, aspect="auto")
    ax.set(xticks=range(len(folds)), xticklabels=[f"Fold {f}" for f in folds],
           yticks=range(len(features)), yticklabels=features,
           title=f"{title}: selected features in top-{k} models")
    for i, row in enumerate(grid):
        for j, value in enumerate(row):
            ax.text(j, i, "✓" if value else "–", ha="center", va="center", color="white" if value else "#555555")
    fig.tight_layout()
    fig.savefig(output / f"feature_selection_stability_{target}.png", dpi=180)
    plt.close(fig)
    print(f"Saved three {title} figures to {output}", flush=True)


# Read run options and carry out the experiment
def main():
    # Command-line options control input paths, runtime, and subset sizes
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("Trackman_Database_CLEANED_FINAL.csv"))
    parser.add_argument("--output", type=Path, default=Path("pitch_grade_output_feature_selection"))
    parser.add_argument("--splits", type=Path, default=Path("pitch_grade_output_v4/splits.json"))
    parser.add_argument("--params-dir", type=Path, default=Path("pitch_grade_output_v2_optuna"))
    parser.add_argument("--inner-folds", type=int, default=3)
    parser.add_argument("--permutation-repeats", type=int, default=3)
    parser.add_argument("--patience", type=int, default=150)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--top-k", type=int, nargs="+", default=TOP_K_DEFAULT)
    parser.add_argument("--max-estimators", type=int, help="Smoke-test tree ceiling; use a separate output directory")
    parser.add_argument("--plots-only", action="store_true", help="Generate figures from existing output CSVs without training")
    args = parser.parse_args()
    if args.plots_only:
        for target in ["run_value", "csw"]:
            save_figures(args.output, target)
        return

    if args.inner_folds < 2 or args.permutation_repeats < 1 or args.patience < 1:
        parser.error("Require inner-folds >= 2, permutation-repeats >= 1, patience >= 1")
    if not args.top_k or any(k < 1 for k in args.top_k):
        parser.error("All top-k values must be positive")

    args.output.mkdir(parents=True, exist_ok=True)
    fingerprint = digest(args.input)
    df, v4_features, candidates = prepare(args.input)
    df = load_frozen_splits(df, args.splits, fingerprint)

    # Leave reserved test pitchers out of every model evaluation
    dev = df[df["split"] == "development"].copy()
    n_test = df.loc[df["split"] == "test", PITCHER].nunique()
    print(f"Development pitchers: {dev[PITCHER].nunique()} | Reserved test pitchers still locked: {n_test}", flush=True)

    # Reuse saved Optuna winners instead of running another parameter search
    parameters = {}
    for target in ["run_value", "csw"]:
        path = args.params_dir / target / f"best_params_{target}.json"
        parameters[target] = json.loads(path.read_text())["best_params"]
        parameters[target].update(n_jobs=args.threads, deterministic=True, force_col_wise=True, verbosity=-1)
        if args.max_estimators is not None:
            parameters[target]["n_estimators"] = args.max_estimators

    # Record which features were tested and which were deliberately excluded
    dump(args.output / "feature_sets.json", {
        "v4_baseline_features": v4_features,
        "candidate_features": candidates,
        "excluded_by_design": [
            "PitchCall", "KorBB", "PlayResult", "TaggedHitType", "RunsScored",
            "ExitSpeed", "Angle", "Direction", "HitSpinRate", "ContactPosition*",
            "HitTrajectory*", "PlateLocHeight", "PlateLocSide",
            "Pitcher/PitcherId", "Batter/BatterId", "team IDs", "game IDs/dates",
        ],
        "note": "Plate location is intentionally reserved for the later location-adjusted-angle / Location+ experiment.",
    })

    # Run RV first and CSW second without generating final pitcher grades
    results = {}
    for target in ["run_value", "csw"]:
        results[target] = run_target(dev, v4_features, candidates, target, parameters[target], args)

    # Save the combined results only after both targets finish
    dump(args.output / "run_summary.json", results)
    for target in results:
        save_figures(args.output, target)
    print("\nDONE. Final reserved test pitchers were never evaluated.", flush=True)
    print(json.dumps(results, indent=2), flush=True)


# Run the experiment only when this file is launched directly
if __name__ == "__main__":
    main()
