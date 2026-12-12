from __future__ import annotations

import ast
import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold, KFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler




RES_ORDER = ["32x32", "16x16", "8x8", "4x4", "2x2", "1x1", "other"]


def parse_shape(text: Any) -> tuple[int, ...] | None:
    if not isinstance(text, str) or not text.strip():
        return None
    try:
        val = ast.literal_eval(text)
        if isinstance(val, tuple):
            return tuple(int(x) for x in val)
    except Exception:
        return None
    return None


def res_label(shape: tuple[int, ...] | None) -> str:
    if shape is None or len(shape) < 4:
        return "other"
    h, w = int(shape[-2]), int(shape[-1])
    label = f"{h}x{w}"
    return label if label in RES_ORDER else "other"


def safe_spearman(x: pd.Series, y: pd.Series) -> tuple[float, float, int]:
    vals = pd.DataFrame({"x": pd.to_numeric(x, errors="coerce"), "y": pd.to_numeric(y, errors="coerce")}).dropna()
    if len(vals) < 10 or vals["x"].nunique() < 3:
        return np.nan, np.nan, len(vals)
    out = stats.spearmanr(vals["x"], vals["y"])
    return float(out.statistic), float(out.pvalue), len(vals)


def build_resolution_features(net: pd.DataFrame, layers: pd.DataFrame) -> pd.DataFrame:
    conv = layers[layers["type"] == "Conv2d"].copy()
    conv["out_tuple"] = conv["out_shape"].map(parse_shape)
    conv["resolution"] = conv["out_tuple"].map(res_label)
    conv["is_1x1"] = pd.to_numeric(conv.get("is_1x1"), errors="coerce").fillna(0).astype(int)
    conv["out_channels"] = pd.to_numeric(conv.get("out_channels"), errors="coerce")
    conv["params"] = pd.to_numeric(conv["params"], errors="coerce").fillna(0)
    conv["macs"] = pd.to_numeric(conv["macs"], errors="coerce").fillna(0)
    conv["primary"] = conv["is_1x1"] == 0

    rows: list[dict[str, Any]] = []
    for (cycle, bid), sub_all in conv.groupby(["cycle", "bid"]):
        sub_primary = sub_all[sub_all["primary"]].copy()
        rec: dict[str, Any] = {"cycle": cycle, "bid": bid}
        for prefix, sub in [("all", sub_all), ("primary", sub_primary)]:
            total_params = float(sub["params"].sum())
            total_macs = float(sub["macs"].sum())
            total_layers = int(len(sub))
            for res in RES_ORDER:
                r = sub[sub["resolution"] == res]
                rec[f"{prefix}_{res}_layers"] = int(len(r))
                rec[f"{prefix}_{res}_params"] = float(r["params"].sum())
                rec[f"{prefix}_{res}_macs"] = float(r["macs"].sum())
                rec[f"{prefix}_{res}_param_share"] = float(r["params"].sum() / total_params) if total_params else np.nan
                rec[f"{prefix}_{res}_mac_share"] = float(r["macs"].sum() / total_macs) if total_macs else np.nan
                rec[f"{prefix}_{res}_layer_share"] = float(len(r) / total_layers) if total_layers else np.nan
                rec[f"{prefix}_{res}_mean_channels"] = float(r["out_channels"].mean()) if len(r) else np.nan
                rec[f"{prefix}_{res}_max_channels"] = float(r["out_channels"].max()) if len(r) else np.nan
            rec[f"{prefix}_lowres_param_share"] = sum(rec.get(f"{prefix}_{res}_param_share", 0) for res in ["8x8", "4x4", "2x2", "1x1"] if not pd.isna(rec.get(f"{prefix}_{res}_param_share", np.nan)))
            rec[f"{prefix}_lowres_mac_share"] = sum(rec.get(f"{prefix}_{res}_mac_share", 0) for res in ["8x8", "4x4", "2x2", "1x1"] if not pd.isna(rec.get(f"{prefix}_{res}_mac_share", np.nan)))
            rec[f"{prefix}_hires_param_share"] = rec.get(f"{prefix}_32x32_param_share", np.nan)
            rec[f"{prefix}_hires_mac_share"] = rec.get(f"{prefix}_32x32_mac_share", np.nan)
        rows.append(rec)
    res = pd.DataFrame(rows)
    out = net.merge(res, on=["cycle", "bid"], how="left")
    return out


def resolution_summaries(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    ok = df[(df["strict_cifar100"] == True) & (df["dynamic_ok"] == True)].copy()
    ok["acc"] = pd.to_numeric(ok["acc"], errors="coerce")
    top_thr = ok["acc"].quantile(0.9)
    bot_thr = ok["acc"].quantile(0.1)
    groups = {
        "all": ok,
        "top_decile": ok[ok["acc"] >= top_thr],
        "bottom_decile": ok[ok["acc"] <= bot_thr],
        "efficient_high_acc": ok[ok["acc"] >= 0.25].sort_values("accuracy_per_mparam", ascending=False).head(20),
    }
    rows = []
    for group, sub in groups.items():
        row: dict[str, Any] = {"group": group, "n": len(sub), "mean_acc": float(sub["acc"].mean())}
        for res in RES_ORDER:
            for prefix in ["all", "primary"]:
                for metric in ["param_share", "mac_share", "mean_channels", "layers"]:
                    col = f"{prefix}_{res}_{metric}"
                    row[f"{col}_mean"] = float(pd.to_numeric(sub.get(col), errors="coerce").mean()) if col in sub else np.nan
        rows.append(row)
    summary = pd.DataFrame(rows)

    corr_rows = []
    for prefix in ["all", "primary"]:
        for res in RES_ORDER:
            for metric in ["param_share", "mac_share", "mean_channels", "layers"]:
                col = f"{prefix}_{res}_{metric}"
                if col in ok:
                    rho, p, n = safe_spearman(ok[col], ok["acc"])
                    corr_rows.append({"feature": col, "resolution": res, "prefix": prefix, "metric": metric, "n": n, "spearman_rho": rho, "p": p})
        for col in [f"{prefix}_lowres_param_share", f"{prefix}_lowres_mac_share", f"{prefix}_hires_param_share", f"{prefix}_hires_mac_share"]:
            if col in ok:
                rho, p, n = safe_spearman(ok[col], ok["acc"])
                corr_rows.append({"feature": col, "resolution": "aggregate", "prefix": prefix, "metric": col.replace(f"{prefix}_", ""), "n": n, "spearman_rho": rho, "p": p})
    return summary, pd.DataFrame(corr_rows).sort_values("spearman_rho", ascending=False)


def matched_budget_analysis(df: pd.DataFrame) -> pd.DataFrame:
    ok = df[(df["strict_cifar100"] == True) & (df["dynamic_ok"] == True)].copy()
    ok["acc"] = pd.to_numeric(ok["acc"], errors="coerce")
    ok["param_bin"] = pd.qcut(ok["total_params"], 4, labels=["Q1 small", "Q2", "Q3", "Q4 large"])
    ok["mac_bin"] = pd.qcut(ok["total_macs"], 4, labels=["Q1 low", "Q2", "Q3", "Q4 high"])
    metrics = [
        "primary_lowres_param_share",
        "all_lowres_param_share",
        "primary_8x8_param_share",
        "primary_16x16_mean_channels",
        "primary_8x8_mean_channels",
        "all_middle_over_early",
        "all_late_over_early",
    ]
    rows = []
    for bin_col in ["param_bin", "mac_bin"]:
        for metric in metrics:
            if metric not in ok:
                continue
            for bin_name, sub in ok.groupby(bin_col, observed=True):
                vals = pd.to_numeric(sub[metric], errors="coerce")
                sub = sub.assign(_metric=vals).dropna(subset=["_metric", "acc"])
                if len(sub) < 20 or sub["_metric"].nunique() < 3:
                    continue
                med = sub["_metric"].median()
                high = sub[sub["_metric"] >= med]
                low = sub[sub["_metric"] < med]
                if len(high) < 5 or len(low) < 5:
                    continue
                t = stats.ttest_ind(high["acc"], low["acc"], equal_var=False, alternative="greater")
                rows.append({
                    "bin_type": bin_col,
                    "bin": str(bin_name),
                    "feature": metric,
                    "threshold_median": float(med),
                    "n_high": len(high),
                    "n_low": len(low),
                    "high_mean_acc": float(high["acc"].mean()),
                    "low_mean_acc": float(low["acc"].mean()),
                    "delta": float(high["acc"].mean() - low["acc"].mean()),
                    "welch_p_greater": float(t.pvalue),
                })
    return pd.DataFrame(rows).sort_values(["feature", "bin_type", "bin"])


def predictive_model(df: pd.DataFrame, *, importance_scores=True) -> tuple[dict[str, Any], pd.DataFrame, pd.DataFrame]:
    ok = df[(df["strict_cifar100"] == True) & (df["dynamic_ok"] == True)].copy()
    ok["acc"] = pd.to_numeric(ok["acc"], errors="coerce")
    ok["log_params"] = np.log10(pd.to_numeric(ok["total_params"], errors="coerce"))
    ok["log_macs"] = np.log10(pd.to_numeric(ok["total_macs"], errors="coerce"))
    feature_cols = [
        "log_params", "log_macs", "all_depth", "primary_depth", "downsample_depth",
        "conv_param_frac", "linear_param_frac", "all_max", "all_mean", "all_std",
        "all_early_mean", "all_middle_mean", "all_late_mean", "all_middle_over_early", "all_late_over_early",
        "primary_middle_over_early", "primary_late_over_early", "all_nonpow2_frac", "primary_nonpow2_frac",
        "all_unique_widths", "primary_unique_widths", "primary_lowres_param_share", "all_lowres_param_share",
        "primary_hires_param_share", "all_hires_param_share", "primary_16x16_mean_channels", "primary_8x8_mean_channels",
        "primary_32x32_mean_channels", "primary_16x16_param_share", "primary_8x8_param_share", "primary_32x32_param_share",
        "middle_over_early_conv_params", "late_over_early_conv_params", "middle_over_early_conv_macs", "late_over_early_conv_macs",
    ]
    cat_cols = ["all_profile_type", "primary_profile_type"]
    feature_cols = [c for c in feature_cols if c in ok.columns]
    cat_cols = [c for c in cat_cols if c in ok.columns]
    work = ok.dropna(subset=["acc"]).copy()
    X = work[feature_cols + cat_cols]
    y = work["acc"].to_numpy()
    groups = work["cycle_idx"].to_numpy()

    pre = ColumnTransformer([
        ("num", Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())]), feature_cols),
        ("cat", Pipeline([("impute", SimpleImputer(strategy="most_frequent")), ("onehot", OneHotEncoder(handle_unknown="ignore"))]), cat_cols),
    ])

    ridge = Pipeline([("pre", pre), ("model", Ridge(alpha=10.0))])
    forest = Pipeline([("pre", pre), ("model", RandomForestRegressor(n_estimators=600, min_samples_leaf=6, random_state=17, n_jobs=-1))])

    cv_random = KFold(n_splits=5, shuffle=True, random_state=17)
    cv_group = GroupKFold(n_splits=min(8, len(np.unique(groups))))
    rows = []
    predictions = []
    for model_name, model in [("ridge", ridge), ("random_forest", forest)]:
        for cv_name, cv in [("random_5fold", cv_random), ("leave_cycle_group", cv_group)]:
            if cv_name == "leave_cycle_group":
                pred = cross_val_predict(model, X, y, cv=cv, groups=groups)
            else:
                pred = cross_val_predict(model, X, y, cv=cv)
            pear = stats.pearsonr(y, pred)
            spear = stats.spearmanr(y, pred)
            rows.append({
                "model": model_name,
                "cv": cv_name,
                "n": len(y),
                "r2": float(r2_score(y, pred)),
                "rmse": float(mean_squared_error(y, pred) ** 0.5),
                "mae": float(mean_absolute_error(y, pred)),
                "pearson_r": float(pear.statistic),
                "pearson_p": float(pear.pvalue),
                "spearman_rho": float(spear.statistic),
                "spearman_p": float(spear.pvalue),
            })
            if model_name == "random_forest" and cv_name == "random_5fold":
                predictions = [{"cycle": c, "bid": b, "acc": float(a), "pred_acc": float(p)} for c, b, a, p in zip(work["cycle"], work["bid"], y, pred)]

    importances = pd.DataFrame()
    if importance_scores:
        forest.fit(X, y)
        perm = permutation_importance(forest, X, y, scoring="r2", n_repeats=20, random_state=17, n_jobs=-1)
        importances = pd.DataFrame({
            "feature": feature_cols + cat_cols,
            "importance_mean": perm.importances_mean,
            "importance_std": perm.importances_std,
        }).sort_values("importance_mean", ascending=False)
    summary = {
        "features_numeric": feature_cols,
        "features_categorical": cat_cols,
        "metrics": rows,
        "best_random_forest_random_5fold": next(r for r in rows if r["model"] == "random_forest" and r["cv"] == "random_5fold"),
        "best_random_forest_leave_cycle": next(r for r in rows if r["model"] == "random_forest" and r["cv"] == "leave_cycle_group"),
    }
    return summary, importances, pd.DataFrame(predictions)
