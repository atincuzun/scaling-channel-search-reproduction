from __future__ import annotations

import ast
import json
import math
import re
import warnings
from collections import Counter
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler





CHANNEL_FEATURES = [
    "primary_lowres_param_share",
    "primary_8x8_param_share",
    "primary_4x4_param_share",
    "all_middle_over_early",
    "primary_middle_over_early",
    "primary_late_over_early",
    "all_nonpow2_frac",
    "primary_nonpow2_frac",
]

SIZE_CONTROLS = [
    "cycle_idx",
    "log_total_params",
    "log_total_macs",
    "primary_depth",
]

NONCHANNEL_ARCH_CONTROLS = [
    "conv_count",
    "downsample_conv_count",
    "linear_count",
    "bn_count",
    "relu_count",
    "pool_count",
    "has_adaptive_pool",
    "has_downsample_1x1",
    "max_kernel_area",
    "stride2_conv_count",
    "pool_out_area_max",
    "linear_out_features_max",
    "conv_param_frac",
    "linear_param_frac",
    "bn_param_frac",
]

TRAIN_CODE_CONTROLS = [
    "code_optimizer_sgd",
    "code_optimizer_adam",
    "code_loss_cross_entropy",
    "code_uses_nesterov",
    "code_uses_weight_decay",
    "code_uses_dropout",
    "code_uses_scheduler",
    "code_clip_grad",
    "code_clip_norm",
    "code_supported_hparams_count",
]

EVAL_CONTROLS = [
    "eval_batch",
    "eval_lr",
    "eval_momentum",
    "eval_weight_decay_reported",
    "eval_weight_decay_filled",
    "eval_epoch",
    "eval_config_outlier",
]

POST_TRAINING_DIAGNOSTICS = [
    "eval_train_loss",
    "eval_train_accuracy",
    "eval_test_loss",
    "eval_gradient_norm",
    "eval_samples_per_second",
]


def read_json(path: Path) -> Any | None:
    try:
        with path.open("r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None


def safe_float(value: Any) -> float:
    try:
        if pd.isna(value):
            return float("nan")
    except Exception:
        pass
    try:
        return float(value)
    except Exception:
        return float("nan")


def safe_int(value: Any) -> int | None:
    try:
        if pd.isna(value):
            return None
    except Exception:
        pass
    try:
        return int(value)
    except Exception:
        return None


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


def value_key(value: Any) -> str:
    if isinstance(value, float):
        if math.isnan(value):
            return "<missing>"
        return f"{value:.12g}"
    if value is None:
        return "<missing>"
    return str(value)


def modal_key(values: pd.Series) -> str:
    counts = Counter(value_key(v) for v in values)
    if not counts:
        return "<missing>"
    return counts.most_common(1)[0][0]


def code_text(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8", errors="replace")
    except Exception:
        return ""


def parse_hp_txt(path: Path) -> dict[str, Any]:
    hp = read_json(path)
    return hp if isinstance(hp, dict) else {}


def first_epoch_record(path: Path) -> dict[str, Any]:
    data = read_json(path)
    if isinstance(data, list) and data and isinstance(data[0], dict):
        return data[0]
    if isinstance(data, dict):
        return data
    return {}


def eval_record(candidate_path: Path) -> dict[str, Any]:
    info = read_json(candidate_path / "eval_info.json")
    one = first_epoch_record(candidate_path / "1.json")
    hp = parse_hp_txt(candidate_path / "proposal.json")

    eval_args = info.get("eval_args", {}) if isinstance(info, dict) else {}
    eval_prm = eval_args.get("prm", {}) if isinstance(eval_args, dict) else {}
    cli_args = info.get("cli_args", {}) if isinstance(info, dict) else {}

    out: dict[str, Any] = {}
    for source_name, source in [("eval", eval_prm), ("one", one), ("hp", hp), ("cli", cli_args)]:
        if not isinstance(source, dict):
            continue
        for key, value in source.items():
            out[f"{source_name}_{key}"] = value

    if isinstance(eval_args, dict):
        out["eval_dataset"] = eval_args.get("dataset")
        out["eval_metric"] = eval_args.get("metric")
        out["eval_task"] = eval_args.get("task")
    return out


def literal_number_after(pattern: str, text: str) -> float:
    match = re.search(pattern, text, flags=re.IGNORECASE | re.DOTALL)
    if not match:
        return float("nan")
    try:
        node = ast.literal_eval(match.group(1).strip())
        return float(node)
    except Exception:
        try:
            return float(match.group(1))
        except Exception:
            return float("nan")


def static_code_features(candidate_path: Path) -> dict[str, Any]:
    text = code_text(candidate_path / "new_nn.py")
    lower = text.lower()

    supported_count = float("nan")
    match = re.search(r"def\s+supported_hyperparameters\s*\([^)]*\)\s*:\s*return\s+([^\n]+)", text)
    if match:
        try:
            value = ast.literal_eval(match.group(1).strip())
            if isinstance(value, (set, list, tuple)):
                supported_count = len(value)
        except Exception:
            supported_count = float("nan")

    clip_norm = literal_number_after(r"clip_grad_norm_\s*\([^,]+,\s*([^,)]+)", text)
    weight_decay = literal_number_after(r"weight_decay\s*=\s*([^,)\n]+)", text)

    return {
        "code_optimizer_sgd": int("optim.sgd" in lower or "torch.optim.sgd" in lower),
        "code_optimizer_adam": int("optim.adam" in lower or "torch.optim.adam" in lower or "adamw" in lower),
        "code_loss_cross_entropy": int("crossentropyloss" in lower),
        "code_uses_nesterov": int("nesterov" in lower),
        "code_uses_weight_decay": int("weight_decay" in lower),
        "code_weight_decay_value": weight_decay,
        "code_uses_dropout": int("dropout" in lower),
        "code_uses_scheduler": int("scheduler" in lower or "lr_scheduler" in lower),
        "code_clip_grad": int("clip_grad_norm_" in lower),
        "code_clip_norm": clip_norm,
        "code_supported_hparams_count": supported_count,
        "code_has_train_setup": int(re.search(r"def\s+train_setup\s*\(", text) is not None),
        "code_has_learn": int(re.search(r"def\s+learn\s*\(", text) is not None),
        "code_calls_train_setup_in_init": int("self.train_setup" in text),
    }


def layer_aggregates(layers: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    layers = layers.copy()
    for col in ["params", "macs", "kernel_h", "kernel_w", "stride_h", "stride_w", "groups", "is_1x1", "in_features", "out_features"]:
        if col in layers:
            layers[col] = pd.to_numeric(layers[col], errors="coerce")

    for (cycle, bid), sub in layers.groupby(["cycle", "bid"]):
        conv = sub[sub["type"] == "Conv2d"].copy()
        pools = sub[sub["type"].isin(["AdaptiveAvgPool2d", "AvgPool2d", "MaxPool2d"])].copy()
        linear = sub[sub["type"] == "Linear"].copy()

        pool_areas = []
        for text in pools.get("out_shape", pd.Series([], dtype=object)):
            shape = parse_shape(text)
            if shape is not None and len(shape) >= 4:
                pool_areas.append(float(shape[-2] * shape[-1]))

        kernel_areas = conv["kernel_h"].fillna(0) * conv["kernel_w"].fillna(0) if len(conv) else pd.Series([], dtype=float)
        rows.append({
            "cycle": cycle,
            "bid": bid,
            "stride2_conv_count": int(((conv["stride_h"].fillna(1) > 1) | (conv["stride_w"].fillna(1) > 1)).sum()) if len(conv) else 0,
            "stride_gt1_conv_count": int(((conv["stride_h"].fillna(1) > 1) | (conv["stride_w"].fillna(1) > 1)).sum()) if len(conv) else 0,
            "kernel1_conv_count": int((kernel_areas == 1).sum()) if len(conv) else 0,
            "kernel3_conv_count": int((kernel_areas == 9).sum()) if len(conv) else 0,
            "kernel_other_conv_count": int(((kernel_areas != 1) & (kernel_areas != 9)).sum()) if len(conv) else 0,
            "grouped_conv_count": int((conv["groups"].fillna(1) > 1).sum()) if len(conv) else 0,
            "pool_out_area_max": max(pool_areas) if pool_areas else float("nan"),
            "pool_out_area_min": min(pool_areas) if pool_areas else float("nan"),
            "linear_in_features_max": float(linear["in_features"].max()) if len(linear) else float("nan"),
            "linear_out_features_max": float(linear["out_features"].max()) if len(linear) else float("nan"),
            "adaptive_pool_count": int((sub["type"] == "AdaptiveAvgPool2d").sum()),
            "avg_pool_count": int((sub["type"] == "AvgPool2d").sum()),
            "max_pool_count": int((sub["type"] == "MaxPool2d").sum()),
        })
    return pd.DataFrame(rows)


def combine_features(strict, dynamic, layers):
    layer_df = layer_aggregates(layers)

    dynamic_cols = [c for c in dynamic.columns if c not in {"path"}]
    df = strict[["cycle", "cycle_idx", "bid", "path", "acc", "candidate_idx"]].merge(
        dynamic[dynamic_cols], on=["cycle", "cycle_idx", "bid", "acc"], how="left", suffixes=("", "_dynamic")
    )
    df = df.merge(layer_df, on=["cycle", "bid"], how="left")

    eval_rows = []
    code_rows = []
    for row in df.itertuples(index=False):
        candidate_path = Path(row.path)
        base = {"cycle": row.cycle, "bid": row.bid}
        eval_rows.append({**base, **eval_record(candidate_path)})
        code_rows.append({**base, **static_code_features(candidate_path)})

    df = df.merge(pd.DataFrame(eval_rows), on=["cycle", "bid"], how="left")
    df = df.merge(pd.DataFrame(code_rows), on=["cycle", "bid"], how="left")
    df = df.copy()

    df["acc"] = pd.to_numeric(df["acc"], errors="coerce")
    df["log_total_params"] = np.log10(pd.to_numeric(df["total_params"], errors="coerce"))
    df["log_total_macs"] = np.log10(pd.to_numeric(df["total_macs"], errors="coerce"))

    eval_key_cols = ["eval_batch", "eval_lr", "eval_momentum", "eval_transform", "eval_epoch"]
    modal_values = {col: modal_key(df[col]) for col in eval_key_cols if col in df.columns}
    outlier = np.zeros(len(df), dtype=bool)
    for col, modal in modal_values.items():
        outlier |= df[col].map(value_key).to_numpy() != modal
    df["eval_config_outlier"] = outlier.astype(int)

    # Sparse weight-decay logging is not an outlier by itself. Missing means the
    # actual record did not report weight decay. Use a reported flag plus a
    # filled numeric sensitivity covariate so the main controls retain all rows.
    if "eval_weight_decay" not in df.columns:
        df["eval_weight_decay"] = np.nan
    df["eval_weight_decay_reported"] = pd.to_numeric(df["eval_weight_decay"], errors="coerce").notna().astype(int)
    df["eval_weight_decay_filled"] = pd.to_numeric(df["eval_weight_decay"], errors="coerce").fillna(0.0)

    return df


def hyperparameter_summary(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    fields = [
        "eval_dataset", "eval_metric", "eval_task", "eval_batch", "eval_transform", "eval_lr", "eval_momentum", "eval_epoch", "eval_weight_decay",
        "one_batch", "one_transform", "one_lr", "one_momentum", "one_epoch", "one_weight_decay",
        "cli_batch", "cli_transform", "cli_lr", "cli_momentum", "cli_dropout",
        "hp_batch", "hp_transform", "hp_lr", "hp_momentum",
    ]
    for col in fields:
        if col not in df:
            continue
        values = df[col].map(value_key)
        counts = values.value_counts(dropna=False)
        rows.append({
            "field": col,
            "n_nonmissing": int(df[col].notna().sum()),
            "unique_values": int(counts.shape[0]),
            "modal_value": counts.index[0] if len(counts) else "<missing>",
            "modal_count": int(counts.iloc[0]) if len(counts) else 0,
            "nonmodal_count": int(len(df) - counts.iloc[0]) if len(counts) else len(df),
        })
    return pd.DataFrame(rows)


def code_feature_summary(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    fields = [c for c in TRAIN_CODE_CONTROLS + ["code_weight_decay_value", "code_has_train_setup", "code_has_learn", "code_calls_train_setup_in_init"] if c in df]
    for col in fields:
        values = df[col]
        if values.dropna().nunique() <= 12:
            counts = values.map(value_key).value_counts(dropna=False)
            top = "; ".join(f"{idx}:{cnt}" for idx, cnt in counts.head(8).items())
        else:
            top = f"mean={pd.to_numeric(values, errors='coerce').mean():.4g}; sd={pd.to_numeric(values, errors='coerce').std():.4g}"
        rows.append({
            "feature": col,
            "n_nonmissing": int(values.notna().sum()),
            "unique_values": int(values.dropna().nunique()),
            "summary": top,
        })
    return pd.DataFrame(rows)


def clean_numeric_controls(df: pd.DataFrame, controls: list[str], min_nonmissing: int = 30) -> list[str]:
    out = []
    for col in controls:
        if col not in df.columns:
            continue
        vals = pd.to_numeric(df[col], errors="coerce")
        if vals.notna().sum() < min_nonmissing:
            continue
        if vals.nunique(dropna=True) < 2:
            continue
        out.append(col)
    return out


def residualize(y: np.ndarray, controls: np.ndarray) -> np.ndarray:
    if controls.size == 0:
        return y - np.mean(y)
    x = np.column_stack([np.ones(len(y)), controls])
    beta = np.linalg.lstsq(x, y, rcond=None)[0]
    return y - x @ beta


def partial_spearman(df: pd.DataFrame, feature: str, controls: list[str], target: str = "acc") -> dict[str, Any]:
    pieces = [pd.to_numeric(df[target], errors="coerce"), pd.to_numeric(df[feature], errors="coerce")]
    pieces.extend(pd.to_numeric(df[c], errors="coerce") for c in controls)
    mask = np.logical_and.reduce([p.notna().to_numpy() for p in pieces])
    if mask.sum() < max(30, len(controls) + 8):
        return {"feature": feature, "n": int(mask.sum()), "partial_spearman_rho": np.nan, "p": np.nan}

    y = stats.rankdata(pieces[0][mask].to_numpy(dtype=float))
    x = stats.rankdata(pieces[1][mask].to_numpy(dtype=float))
    if controls:
        ctrl = np.column_stack([stats.rankdata(pd.to_numeric(df[c], errors="coerce")[mask].to_numpy(dtype=float)) for c in controls])
    else:
        ctrl = np.empty((mask.sum(), 0))
    ry = residualize(y, ctrl)
    rx = residualize(x, ctrl)
    if np.std(rx) == 0 or np.std(ry) == 0:
        rho, p = np.nan, np.nan
    else:
        corr = stats.pearsonr(rx, ry)
        rho, p = float(corr.statistic), float(corr.pvalue)
    return {"feature": feature, "n": int(mask.sum()), "partial_spearman_rho": rho, "p": p}


def partial_correlation_table(df: pd.DataFrame) -> pd.DataFrame:
    control_sets = {
        "none_raw_spearman": [],
        "size_cycle": clean_numeric_controls(df, SIZE_CONTROLS),
        "size_cycle_eval": clean_numeric_controls(df, SIZE_CONTROLS + EVAL_CONTROLS),
        "size_cycle_nonchannel": clean_numeric_controls(df, SIZE_CONTROLS + NONCHANNEL_ARCH_CONTROLS),
        "size_cycle_code": clean_numeric_controls(df, SIZE_CONTROLS + TRAIN_CODE_CONTROLS),
        "full_nonchannel_eval_code": clean_numeric_controls(df, SIZE_CONTROLS + NONCHANNEL_ARCH_CONTROLS + EVAL_CONTROLS + TRAIN_CODE_CONTROLS),
        "full_plus_post_training_diagnostics": clean_numeric_controls(df, SIZE_CONTROLS + NONCHANNEL_ARCH_CONTROLS + EVAL_CONTROLS + TRAIN_CODE_CONTROLS + POST_TRAINING_DIAGNOSTICS),
    }
    rows = []
    for name, controls in control_sets.items():
        for feature in [f for f in CHANNEL_FEATURES if f in df.columns]:
            if feature in controls:
                continue
            row = partial_spearman(df, feature, controls)
            row.update({"control_set": name, "controls": " ".join(controls), "n_controls": len(controls)})
            rows.append(row)
    out = pd.DataFrame(rows)
    out["abs_partial_spearman"] = out["partial_spearman_rho"].abs()
    return out.sort_values(["control_set", "abs_partial_spearman", "p"], ascending=[True, False, True])


def ols_fit(df: pd.DataFrame, feature: str, controls: list[str], target: str = "acc") -> dict[str, Any]:
    cols = [feature] + controls
    work = df[[target] + cols].copy()
    for col in [target] + cols:
        work[col] = pd.to_numeric(work[col], errors="coerce")
    work = work.dropna()
    if len(work) < max(30, len(cols) + 8) or work[feature].nunique() < 3:
        return {"feature": feature, "n": len(work), "coef": np.nan, "std_coef": np.nan, "p": np.nan, "r2": np.nan}

    y = work[target].to_numpy(dtype=float)
    xraw = work[cols].to_numpy(dtype=float)
    means = xraw.mean(axis=0)
    stds = xraw.std(axis=0, ddof=0)
    keep = stds > 0
    if not keep[0]:
        return {"feature": feature, "n": len(work), "coef": np.nan, "std_coef": np.nan, "p": np.nan, "r2": np.nan}
    x = (xraw[:, keep] - means[keep]) / stds[keep]
    x = np.column_stack([np.ones(len(y)), x])
    beta = np.linalg.lstsq(x, y, rcond=None)[0]
    pred = x @ beta
    resid = y - pred
    rank = np.linalg.matrix_rank(x)
    df_resid = len(y) - rank
    if df_resid <= 0:
        return {"feature": feature, "n": len(work), "coef": np.nan, "std_coef": np.nan, "p": np.nan, "r2": np.nan}
    sigma2 = float((resid @ resid) / df_resid)
    cov = sigma2 * np.linalg.pinv(x.T @ x)
    se = np.sqrt(np.clip(np.diag(cov), 0, np.inf))
    # Feature is first non-intercept kept column because keep[0] is guaranteed.
    idx = 1
    tval = beta[idx] / se[idx] if se[idx] else np.nan
    p = 2 * stats.t.sf(abs(tval), df_resid) if np.isfinite(tval) else np.nan
    sst = float(((y - y.mean()) ** 2).sum())
    r2 = 1.0 - float((resid ** 2).sum()) / sst if sst else np.nan
    return {
        "feature": feature,
        "n": int(len(work)),
        "coef": float(beta[idx] / stds[0]),
        "std_coef": float(beta[idx]),
        "t": float(tval),
        "p": float(p),
        "r2": float(r2),
        "n_controls": int(len(controls)),
    }


def regression_table(df: pd.DataFrame) -> pd.DataFrame:
    control_sets = {
        "size_cycle": clean_numeric_controls(df, SIZE_CONTROLS),
        "full_nonchannel_eval_code": clean_numeric_controls(df, SIZE_CONTROLS + NONCHANNEL_ARCH_CONTROLS + EVAL_CONTROLS + TRAIN_CODE_CONTROLS),
    }
    rows = []
    for name, controls in control_sets.items():
        for feature in [f for f in CHANNEL_FEATURES if f in df.columns]:
            row = ols_fit(df, feature, controls)
            row.update({"control_set": name, "controls": " ".join(controls)})
            rows.append(row)
    return pd.DataFrame(rows).sort_values(["control_set", "p"])


def group_differences(df: pd.DataFrame) -> pd.DataFrame:
    ok = df.dropna(subset=["acc"]).copy()
    top_thr = ok["acc"].quantile(0.9)
    bot_thr = ok["acc"].quantile(0.1)
    top = ok[ok["acc"] >= top_thr]
    bot = ok[ok["acc"] <= bot_thr]
    features = [
        *[f for f in CHANNEL_FEATURES if f in ok],
        *clean_numeric_controls(ok, NONCHANNEL_ARCH_CONTROLS + TRAIN_CODE_CONTROLS + EVAL_CONTROLS),
    ]
    rows = []
    for col in features:
        x = pd.to_numeric(top[col], errors="coerce").dropna()
        y = pd.to_numeric(bot[col], errors="coerce").dropna()
        if len(x) < 5 or len(y) < 5 or pd.concat([x, y]).nunique() < 2:
            continue
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            t = stats.ttest_ind(x, y, equal_var=False)
        rows.append({
            "feature": col,
            "top_n": len(x),
            "bottom_n": len(y),
            "top_mean": float(x.mean()),
            "bottom_mean": float(y.mean()),
            "delta_top_minus_bottom": float(x.mean() - y.mean()),
            "welch_p": float(t.pvalue),
            "is_channel_feature": col in CHANNEL_FEATURES,
        })
    return pd.DataFrame(rows).sort_values("welch_p")


def predictive_cv(df: pd.DataFrame) -> pd.DataFrame:
    work = df.dropna(subset=["acc", "cycle_idx"]).copy()
    groups = pd.to_numeric(work["cycle_idx"], errors="coerce").to_numpy()
    cv = GroupKFold(n_splits=min(8, len(np.unique(groups))))
    feature_sets = {
        "size_cycle": clean_numeric_controls(work, SIZE_CONTROLS),
        "size_cycle_nonchannel_eval_code": clean_numeric_controls(work, SIZE_CONTROLS + NONCHANNEL_ARCH_CONTROLS + EVAL_CONTROLS + TRAIN_CODE_CONTROLS),
        "channel_only": clean_numeric_controls(work, CHANNEL_FEATURES),
        "nonchannel_eval_code_plus_channel": clean_numeric_controls(work, SIZE_CONTROLS + NONCHANNEL_ARCH_CONTROLS + EVAL_CONTROLS + TRAIN_CODE_CONTROLS + CHANNEL_FEATURES),
    }
    rows = []
    y = pd.to_numeric(work["acc"], errors="coerce").to_numpy(dtype=float)
    for name, cols in feature_sets.items():
        if not cols:
            continue
        X = work[cols]
        pre = ColumnTransformer([
            ("num", Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())]), cols),
        ])
        model = Pipeline([("pre", pre), ("model", Ridge(alpha=10.0))])
        pred = cross_val_predict(model, X, y, cv=cv, groups=groups)
        pear = stats.pearsonr(y, pred)
        spear = stats.spearmanr(y, pred)
        rows.append({
            "feature_set": name,
            "n_features": len(cols),
            "features": " ".join(cols),
            "cv": "leave_cycle_group",
            "n": len(y),
            "r2": float(r2_score(y, pred)),
            "rmse": float(mean_squared_error(y, pred) ** 0.5),
            "mae": float(mean_absolute_error(y, pred)),
            "pearson_r": float(pear.statistic),
            "pearson_p": float(pear.pvalue),
            "spearman_rho": float(spear.statistic),
            "spearman_p": float(spear.pvalue),
        })
    return pd.DataFrame(rows)
