from __future__ import annotations

import argparse
import csv
import gc
import importlib.util
import json
import math
import sys
import traceback
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy import stats




DEFAULT_PRM = {
    "lr": 0.033081244722947156,
    "momentum": 0.8315815783174096,
    "weight_decay": 0.00012964363675772427,
    "dropout": 0.2,
    "batch": 64,
    "transform": "norm_32_flip",
}


def is_pow2(x: int) -> bool:
    return x > 0 and (x & (x - 1)) == 0


def safe_float(x: Any) -> float:
    try:
        if pd.isna(x):
            return float("nan")
    except Exception:
        pass
    try:
        return float(x)
    except Exception:
        return float("nan")


def safe_int(x: Any) -> int | None:
    try:
        if pd.isna(x):
            return None
    except Exception:
        pass
    try:
        return int(x)
    except Exception:
        return None


def parse_prm(text: Any) -> dict[str, Any]:
    prm = dict(DEFAULT_PRM)
    if isinstance(text, str) and text.strip():
        try:
            loaded = json.loads(text)
            if isinstance(loaded, dict):
                prm.update({k: v for k, v in loaded.items() if v is not None})
        except Exception:
            pass
    return prm


def normalize_pair(value: Any) -> tuple[int, int]:
    if isinstance(value, tuple):
        if len(value) == 2:
            return int(value[0]), int(value[1])
        if len(value) == 1:
            return int(value[0]), int(value[0])
    return int(value), int(value)


def kernel_area(module: nn.Module) -> int:
    if hasattr(module, "kernel_size"):
        kh, kw = normalize_pair(module.kernel_size)
        return kh * kw
    return 1


def run_length(values: list[int]) -> str:
    if not values:
        return ""
    groups: list[tuple[int, int]] = []
    for value in values:
        if groups and groups[-1][0] == value:
            groups[-1] = (groups[-1][0], groups[-1][1] + 1)
        else:
            groups.append((value, 1))
    return ", ".join(f"{v}x{n}" if n > 1 else str(v) for v, n in groups)


def compress_consecutive(values: list[int]) -> list[int]:
    out: list[int] = []
    for value in values:
        if not out or out[-1] != value:
            out.append(value)
    return out


def thirds(values: list[float]) -> tuple[list[float], list[float], list[float]]:
    if not values:
        return [], [], []
    n = len(values)
    a = max(1, n // 3)
    b = max(a + 1, (2 * n) // 3)
    return values[:a], values[a:b], values[b:]


def mean(values: list[float]) -> float:
    return float(np.mean(values)) if values else float("nan")


def std(values: list[float]) -> float:
    return float(np.std(values, ddof=1)) if len(values) > 1 else 0.0


def profile_type(values: list[int]) -> str:
    vals = [float(v) for v in values]
    if len(vals) < 3:
        return "too_shallow"
    early, middle, late = thirds(vals)
    e, m, l = mean(early), mean(middle), mean(late)
    tol = 1e-9
    if m > e + tol and m > l + tol:
        return "middle_expanded"
    if m < e - tol and m < l - tol:
        return "bottlenecked"
    if e <= m + tol and m <= l + tol and l > e + tol:
        return "increasing"
    if e >= m - tol and m >= l - tol and e > l + tol:
        return "decreasing"
    if l > e + tol and l >= m - tol:
        return "late_expanded"
    if abs(e - m) <= tol and abs(m - l) <= tol:
        return "flat"
    return "mixed"


def load_module(path: Path, module_name: str):
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not create module spec for {path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = mod
    spec.loader.exec_module(mod)
    return mod


def module_param_count(module: nn.Module, recurse: bool = False) -> int:
    return int(sum(p.numel() for p in module.parameters(recurse=recurse)))


def conv_macs(module: nn.Conv2d, output: torch.Tensor) -> int:
    if output.dim() != 4:
        return 0
    _, cout, hout, wout = output.shape
    kh, kw = normalize_pair(module.kernel_size)
    groups = int(module.groups)
    cin = int(module.in_channels)
    return int(cout * hout * wout * (cin // groups) * kh * kw)


def linear_macs(module: nn.Linear, output: torch.Tensor) -> int:
    return int(module.in_features * module.out_features)


def add_channel_features(prefix: str, channels: list[int], out: dict[str, Any]) -> None:
    vals = [float(v) for v in channels]
    early, middle, late = thirds(vals)
    max_width = max(channels) if channels else 0
    max_pos = channels.index(max_width) + 1 if channels else 0
    first = channels[0] if channels else 0
    last = channels[-1] if channels else 0
    nonpow = [v for v in channels if not is_pow2(v)]
    out.update({
        f"{prefix}_channels": " ".join(str(v) for v in channels),
        f"{prefix}_run_length": run_length(channels),
        f"{prefix}_stage_sequence": " ".join(str(v) for v in compress_consecutive(channels)),
        f"{prefix}_depth": len(channels),
        f"{prefix}_first": first,
        f"{prefix}_last": last,
        f"{prefix}_max": max_width,
        f"{prefix}_max_pos": max_pos,
        f"{prefix}_mean": mean(vals),
        f"{prefix}_std": std(vals),
        f"{prefix}_cv": std(vals) / mean(vals) if vals and mean(vals) else float("nan"),
        f"{prefix}_early_mean": mean(early),
        f"{prefix}_middle_mean": mean(middle),
        f"{prefix}_late_mean": mean(late),
        f"{prefix}_max_over_first": max_width / first if first else float("nan"),
        f"{prefix}_last_over_first": last / first if first else float("nan"),
        f"{prefix}_late_over_early": mean(late) / mean(early) if early and mean(early) else float("nan"),
        f"{prefix}_middle_over_early": mean(middle) / mean(early) if early and mean(early) else float("nan"),
        f"{prefix}_middle_over_late": mean(middle) / mean(late) if late and mean(late) else float("nan"),
        f"{prefix}_nonpow2_count": len(nonpow),
        f"{prefix}_nonpow2_frac": len(nonpow) / len(channels) if channels else float("nan"),
        f"{prefix}_nonpow2_positions": " ".join(str(i + 1) for i, v in enumerate(channels) if not is_pow2(v)),
        f"{prefix}_unique_widths": len(set(channels)),
        f"{prefix}_profile_type": profile_type(channels),
    })


def extract_one(row: pd.Series, idx: int) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    code_path = Path(row.path) / "new_nn.py"
    base = {
        "cycle": row.cycle,
        "cycle_idx": int(row.cycle_idx),
        "bid": row.bid,
        "path": row.path,
        "outcome": row.outcome,
        "error_category": row.error_category if isinstance(row.error_category, str) else "",
        "strict_cifar100": bool(row.strict_cifar100),
        "acc": safe_float(row.acc),
        "dynamic_ok": False,
        "dynamic_error": "",
    }
    layer_rows: list[dict[str, Any]] = []
    module_name = f"_dyn_real_{row.cycle}_{row.bid}_{idx}"
    try:
        mod = load_module(code_path, module_name)
        if not hasattr(mod, "Net"):
            raise AttributeError("missing Net class")
        prm = parse_prm(row.prm_json if hasattr(row, "prm_json") else "")
        device = torch.device("cpu")
        torch.set_grad_enabled(False)
        net = mod.Net((1, 3, 32, 32), (100,), prm, device)
        net.to(device)
        net.eval()

        forward_records: list[dict[str, Any]] = []
        handles = []

        def hook_factory(name: str, module: nn.Module):
            def hook(module: nn.Module, inputs: tuple[Any, ...], output: Any) -> None:
                inp = inputs[0] if inputs else None
                in_shape = tuple(inp.shape) if isinstance(inp, torch.Tensor) else None
                out_shape = tuple(output.shape) if isinstance(output, torch.Tensor) else None
                rec = {
                    "name": name,
                    "type": module.__class__.__name__,
                    "in_shape": in_shape,
                    "out_shape": out_shape,
                    "params": module_param_count(module, recurse=False),
                    "macs": 0,
                }
                if isinstance(module, nn.Conv2d) and isinstance(output, torch.Tensor):
                    rec.update({
                        "in_channels": int(module.in_channels),
                        "out_channels": int(module.out_channels),
                        "kernel_h": int(normalize_pair(module.kernel_size)[0]),
                        "kernel_w": int(normalize_pair(module.kernel_size)[1]),
                        "stride_h": int(normalize_pair(module.stride)[0]),
                        "stride_w": int(normalize_pair(module.stride)[1]),
                        "groups": int(module.groups),
                        "is_1x1": int(normalize_pair(module.kernel_size) == (1, 1)),
                    })
                    rec["macs"] = conv_macs(module, output)
                elif isinstance(module, nn.Linear) and isinstance(output, torch.Tensor):
                    rec.update({
                        "in_features": int(module.in_features),
                        "out_features": int(module.out_features),
                    })
                    rec["macs"] = linear_macs(module, output)
                forward_records.append(rec)
            return hook

        for name, module in net.named_modules():
            if isinstance(module, (nn.Conv2d, nn.Linear, nn.BatchNorm2d, nn.AdaptiveAvgPool2d, nn.MaxPool2d, nn.AvgPool2d)):
                handles.append(module.register_forward_hook(hook_factory(name, module)))

        with torch.no_grad():
            x = torch.randn(1, 3, 32, 32, device=device)
            y = net(x)

        for handle in handles:
            handle.remove()

        module_order = []
        for name, module in net.named_modules():
            if name == "":
                continue
            if isinstance(module, (nn.Conv2d, nn.Linear, nn.BatchNorm2d, nn.ReLU, nn.AdaptiveAvgPool2d, nn.MaxPool2d, nn.AvgPool2d, nn.Dropout, nn.Dropout2d)):
                module_order.append((name, module))

        conv_modules = [(name, module) for name, module in module_order if isinstance(module, nn.Conv2d)]
        linear_modules = [(name, module) for name, module in module_order if isinstance(module, nn.Linear)]
        bn_modules = [(name, module) for name, module in module_order if isinstance(module, nn.BatchNorm2d)]
        relu_modules = [(name, module) for name, module in module_order if isinstance(module, nn.ReLU)]
        pool_modules = [(name, module) for name, module in module_order if isinstance(module, (nn.AdaptiveAvgPool2d, nn.MaxPool2d, nn.AvgPool2d))]

        all_channels = [int(m.out_channels) for _, m in conv_modules]
        primary_channels = [int(m.out_channels) for _, m in conv_modules if normalize_pair(m.kernel_size) != (1, 1)]
        downsample_channels = [int(m.out_channels) for _, m in conv_modules if normalize_pair(m.kernel_size) == (1, 1)]

        total_params = module_param_count(net, recurse=True)
        conv_params = sum(module_param_count(m, recurse=False) for _, m in conv_modules)
        linear_params = sum(module_param_count(m, recurse=False) for _, m in linear_modules)
        bn_params = sum(module_param_count(m, recurse=False) for _, m in bn_modules)
        total_macs = int(sum(int(r.get("macs", 0)) for r in forward_records))
        conv_macs_total = int(sum(int(r.get("macs", 0)) for r in forward_records if r["type"] == "Conv2d"))
        linear_macs_total = int(sum(int(r.get("macs", 0)) for r in forward_records if r["type"] == "Linear"))

        feature = dict(base)
        feature.update({
            "dynamic_ok": True,
            "output_shape": str(tuple(y.shape)) if isinstance(y, torch.Tensor) else "",
            "total_params": total_params,
            "conv_params": conv_params,
            "linear_params": linear_params,
            "bn_params": bn_params,
            "other_params": total_params - conv_params - linear_params - bn_params,
            "conv_param_frac": conv_params / total_params if total_params else float("nan"),
            "linear_param_frac": linear_params / total_params if total_params else float("nan"),
            "bn_param_frac": bn_params / total_params if total_params else float("nan"),
            "total_macs": total_macs,
            "conv_macs": conv_macs_total,
            "linear_macs": linear_macs_total,
            "conv_macs_frac": conv_macs_total / total_macs if total_macs else float("nan"),
            "linear_macs_frac": linear_macs_total / total_macs if total_macs else float("nan"),
            "params_millions": total_params / 1e6,
            "macs_millions": total_macs / 1e6,
            "accuracy_per_mparam": safe_float(row.acc) / (total_params / 1e6) if total_params and not math.isnan(safe_float(row.acc)) else float("nan"),
            "accuracy_per_gmac": safe_float(row.acc) / (total_macs / 1e9) if total_macs and not math.isnan(safe_float(row.acc)) else float("nan"),
            "conv_count": len(conv_modules),
            "primary_conv_count": len(primary_channels),
            "downsample_conv_count": len(downsample_channels),
            "linear_count": len(linear_modules),
            "bn_count": len(bn_modules),
            "relu_count": len(relu_modules),
            "pool_count": len(pool_modules),
            "has_adaptive_pool": int(any(isinstance(m, nn.AdaptiveAvgPool2d) for _, m in pool_modules)),
            "has_downsample_1x1": int(bool(downsample_channels)),
            "max_kernel_area": max([kernel_area(m) for _, m in conv_modules], default=0),
        })
        add_channel_features("all", all_channels, feature)
        add_channel_features("primary", primary_channels, feature)
        add_channel_features("downsample", downsample_channels, feature)

        conv_recs = [r for r in forward_records if r["type"] == "Conv2d"]
        if conv_recs:
            n = len(conv_recs)
            thirds_idx = [range(0, max(1, n // 3)), range(max(1, n // 3), max(max(1, n // 3) + 1, 2 * n // 3)), range(max(max(1, n // 3) + 1, 2 * n // 3), n)]
            for label, idxs in zip(["early", "middle", "late"], thirds_idx):
                idx_list = list(idxs)
                feature[f"{label}_conv_params"] = int(sum(conv_recs[i].get("params", 0) for i in idx_list if i < n))
                feature[f"{label}_conv_macs"] = int(sum(conv_recs[i].get("macs", 0) for i in idx_list if i < n))
            feature["middle_over_early_conv_params"] = feature["middle_conv_params"] / feature["early_conv_params"] if feature["early_conv_params"] else float("nan")
            feature["late_over_early_conv_params"] = feature["late_conv_params"] / feature["early_conv_params"] if feature["early_conv_params"] else float("nan")
            feature["middle_over_early_conv_macs"] = feature["middle_conv_macs"] / feature["early_conv_macs"] if feature["early_conv_macs"] else float("nan")
            feature["late_over_early_conv_macs"] = feature["late_conv_macs"] / feature["early_conv_macs"] if feature["early_conv_macs"] else float("nan")

        for layer_index, rec in enumerate(forward_records, 1):
            layer_row = {
                "cycle": row.cycle,
                "cycle_idx": int(row.cycle_idx),
                "bid": row.bid,
                "outcome": row.outcome,
                "strict_cifar100": bool(row.strict_cifar100),
                "acc": safe_float(row.acc),
                "layer_index": layer_index,
                "name": rec.get("name", ""),
                "type": rec.get("type", ""),
                "in_shape": str(rec.get("in_shape", "")),
                "out_shape": str(rec.get("out_shape", "")),
                "params": int(rec.get("params", 0)),
                "macs": int(rec.get("macs", 0)),
            }
            for key in ["in_channels", "out_channels", "kernel_h", "kernel_w", "stride_h", "stride_w", "groups", "is_1x1", "in_features", "out_features"]:
                if key in rec:
                    layer_row[key] = rec[key]
            layer_rows.append(layer_row)

        del net
        gc.collect()
        sys.modules.pop(module_name, None)
        return feature, layer_rows
    except Exception as exc:
        feature = dict(base)
        feature["dynamic_error"] = f"{type(exc).__name__}: {str(exc)[:240]}"
        sys.modules.pop(module_name, None)
        gc.collect()
        return feature, layer_rows
