"""Shared factor-ordering, palette, and smoother utilities for `jaspDescriptivesNeo`.

Delegates palettes & CSS color helpers to `jasp_graphs` and 1D smoothers to `jasp_stats.timeseries`.
"""

from __future__ import annotations

import math
import re
from typing import Any

import jasp
from jasp_graphs import (
    CONTINUOUS_SCHEME_MAP as _CONTINUOUS_SCHEME_MAP,
    EXTRA_DISCRETE_PALETTES as _EXTRA_DISCRETE_PALETTES,
    R_NAMED_COLORS as _R_NAMED_COLORS,
    discrete_color_scale,
    resolve_continuous_scheme,
    resolve_discrete_palette,
    sanitize_css_color,
)
from jasp_stats.timeseries import fit_smoother_1d


def normalize_smoothing(val: Any, default: float = 1.0) -> float:
    """Normalize QML violin smoothing PercentField (`100` -> `1.0`, `33` -> `0.33`, or already `0.33`/`1.0`)."""
    f = jasp.qml.coerce_float(val, default)
    if not math.isfinite(f) or f <= 0.0:
        return default
    if f > 5.0:
        f = f / 100.0
    return max(0.05, min(10.0, f))


def parse_r_numeric_vec(raw: Any) -> list[float]:
    """Safely parse R-style numeric strings like `'0.25, 0.5, 0.75'` or `'c(1, 2, 3)'` without `eval`."""
    if raw is None:
        return []
    if isinstance(raw, (int, float)):
        f = float(raw)
        return [f] if math.isfinite(f) else []
    if isinstance(raw, (list, tuple)):
        out: list[float] = []
        for item in raw:
            out.extend(parse_r_numeric_vec(item))
        return out
    s = str(jasp.qml.unwrap_component_scalar(raw) or "").strip()
    if not s:
        return []
    m = re.match(r"^c\s*\((.*)\)$", s, re.IGNORECASE | re.DOTALL)
    if m:
        s = m.group(1)
    vals: list[float] = []
    for tok in re.split(r"[\s,;]+", s.strip()):
        if not tok:
            continue
        try:
            f = float(tok)
            if math.isfinite(f):
                vals.append(f)
        except ValueError:
            continue
    return vals


def parse_csv_str_list(raw: Any) -> list[str]:
    """Parse comma-separated strings (e.g., Plot IDs or labels), keeping empty positions if needed."""
    s = jasp.qml.coerce_single_str(raw, "")
    if not s.strip():
        return []
    return [part.strip() for part in s.split(",")]


# ── Factor Levels ────────────────────────────────────────────────────────────


def ordered_levels_for_col(view: jasp.Dataset | jasp.DatasetView, col: str) -> list[str]:
    """Return canonical JASP factor level order (honoring `pl.Enum` manifest levels)."""
    series = view.select([col]).to_polars().get_column(col)
    return jasp.factor_levels(series, observed_only=False)


def strip_selection_params(spec: dict[str, Any]) -> dict[str, Any]:
    """Recursively remove `params` and selection conditions when embedding specs into multi-panel grids.

    Prevents duplicate `jasp_select` parameter collisions across Vega-Lite `hconcat`/`vconcat` compositions.
    """
    out: dict[str, Any] = {}
    for k, v in spec.items():
        if k == "params":
            continue
        if isinstance(v, dict):
            if "condition" in v:
                cond_raw = v["condition"]
                cond_list = cond_raw if isinstance(cond_raw, list) else ([cond_raw] if isinstance(cond_raw, dict) else [])
                param_conds = [c for c in cond_list if isinstance(c, dict) and "param" in c]
                if param_conds:
                    first = param_conds[0]
                    if first.get("empty") is False and "value" in v:
                        out[k] = {"value": v["value"]}
                    else:
                        cleaned = {ck: cv for ck, cv in first.items() if ck not in ("param", "empty")}
                        out[k] = strip_selection_params(cleaned) if cleaned else ({"value": v["value"]} if "value" in v else {})
                    continue
            out[k] = strip_selection_params(v)
        elif isinstance(v, list):
            out[k] = [strip_selection_params(x) if isinstance(x, dict) else x for x in v]
        else:
            out[k] = v
    return out


__all__ = [
    "_CONTINUOUS_SCHEME_MAP",
    "_EXTRA_DISCRETE_PALETTES",
    "_R_NAMED_COLORS",
    "discrete_color_scale",
    "fit_smoother_1d",
    "normalize_smoothing",
    "ordered_levels_for_col",
    "parse_csv_str_list",
    "parse_r_numeric_vec",
    "resolve_continuous_scheme",
    "resolve_discrete_palette",
    "sanitize_css_color",
    "strip_selection_params",
]
