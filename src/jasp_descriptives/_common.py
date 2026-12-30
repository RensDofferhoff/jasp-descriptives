"""Shared factor-ordering, palette, and math utilities for `jaspDescriptivesNeo`."""

from __future__ import annotations

import math
import re
from typing import Any, Sequence

import altair as alt
import numpy as np
from scipy import stats as sp_stats

import jasp
import jasp_graphs as jg

from .plots import _loess_1d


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


# ── Unified Palettes (JASP + ggsci/Flexplot + tidyplots) ─────────────────────


_EXTRA_DISCRETE_PALETTES: dict[str, list[str]] = {
    # JASP palettes
    "jasppalette": ["#0072B2", "#E69F00", "#009E73", "#CC79A7", "#56B4E9", "#D55E00", "#F0E442", "#000000"],
    "blue": ["#08519C", "#3182BD", "#6BAED6", "#9ECAE1", "#C6DBEF", "#EFF3FF"],
    "colorblind": ["#E69F00", "#56B4E9", "#009E73", "#F0E442", "#0072B2", "#D55E00", "#CC79A7", "#999999"],
    "colorblind2": ["#332288", "#88CCEE", "#44AA99", "#117733", "#999933", "#DDCC77", "#CC6677", "#882255", "#AA4499"],
    "colorblind3": ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9", "#F0E442", "#333333"],
    "grandbudapest": ["#F1BB7B", "#FD6467", "#5B1A18", "#D67236", "#E6A0C4", "#C6CDF7", "#D8A499", "#7294D4"],
    "sportsteamsnba": ["#1D428A", "#CE1141", "#007A33", "#FDB927", "#552583", "#007AC1", "#EF3B24", "#002B5C"],
    # ggsci / Flexplot palettes
    "ggplot default": ["#F8766D", "#00BA38", "#619CFF", "#C77CFF", "#00BFC4", "#B79F00", "#F564E3", "#00B0F6"],
    "nature": ["#E64B35", "#4DBBD5", "#00A087", "#3C5488", "#F39B7F", "#8491B4", "#91D1C2", "#DC0000"],
    "aaas": ["#3B4992", "#EE0000", "#008B45", "#631879", "#008280", "#BB0021", "#5F559B", "#A20056"],
    "lancet": ["#00468B", "#ED0000", "#42B540", "#0099B4", "#925E9F", "#FDAF91", "#AD002A", "#ADB6B6"],
    "jco": ["#0073C2", "#EFC000", "#868686", "#CD534C", "#7AA6DC", "#003C67", "#8F7700", "#3B3B3B"],
    "tron": ["#FF410D", "#6EE2FF", "#F7C530", "#95CC5E", "#D0DFE6", "#F79D1E", "#748AA6", "#2CA02C"],
    "dark": ["#FF410D", "#6EE2FF", "#F7C530", "#95CC5E", "#D0DFE6", "#F79D1E"],
    # tidyplots discrete palettes
    "colors_discrete_friendly": ["#0072B2", "#56B4E9", "#009E73", "#F5C710", "#E69F00", "#D55E00", "#CC79A7"],
    "colors_discrete_friendly_long": [
        "#0072B2", "#56B4E9", "#009E73", "#F5C710", "#E69F00", "#D55E00", "#CC79A7", "#999999", "#000000",
    ],
    "colors_discrete_seaside": ["#8D99AE", "#2B2D42", "#EF233C", "#D90429", "#EDF2F4", "#457B9D", "#1D3557"],
    "colors_discrete_apple": ["#FF3B30", "#007AFF", "#34C759", "#FF9500", "#AF52DE", "#5AC8FA", "#FF2D55", "#FFCC00"],
    "colors_discrete_okabeito": ["#E69F00", "#56B4E9", "#009E73", "#F0E442", "#0072B2", "#D55E00", "#CC79A7", "#000000"],
    "colors_discrete_ibm": ["#648FFF", "#785EF0", "#DC267F", "#FE6100", "#FFB000"],
    "colors_discrete_metro": ["#0078D4", "#E74856", "#00CC6A", "#FFB900", "#8764B8", "#00B7C3", "#F7630C"],
    "colors_discrete_candy": ["#3B82F6", "#EC4899", "#10B981", "#F59E0B", "#8B5CF6", "#06B6D4", "#EF4444"],
    "colors_discrete_alger": ["#000000", "#1A5B5B", "#ACC8BE", "#F4AB5C", "#D1422F"],
    "colors_discrete_rainbow": ["#E41A1C", "#377EB8", "#4DAF4A", "#984EA3", "#FF7F00", "#A65628", "#F781BF"],
    "gray": ["#222222", "#555555", "#7F7F7F", "#A6A6A6", "#C7C7C7", "#E0E0E0"],
    "grey": ["#222222", "#555555", "#7F7F7F", "#A6A6A6", "#C7C7C7", "#E0E0E0"],
}

_CONTINUOUS_SCHEME_MAP: dict[str, str] = {
    "viridis": "viridis",
    "colors_continuous_viridis": "viridis",
    "colors_continuous_magma": "magma",
    "colors_continuous_inferno": "inferno",
    "colors_continuous_plasma": "plasma",
    "colors_continuous_cividis": "cividis",
    "colors_continuous_rocket": "inferno",
    "colors_continuous_mako": "tealblues",
    "colors_continuous_turbo": "turbo",
    "colors_continuous_bluepinkyellow": "plasma",
    "colors_diverging_blue2red": "redblue",
    "colors_diverging_blue2brown": "brownbluegreen",
    "colors_diverging_burd": "redblue",
    "colors_diverging_buylrd": "redyellowblue",
    "colors_diverging_spectral": "spectral",
    "colors_diverging_icefire": "blueorange",
    "gray": "greys",
    "grey": "greys",
    "blue": "blues",
    "colorblind": "viridis",
    "colorblind2": "viridis",
    "colorblind3": "viridis",
    "ggplot2": "blues",
    "grandbudapest": "magma",
    "jasppalette": "viridis",
}

_R_NAMED_COLORS: dict[str, str] = {
    "black": "#000000",
    "white": "#FFFFFF",
    "gray": "#808080",
    "grey": "#808080",
    "lightgray": "#D3D3D3",
    "lightgrey": "#D3D3D3",
    "darkgray": "#A9A9A9",
    "darkgrey": "#A9A9A9",
    "red": "#E41A1C",
    "blue": "#377EB8",
    "green": "#4DAF4A",
    "orange": "#FF7F00",
    "purple": "#984EA3",
    "yellow": "#FFD92F",
    "pink": "#F781BF",
    "brown": "#A65628",
    "cyan": "#00CED1",
    "magenta": "#FF00FF",
    "navy": "#000080",
    "teal": "#008080",
    "gold": "#FFD700",
    "darkred": "#8B0000",
    "darkblue": "#00008B",
    "darkgreen": "#006400",
    "steelblue": "#4682B4",
    "firebrick": "#B22222",
    "forestgreen": "#228B22",
    "royalblue": "#4169E1",
    "tomato": "#FF6347",
    "coral": "#FF7F50",
    "salmon": "#FA8072",
    "khaki": "#F0E68C",
    "violet": "#EE82EE",
    "indigo": "#4B0082",
    "turquoise": "#40E0D0",
    "skyblue": "#87CEEB",
    "dodgerblue": "#1E90FF",
    "seagreen": "#2E8B57",
    "grey50": "#7F7F7F",
    "gray50": "#7F7F7F",
    "grey70": "#B3B3B3",
    "gray70": "#B3B3B3",
    "grey80": "#CCCCCC",
    "gray80": "#CCCCCC",
}


def sanitize_css_color(color: str | None, fallback: str = "#000000") -> str:
    """Resolve CSS / R named or hex color string safely."""
    if not color:
        return fallback
    s = str(color).strip()
    if not s:
        return fallback
    if re.match(r"^#(?:[0-9A-Fa-f]{3}|[0-9A-Fa-f]{6}|[0-9A-Fa-f]{8})$", s):
        return s
    low = s.lower()
    if low in _R_NAMED_COLORS:
        return _R_NAMED_COLORS[low]
    # Handle R greyNN / grayNN (0..100)
    m = re.match(r"^gr[ae]y(\d{1,3})$", low)
    if m:
        pct = max(0, min(100, int(m.group(1))))
        v = int(round(pct * 2.55))
        return f"#{v:02X}{v:02X}{v:02X}"
    if re.match(r"^[a-zA-Z]+$", s):
        return low
    return fallback


def resolve_discrete_palette(
    name: str | None,
    n: int,
    *,
    custom_colors: Sequence[str] | None = None,
    grayscale: bool = False,
) -> list[str]:
    """Return `n` hex colors for discrete groups (honoring custom colors and grayscale)."""
    n_eff = max(1, int(n))
    if grayscale:
        if n_eff == 1:
            return ["#404040"]
        shades = np.linspace(35, 200, n_eff)
        return [f"#{int(round(v)):02X}{int(round(v)):02X}{int(round(v)):02X}" for v in shades]
    if custom_colors:
        cleaned = [sanitize_css_color(c) for c in custom_colors if str(c).strip()]
        if cleaned:
            return [cleaned[i % len(cleaned)] for i in range(n_eff)]
    key = (name or "colorblind").strip().lower()
    if key in _EXTRA_DISCRETE_PALETTES:
        pal = _EXTRA_DISCRETE_PALETTES[key]
        return [pal[i % len(pal)] for i in range(n_eff)]
    if key in _CONTINUOUS_SCHEME_MAP:
        # Sample clean perceptual discrete colors if a continuous palette is applied to discrete groups
        scheme_pal = _EXTRA_DISCRETE_PALETTES.get(
            "gray" if "grey" in _CONTINUOUS_SCHEME_MAP[key] else "colorblind"
        )
        if scheme_pal:
            return [scheme_pal[i % len(scheme_pal)] for i in range(n_eff)]
    pal_jg = jg.resolve_palette("colorblindalt" if key == "colorblind2" else key)
    if pal_jg:
        return [pal_jg[i % len(pal_jg)] for i in range(n_eff)]
    fallback = _EXTRA_DISCRETE_PALETTES["colorblind"]
    return [fallback[i % len(fallback)] for i in range(n_eff)]


def resolve_continuous_scheme(name: str | None, *, grayscale: bool = False) -> str:
    """Map JASP / tidyplots / Flexplot palette name to a valid Vega-Lite continuous color scheme."""
    if grayscale:
        return "greys"
    key = (name or "viridis").strip().lower()
    return _CONTINUOUS_SCHEME_MAP.get(key, "viridis")


def discrete_color_scale(
    domain: Sequence[str],
    palette_name: str | None = "colorblind",
    *,
    custom_colors: Sequence[str] | None = None,
    grayscale: bool = False,
) -> alt.Scale:
    dom = [str(d) for d in domain]
    rng = resolve_discrete_palette(
        palette_name, len(dom), custom_colors=custom_colors, grayscale=grayscale
    )
    return alt.Scale(domain=dom, range=rng)


# ── Pure-NumPy / SciPy Smoothers (OLS Polynomial & Cleveland LOESS) ──────────


def fit_smoother_1d(
    x: np.ndarray,
    y: np.ndarray,
    *,
    method: str = "loess",
    ci_level: float = 0.95,
    n_grid: int = 80,
    span: float = 0.75,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None:
    """Fit 1D smoother (`loess`, `lm`/`regression`, `quadratic`, `cubic`) with pointwise t-CI.

    Returns `(x_grid, y_hat, ci_lo, ci_hi)` or `None` if insufficient distinct points.
    """
    x_arr = np.asarray(x, dtype=np.float64)
    y_arr = np.asarray(y, dtype=np.float64)
    mask = np.isfinite(x_arr) & np.isfinite(y_arr)
    x_arr, y_arr = x_arr[mask], y_arr[mask]
    n = len(x_arr)
    if n < 2:
        return None
    x_min, x_max = float(np.min(x_arr)), float(np.max(x_arr))
    if x_max <= x_min:
        return None

    m = method.strip().lower()
    if m == "none":
        return None

    x_grid = np.linspace(x_min, x_max, n_grid)
    n_uniq = int(np.unique(x_arr).size)

    if m in ("loess", "smooth", "gam"):
        if n < 4 or n_uniq < 3:
            m = "lm"
        else:
            y_hat, se_hat, df_eff = _loess_1d(x_arr, y_arr, x_grid, span=span)
            t_crit = float(sp_stats.t.ppf(0.5 + 0.5 * ci_level, df=max(1.0, df_eff)))
            return (x_grid, y_hat, y_hat - t_crit * se_hat, y_hat + t_crit * se_hat)

    deg = 1
    if m == "quadratic":
        deg = min(2, n_uniq - 1)
    elif m == "cubic":
        deg = min(3, n_uniq - 1)
    else:
        deg = 1

    if n <= deg + 1:
        # Fit without SE if zero residual df
        xs = (x_arr - x_min) / (x_max - x_min)
        xg = (x_grid - x_min) / (x_max - x_min)
        X = np.vander(xs, N=deg + 1, increasing=True)
        Xg = np.vander(xg, N=deg + 1, increasing=True)
        beta, *_ = np.linalg.lstsq(X, y_arr, rcond=None)
        y_hat = Xg @ beta
        return (x_grid, y_hat, y_hat.copy(), y_hat.copy())

    # Scale x to [-1, 1] and y to O(1) for numerical stability in polynomial regression
    x_mid = 0.5 * (x_min + x_max)
    x_half = 0.5 * (x_max - x_min)
    xs = (x_arr - x_mid) / x_half
    xg = (x_grid - x_mid) / x_half
    y_min, y_max = float(y_arr.min()), float(y_arr.max())
    y_mid = 0.5 * (y_min + y_max)
    y_scale = float(np.max(np.abs(y_arr - y_mid)))
    ys = (y_arr - y_mid) / y_scale if (y_scale > 0.0 and math.isfinite(y_scale)) else np.zeros_like(y_arr)
    X = np.vander(xs, N=deg + 1, increasing=True)
    Xg = np.vander(xg, N=deg + 1, increasing=True)
    beta, *_ = np.linalg.lstsq(X, ys, rcond=None)
    y_hat_s = Xg @ beta
    resid = ys - (X @ beta)
    df_resid = max(1, n - (deg + 1))
    s2 = float(np.sum(resid * resid)) / df_resid
    try:
        xtx_inv = np.linalg.pinv(X.T @ X)
        var_pred = np.maximum(0.0, s2 * np.sum((Xg @ xtx_inv) * Xg, axis=1))
        se_hat_s = np.sqrt(var_pred)
    except np.linalg.LinAlgError:
        se_hat_s = np.zeros_like(y_hat_s)
    y_hat = y_mid + y_hat_s * y_scale
    se_hat = se_hat_s * y_scale
    t_crit = float(sp_stats.t.ppf(0.5 + 0.5 * ci_level, df=df_resid))
    return (x_grid, y_hat, y_hat - t_crit * se_hat, y_hat + t_crit * se_hat)


def strip_selection_params(spec: dict[str, Any]) -> dict[str, Any]:
    """Recursively remove `params` and selection conditions when embedding specs into multi-panel grids.

    Prevents duplicate `jasp_select` parameter collisions across Vega-Lite `hconcat`/`vconcat` compositions.
    """
    out: dict[str, Any] = {}
    for k, v in spec.items():
        if k == "params":
            continue
        if isinstance(v, dict):
            # Convert alt.when(sel).then(a).otherwise(b) conditional encoding (dict or list) to static encoding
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
