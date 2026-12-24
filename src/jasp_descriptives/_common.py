"""Shared QML wire-coercion, factor-ordering, palette, and math utilities for `jaspDescriptivesNeo`."""

from __future__ import annotations

import datetime as dt
import json
import math
import re
from typing import Any, Sequence

import altair as alt
import numpy as np
import polars as pl
import pyarrow as pa
from scipy import stats as sp_stats

import jasp
import jasp_graphs as jg

from .plots import _loess_1d


# ── QML Wire Unwrapping & Coercion ───────────────────────────────────────────


def unwrap_jasp_float(val: Any) -> Any:
    """Recursively unwrap JASP wire float sentinels `{"$jaspFloat": "Inf" | "-Inf" | "NaN"}`."""
    if isinstance(val, dict):
        if "$jaspFloat" in val and len(val) == 1:
            tag = str(val["$jaspFloat"]).strip().lower()
            if tag in ("inf", "+inf", "infinity", "+infinity"):
                return math.inf
            if tag in ("-inf", "-infinity"):
                return -math.inf
            if tag in ("nan", "na"):
                return math.nan
            try:
                return float(val["$jaspFloat"])
            except (TypeError, ValueError):
                return math.nan
        return {k: unwrap_jasp_float(v) for k, v in val.items()}
    if isinstance(val, list):
        return [unwrap_jasp_float(x) for x in val]
    return val


def unwrap_qml(val: Any) -> Any:
    """Unwrap `{value, types}` / `{value, optionKey}` / `{"$jaspFloat": ...}` envelopes."""
    v = unwrap_jasp_float(val)
    if isinstance(v, dict) and "value" in v and ("types" in v or "optionKey" in v):
        return unwrap_jasp_float(v["value"])
    return v


def unwrap_component_scalar(val: Any) -> Any:
    """Unwrap QML `ComponentsList` 1-element list envelopes (e.g. `["#"]` -> `"#"`, `[0.5]` -> `0.5`)."""
    v = unwrap_qml(val)
    while isinstance(v, list) and len(v) == 1:
        v = unwrap_qml(v[0])
    if isinstance(v, list) and len(v) == 0:
        return None
    return v


def extract_qml_types(raw: Any) -> list[str]:
    """Extract `types` list from a QML `{value, types}` envelope."""
    if isinstance(raw, dict) and "types" in raw:
        t_raw = raw.get("types")
        if isinstance(t_raw, list):
            return [str(unwrap_component_scalar(t) or "") for t in t_raw if t is not None]
        if isinstance(t_raw, str) and t_raw:
            return [t_raw]
    return []


def coerce_str_list(val: Any) -> list[str]:
    v = unwrap_qml(val)
    if v is None:
        return []
    if isinstance(v, str):
        return [v] if v else []
    if isinstance(v, (list, tuple)):
        out: list[str] = []
        for item in v:
            u = unwrap_component_scalar(item)
            if isinstance(u, str) and u:
                out.append(u)
            elif u is not None and not isinstance(u, (dict, list)):
                s = str(u)
                if s:
                    out.append(s)
        return out
    return []


def coerce_single_str(val: Any, default: str = "") -> str:
    v = unwrap_component_scalar(val)
    if v is None:
        return default
    if isinstance(v, list):
        first = unwrap_component_scalar(v[0]) if v else None
        return str(first) if first is not None else default
    return str(v)


def coerce_bool(val: Any, default: bool = False) -> bool:
    v = unwrap_component_scalar(val)
    if v is None or v == "":
        return default
    if isinstance(v, bool):
        return v
    if isinstance(v, (int, float)):
        return bool(v)
    if isinstance(v, str):
        s = v.strip().lower()
        if s in ("true", "1", "yes"):
            return True
        if s in ("false", "0", "no", ""):
            return False
    return default


def coerce_float(val: Any, default: float = 0.0) -> float:
    v = unwrap_component_scalar(val)
    if v is None or v == "":
        return default
    if isinstance(v, bool):
        return float(v)
    try:
        return float(v)
    except (TypeError, ValueError):
        return default


def coerce_optional_float(val: Any) -> float | None:
    v = unwrap_component_scalar(val)
    if v is None or v == "":
        return None
    try:
        f = float(v)
        return f
    except (TypeError, ValueError):
        return None


def coerce_int(val: Any, default: int = 0) -> int:
    v = unwrap_component_scalar(val)
    if v is None or v == "":
        return default
    try:
        f = float(v)
        if not math.isfinite(f):
            return default
        return int(round(f))
    except (TypeError, ValueError):
        return default


def normalize_ci_level(val: Any, default: float = 0.95) -> float:
    f = coerce_float(val, default)
    if not math.isfinite(f) or f <= 0.0:
        return default
    if 1.0 < f < 100.0:
        f = f / 100.0
    if f >= 1.0:
        return default
    return f


def normalize_opacity(val: Any, default: float = 0.5) -> float:
    """Normalize QML opacity / PercentField values (`0..1` or `0..100`) to `[0.0, 1.0]`."""
    f = coerce_float(val, default)
    if not math.isfinite(f):
        return default
    if f > 1.0:
        f = f / 100.0
    return max(0.0, min(1.0, f))


def normalize_smoothing(val: Any, default: float = 1.0) -> float:
    """Normalize QML violin smoothing PercentField (`100` -> `1.0`, `33` -> `0.33`, or already `0.33`/`1.0`)."""
    f = coerce_float(val, default)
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
    s = str(unwrap_component_scalar(raw) or "").strip()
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
    s = coerce_single_str(raw, "")
    if not s.strip():
        return []
    return [part.strip() for part in s.split(",")]


# ── Factor Levels & D11-Safe Labels / IDs ────────────────────────────────────


def ordered_levels_for_col(view: jasp.Dataset | jasp.DatasetView, col: str) -> list[str]:
    """Return canonical JASP factor level order (never alphabetically sorting Arrow Dictionary / Enum)."""
    sub = view.select([col])
    pa_tbl = sub.to_pyarrow()
    field = pa_tbl.schema.field(col)
    if field.metadata and b"jasp:levels" in field.metadata:
        try:
            raw_lvls = json.loads(field.metadata[b"jasp:levels"].decode("utf-8"))
            if isinstance(raw_lvls, list):
                return [str(lv) for lv in raw_lvls if lv is not None]
        except (ValueError, UnicodeDecodeError):
            pass
    pa_col = pa_tbl.column(col).combine_chunks()
    if pa.types.is_dictionary(pa_col.type):
        return [str(v) for v in pa_col.dictionary.to_pylist() if v is not None]
    series = sub.to_polars().get_column(col)
    lvls = jasp.factor_levels(series)
    if lvls:
        return [str(v) for v in lvls]
    clean = series.drop_nulls()
    if clean.dtype.is_float():
        clean = clean.filter(~clean.is_nan())
    if clean.dtype.is_numeric():
        return [str(v) for v in clean.unique().sort().to_list()]
    # Preserve order of first appearance for plain strings/other types (matching Classic Plot Builder & JASP)
    seen: set[str] = set()
    ordered: list[str] = []
    for v in series_to_str_list(clean):
        if v not in seen:
            seen.add(v)
            ordered.append(v)
    return ordered


_DURATION_TIME_UNIT_TO_US: dict[str, float] = {"ns": 1e-3, "us": 1.0, "ms": 1e3}
_DURATION_UNIT_DIVISORS: dict[str, float] = {
    "ms": 1_000.0,
    "s": 1_000_000.0,
    "min": 60_000_000.0,
    "h": 3_600_000_000.0,
    "d": 86_400_000_000.0,
}
_UTC_EPOCH = dt.datetime(1970, 1, 1, tzinfo=dt.timezone.utc)


def column_meta_to_dict(meta: jasp.ColumnMeta | None) -> dict[str, Any] | None:
    """Serialize a `ColumnMeta` to a plain dict for CAS-safe step boundaries, or `None` if plain."""
    if meta is None:
        return None
    has_rich = bool(
        meta.semantic
        or meta.currency_code
        or meta.timezone
        or meta.decimals is not None
        or meta.duration_unit
        or meta.unit_label
        or meta.date_format
        or meta.data_type in ("date", "datetime", "time", "duration", "decimal", "boolean")
    )
    if not has_rich:
        return None
    return {
        "name": meta.name,
        "display_name": meta.display_name,
        "measure": meta.measure,
        "data_type": meta.data_type,
        "semantic": meta.semantic,
        "currency_code": meta.currency_code,
        "timezone": meta.timezone,
        "decimals": meta.decimals,
        "decimal_scale": meta.decimal_scale,
        "duration_unit": meta.duration_unit,
        "unit_label": meta.unit_label,
        "date_format": meta.date_format,
    }


def is_temporal_column(
    series: pl.Series,
    meta: jasp.ColumnMeta | None = None,
    declared_type: str = "",
) -> bool:
    """Return True when a column is a native Date or Datetime (and not forced nominal/ordinal)."""
    dt_decl = declared_type.strip().lower()
    if dt_decl in ("nominal", "ordinal"):
        return False
    if meta is not None and meta.data_type in ("date", "datetime"):
        return True
    return bool(series.dtype == pl.Date or isinstance(series.dtype, pl.Datetime))


def series_to_str_list(series: pl.Series) -> list[str]:
    """Safely convert any Polars Series (including `Duration`, `Date`, `Datetime`, `Boolean`) to strings."""
    if isinstance(series.dtype, pl.Duration):
        return ["" if v is None else str(v) for v in series.to_list()]
    if series.dtype == pl.Date:
        return ["" if v is None else v.isoformat() for v in series.to_list()]
    if isinstance(series.dtype, pl.Datetime):
        out: list[str] = []
        for v in series.to_list():
            if v is None:
                out.append("")
            elif isinstance(v, dt.datetime):
                out.append(v.strftime("%Y-%m-%d %H:%M:%S") if v.second else v.strftime("%Y-%m-%d %H:%M"))
            else:
                out.append(str(v))
        return out
    return ["" if v is None else str(v) for v in series.cast(pl.String).to_list()]


def series_to_numeric_float(
    series: pl.Series,
    meta: jasp.ColumnMeta | None = None,
    *,
    name: str | None = None,
) -> pl.Series:
    """Convert numeric, `Decimal`, `Duration` (scaled to `duration_unit` or seconds), or `Time` (seconds) to `Float64`."""
    out_name = name if name is not None else series.name
    if isinstance(series.dtype, pl.Duration):
        tu = getattr(series.dtype, "time_unit", "us") or "us"
        to_us = _DURATION_TIME_UNIT_TO_US.get(tu, 1.0)
        du = meta.duration_unit if (meta is not None and meta.duration_unit in _DURATION_UNIT_DIVISORS) else "s"
        divisor = _DURATION_UNIT_DIVISORS[du]
        return (series.cast(pl.Int64).cast(pl.Float64) * (to_us / divisor)).alias(out_name)
    if series.dtype == pl.Time:
        # Polars Time stores nanoseconds since midnight -> seconds since midnight for Vega-Lite `vl_axis_format_for_meta`
        return (series.cast(pl.Int64).cast(pl.Float64) / 1_000_000_000.0).alias(out_name)
    return series.cast(pl.Float64, strict=False).alias(out_name)


def series_to_epoch_seconds(series: pl.Series) -> list[float]:
    """Convert a native `pl.Date` or `pl.Datetime` Series to UTC epoch seconds."""
    out: list[float] = []
    for v in series.to_list():
        if v is None:
            out.append(math.nan)
        elif isinstance(v, dt.datetime):
            v_utc = v.astimezone(dt.timezone.utc) if v.tzinfo else v.replace(tzinfo=dt.timezone.utc)
            out.append((v_utc - _UTC_EPOCH).total_seconds())
        elif isinstance(v, dt.date):
            out.append((dt.datetime(v.year, v.month, v.day, tzinfo=dt.timezone.utc) - _UTC_EPOCH).total_seconds())
        else:
            out.append(math.nan)
    return out


def epoch_seconds_to_iso_utc(epoch_sec: float) -> str:
    """Format UTC epoch seconds as an unambiguous RFC 3339 / ISO 8601 string for Vega-Lite temporal axes."""
    d = _UTC_EPOCH + dt.timedelta(seconds=float(epoch_sec))
    if d.microsecond:
        return d.strftime("%Y-%m-%dT%H:%M:%S.") + f"{d.microsecond:06d}".rstrip("0") + "Z"
    return d.strftime("%Y-%m-%dT%H:%M:%SZ")


def safe_slug_id(prefix: str, text: str, idx: int) -> str:
    """Create a D11-token-free deterministic ASCII node ID."""
    decoded = jasp.decode(jasp.slug_node_id(text))
    cleaned = re.sub(r"[^A-Za-z0-9_-]+", "_", decoded).strip("_")
    return f"{prefix}_{idx}_{cleaned}" if cleaned else f"{prefix}_{idx}"


def is_numeric_column(series: pl.Series, declared_type: str = "") -> bool:
    """Determine if a column should be treated as continuous/numeric vs categorical."""
    dt_decl = declared_type.strip().lower()
    if dt_decl in ("nominal", "ordinal"):
        return False
    if series.dtype == pl.Date or isinstance(series.dtype, pl.Datetime):
        return False
    if dt_decl == "scale":
        return True
    return bool(
        series.dtype.is_numeric()
        or isinstance(series.dtype, pl.Duration)
        or series.dtype == pl.Time
    )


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

    # Scale x to [-1, 1] for numerical stability in polynomial regression
    x_mid = 0.5 * (x_min + x_max)
    x_half = 0.5 * (x_max - x_min)
    xs = (x_arr - x_mid) / x_half
    xg = (x_grid - x_mid) / x_half
    X = np.vander(xs, N=deg + 1, increasing=True)
    Xg = np.vander(xg, N=deg + 1, increasing=True)
    beta, *_ = np.linalg.lstsq(X, y_arr, rcond=None)
    y_hat = Xg @ beta
    resid = y_arr - (X @ beta)
    df_resid = max(1, n - (deg + 1))
    s2 = float(np.sum(resid * resid)) / df_resid
    try:
        xtx_inv = np.linalg.pinv(X.T @ X)
        var_pred = np.maximum(0.0, s2 * np.sum((Xg @ xtx_inv) * Xg, axis=1))
        se_hat = np.sqrt(var_pred)
    except np.linalg.LinAlgError:
        se_hat = np.zeros_like(y_hat)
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
