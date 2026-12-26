"""NEO JASP Raincloud Plots analysis (`raincloudPlots`) — full port of Official `jaspDescriptives`."""

from __future__ import annotations

import json
import math
from typing import Any, Literal

import altair as alt
import numpy as np
import polars as pl
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator
from scipy import stats as sp_stats

import jasp
from jasp_stats import r_quantile

from ._common import (
    coerce_bool,
    coerce_float,
    coerce_int,
    coerce_single_str,
    coerce_str_list,
    discrete_color_scale,
    extract_qml_types,
    is_numeric_column,
    normalize_ci_level,
    normalize_opacity,
    normalize_smoothing,
    ordered_levels_for_col,
    resolve_continuous_scheme,
    resolve_discrete_palette,
    safe_slug_id,
    sanitize_css_color,
    unwrap_component_scalar,
    unwrap_jasp_float,
)
from .stats import fft_gaussian_kde, safe_bw_nrd0, safe_mean, safe_std


# ── Options Model (1:1 parity with raincloudPlots.qml & raincloudPlotsWrapper.R) ──


class RaincloudPlotsOptions(BaseModel):
    model_config = ConfigDict(populate_by_name=True, extra="ignore")

    # Variables
    dependent_variables: list[str] = jasp.Vars(alias="dependentVariables", min_numeric_levels=2)
    dependent_variables_types: list[str] = Field(default_factory=list, alias="dependentVariables.types")
    primary_factor: str = jasp.Var(alias="primaryFactor", min_levels=2)
    primary_factor_types: list[str] = Field(default_factory=list, alias="primaryFactor.types")
    secondary_factor: str = jasp.Var(alias="secondaryFactor", min_levels=2)
    secondary_factor_types: list[str] = Field(default_factory=list, alias="secondaryFactor.types")
    covariate: str = Field(default="")
    covariate_types: list[str] = Field(default_factory=list, alias="covariate.types")
    observation_id: str = Field(default="", alias="observationId")
    observation_id_types: list[str] = Field(default_factory=list, alias="observationId.types")

    # General
    color_palette: str = Field(default="colorblind", alias="colorPalette")
    covariate_palette: str = Field(default="viridis", alias="covariatePalette")
    color_anyway: bool = Field(default=True, alias="colorAnyway")
    show_legend: bool = Field(default=False, alias="showLegend")
    horizontal: bool = False
    table: bool = False
    table_box_statistics: bool = Field(default=True, alias="tableBoxStatistics")

    # Cloud Elements
    show_vio: bool = Field(default=True, alias="showVio")
    show_box: bool = Field(default=True, alias="showBox")
    show_point: bool = Field(default=True, alias="showPoint")

    vio_nudge: float = Field(default=0.15, alias="vioNudge")
    vio_height: float = Field(default=0.7, gt=0.0, alias="vioHeight")
    vio_opacity: float = Field(default=0.5, ge=0.0, le=1.0, alias="vioOpacity")
    vio_outline: Literal["colorPalette", "black", "none"] = Field(
        default="colorPalette", alias="vioOutline"
    )
    vio_outline_width: float = Field(default=1.0, ge=0.0, alias="vioOutlineWidth")
    vio_smoothing: float = Field(default=1.0, gt=0.0, alias="vioSmoothing")

    box_nudge: float = Field(default=0.0, alias="boxNudge")
    box_width: float = Field(default=0.1, ge=0.0, alias="boxWidth")
    box_padding: float = Field(default=0.1, ge=0.0, alias="boxPadding")
    box_opacity: float = Field(default=0.5, ge=0.0, le=1.0, alias="boxOpacity")
    box_outline: Literal["colorPalette", "black", "none"] = Field(
        default="colorPalette", alias="boxOutline"
    )
    box_outline_width: float = Field(default=1.0, ge=0.0, alias="boxOutlineWidth")

    point_nudge: float = Field(default=0.19, alias="pointNudge")
    point_spread: float = Field(default=0.065, ge=0.0, alias="pointSpread")
    point_size: float = Field(default=2.5, ge=0.0, alias="pointSize")
    point_opacity: float = Field(default=0.5, ge=0.0, le=1.0, alias="pointOpacity")
    jitter: bool = False

    observation_id_line_opacity: float = Field(
        default=0.25, ge=0.0, le=1.0, alias="observationIdLineOpacity"
    )
    observation_id_line_width: float = Field(default=1.0, ge=0.0, alias="observationIdLineWidth")

    # Axes, Caption, Plot Size
    custom_axis_limits: bool = Field(default=False, alias="customAxisLimits")
    lower_axis_limit: float = Field(default=0.0, alias="lowerAxisLimit")
    upper_axis_limit: float = Field(default=1000.0, alias="upperAxisLimit")
    show_caption: bool = Field(default=True, alias="showCaption")
    width_plot: int = Field(default=600, ge=100, le=2400, alias="widthPlot")
    height_plot: int = Field(default=350, ge=100, le=2400, alias="heightPlot")
    plot_width: int = Field(default=480, ge=100, le=2400, alias="plotWidth")
    plot_height: int = Field(default=320, ge=100, le=2400, alias="plotHeight")

    # Advanced: Means & Intervals
    mean: bool = False
    mean_position: Literal["likeBox", "onAxisTicks"] = Field(default="likeBox", alias="meanPosition")
    mean_size: float = Field(default=6.0, ge=0.0, alias="meanSize")
    mean_lines: bool = Field(default=False, alias="meanLines")
    mean_lines_opacity: float = Field(default=0.5, ge=0.0, le=1.0, alias="meanLinesOpacity")
    mean_lines_width: float = Field(default=1.0, ge=0.0, alias="meanLinesWidth")

    mean_interval: bool = Field(default=False, alias="meanInterval")
    mean_interval_option: Literal["ci", "se", "sd"] = Field(default="ci", alias="meanIntervalOption")
    mean_ci_width: float = Field(default=0.95, gt=0.0, lt=1.0, alias="meanCiWidth")

    # Advanced: Custom Clouds Table
    number_of_clouds: int = Field(default=1, ge=1, alias="numberOfClouds")
    custom_sides: bool = Field(default=False, alias="customSides")
    mean_interval_custom: bool = Field(default=False, alias="meanIntervalCustom")
    custom_colors: bool = Field(default=False, alias="customColors")
    customization_table: list[Any] = Field(default_factory=list, alias="customizationTable")

    # Invisible QML alignment placeholders in raincloudPlots.qml
    placeholder1: float = 0.0
    placeholder2: float = 0.0
    placeholder3: float = 0.0
    placeholder4: float = 0.0
    placeholder5: float = 0.0
    placeholder6: float = 0.0
    placeholder7: float = 0.0
    placeholder8: float = 0.0

    @model_validator(mode="before")
    @classmethod
    def _coerce_qml(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        out = unwrap_jasp_float(dict(data))
        for key, tkey in (
            ("dependentVariables", "dependentVariables.types"),
            ("primaryFactor", "primaryFactor.types"),
            ("secondaryFactor", "secondaryFactor.types"),
            ("covariate", "covariate.types"),
            ("observationId", "observationId.types"),
        ):
            if key in out and tkey not in out and tkey.replace(".", "_") not in out:
                t = extract_qml_types(out[key])
                if t:
                    out[tkey] = t
        return out

    @field_validator(
        "dependent_variables",
        "dependent_variables_types",
        "primary_factor_types",
        "secondary_factor_types",
        "covariate_types",
        "observation_id_types",
        mode="before",
    )
    @classmethod
    def _v_list(cls, v: Any) -> list[str]:
        return coerce_str_list(v)

    @field_validator(
        "primary_factor",
        "secondary_factor",
        "covariate",
        "observation_id",
        "color_palette",
        "covariate_palette",
        mode="before",
    )
    @classmethod
    def _v_str(cls, v: Any) -> str:
        return coerce_single_str(v)

    @field_validator(
        "vio_opacity",
        "box_opacity",
        "point_opacity",
        "observation_id_line_opacity",
        "mean_lines_opacity",
        mode="before",
    )
    @classmethod
    def _v_opacity(cls, v: Any) -> float:
        return normalize_opacity(v, default=0.5)

    @field_validator("vio_smoothing", mode="before")
    @classmethod
    def _v_smoothing(cls, v: Any) -> float:
        return normalize_smoothing(v, default=1.0)

    @field_validator("mean_ci_width", mode="before")
    @classmethod
    def _v_ci(cls, v: Any) -> float:
        return normalize_ci_level(v, default=0.95)

    @field_validator("width_plot", "height_plot", "plot_width", "plot_height", "number_of_clouds", mode="before")
    @classmethod
    def _v_int(cls, v: Any) -> int:
        return coerce_int(v, default=1)

    @field_validator("customization_table", mode="before")
    @classmethod
    def _v_table(cls, v: Any) -> list[Any]:
        if v is None:
            return []
        if isinstance(v, list):
            return v
        return [v]


# ── Customization Table Parser ───────────────────────────────────────────────


def _parse_customization_table(
    raw_table: list[Any],
) -> tuple[list[str], list[float], list[float], list[str]]:
    """Parse JASP `TableView` `customizationTable` into `(sides, lowers, uppers, colors)`."""
    if not raw_table:
        return ([], [], [], [])

    def _col_values(col_entry: Any) -> list[Any]:
        if isinstance(col_entry, dict) and "values" in col_entry:
            vals = col_entry["values"]
            if isinstance(vals, list):
                return [unwrap_component_scalar(x) for x in vals]
            return [unwrap_component_scalar(vals)]
        if isinstance(col_entry, list):
            return [unwrap_component_scalar(x) for x in col_entry]
        return [unwrap_component_scalar(col_entry)]

    # Standard JASP TableView format: 4 column dicts [{"values": ...}, ...]
    if len(raw_table) >= 4 and all(isinstance(c, dict) and "values" in c for c in raw_table[:4]):
        c0 = _col_values(raw_table[0])
        c1 = _col_values(raw_table[1])
        c2 = _col_values(raw_table[2])
        c3 = _col_values(raw_table[3])
        sides = [str(x or "R").strip().lower()[:1] or "r" for x in c0]
        sides = ["l" if s == "l" else "r" for s in sides]
        lowers = [coerce_float(x, 0.0) for x in c1]
        uppers = [coerce_float(x, 0.0) for x in c2]
        colors = [sanitize_css_color(str(x or "#00A9E6"), "#00A9E6") for x in c3]
        return (sides, lowers, uppers, colors)

    # Row-oriented fallback: [{"Orientation": "L", "Lower Limit": 0, ...}, ...]
    if all(isinstance(r, dict) for r in raw_table):
        sides, lowers, uppers, colors = [], [], [], []
        for r in raw_table:
            s = str(unwrap_component_scalar(r.get("Orientation", r.get("side", "R"))) or "R").strip().lower()[:1]
            sides.append("l" if s == "l" else "r")
            lowers.append(coerce_float(r.get("Lower Limit", r.get("lower", 0.0)), 0.0))
            uppers.append(coerce_float(r.get("Upper Limit", r.get("upper", 0.0)), 0.0))
            colors.append(
                sanitize_css_color(str(unwrap_component_scalar(r.get("Color", r.get("color", "#00A9E6"))) or "#00A9E6"))
            )
        return (sides, lowers, uppers, colors)

    return ([], [], [], [])


# ── Exact Per-Cloud Statistics & Cousineau-Morey Within-Subject CIs ──────────


def _tukey_box_stats(vals: np.ndarray) -> tuple[float, float, float, float, float]:
    """Exact ggplot2 / R `quantile(type=7)` Tukey boxplot 5-number summary `(ymin, q1, med, q3, ymax)`."""
    if len(vals) == 0:
        return (math.nan, math.nan, math.nan, math.nan, math.nan)
    q1, med, q3 = r_quantile(vals, [0.25, 0.5, 0.75], qtype=7).tolist()
    iqr = q3 - q1
    lo_fence = q1 - 1.5 * iqr
    hi_fence = q3 + 1.5 * iqr
    in_lo = vals[vals >= lo_fence]
    in_hi = vals[vals <= hi_fence]
    ymin = min(float(q1), float(in_lo.min())) if len(in_lo) > 0 else float(q1)
    ymax = max(float(q3), float(in_hi.max())) if len(in_hi) > 0 else float(q3)
    return (ymin, float(q1), float(med), float(q3), ymax)


def _compute_raincloud_intervals(
    y: np.ndarray,
    prim: list[str],
    sec: list[str],
    obs_ids: list[str] | None,
    combis: list[tuple[str, str]],
    *,
    has_primary: bool,
    has_secondary: bool,
    interval_option: Literal["ci", "se", "sd"],
    ci_width: float,
) -> dict[tuple[str, str], dict[str, float]]:
    """Compute per-cloud mean, SD, SE, and CI/SE/SD bounds (between-subject or Cousineau-Morey within)."""
    # Determine whether primary/secondary factors are within-subject when observationId is supplied
    within_prim = False
    within_sec = False
    if obs_ids is not None and len(obs_ids) == len(y) and len(y) > 0:
        if has_primary:
            by_id: dict[str, set[str]] = {}
            for oid, pv in zip(obs_ids, prim):
                by_id.setdefault(oid, set()).add(pv)
            within_prim = any(len(s) > 1 for s in by_id.values())
        if has_secondary:
            by_id_s: dict[str, set[str]] = {}
            for oid, sv in zip(obs_ids, sec):
                by_id_s.setdefault(oid, set()).add(sv)
            within_sec = any(len(s) > 1 for s in by_id_s.values())

    is_within = within_prim or within_sec

    # Build raw cell values
    cell_vals: dict[tuple[str, str], list[float]] = {c: [] for c in combis}
    for yv, pv, sv in zip(y.tolist(), prim, sec):
        key = (pv, sv)
        if key in cell_vals:
            cell_vals[key].append(yv)

    if not is_within:
        res: dict[tuple[str, str], dict[str, float]] = {}
        for key in combis:
            arr = np.asarray(cell_vals[key], dtype=np.float64)
            n = len(arr)
            if n == 0:
                res[key] = {"mean": math.nan, "sd": math.nan, "se": math.nan, "lo": math.nan, "hi": math.nan}
                continue
            mu = safe_mean(arr)
            sd_v = safe_std(arr, ddof=1) if n > 1 else math.nan
            se_v = sd_v / math.sqrt(n) if (n > 1 and math.isfinite(sd_v)) else math.nan
            if interval_option == "sd":
                hw = sd_v
            elif interval_option == "se":
                hw = se_v
            else:
                if n > 1 and math.isfinite(se_v):
                    t_crit = float(sp_stats.t.ppf(0.5 + 0.5 * ci_width, df=n - 1))
                    hw = t_crit * se_v
                else:
                    hw = math.nan
            lo = mu - hw if math.isfinite(hw) else math.nan
            hi = mu + hw if math.isfinite(hw) else math.nan
            res[key] = {"mean": mu, "sd": sd_v, "se": se_v, "lo": lo, "hi": hi}
        return res

    # Cousineau-Morey (2008) within-subject normalization matching jaspTTests::.summarySEwithin
    assert obs_ids is not None
    # Between-group key per observation
    def _between_key(pv: str, sv: str) -> tuple[str, ...]:
        parts: list[str] = []
        if has_primary and not within_prim:
            parts.append(pv)
        if has_secondary and not within_sec:
            parts.append(sv)
        return tuple(parts)

    def _within_key(pv: str, sv: str) -> tuple[str, ...]:
        parts: list[str] = []
        if has_primary and within_prim:
            parts.append(pv)
        if has_secondary and within_sec:
            parts.append(sv)
        return tuple(parts)

    # Number of within-subject cells K
    within_cells = {_within_key(pv, sv) for pv, sv in combis}
    k_within = max(2, len(within_cells))
    morey_corr = math.sqrt(k_within / (k_within - 1.0))

    # Mean per subject (within between-group) and grand mean per between-group
    subj_groups: dict[tuple[tuple[str, ...], str], list[float]] = {}
    between_groups: dict[tuple[str, ...], list[float]] = {}
    for yv, pv, sv, oid in zip(y.tolist(), prim, sec, obs_ids):
        bk = _between_key(pv, sv)
        subj_groups.setdefault((bk, oid), []).append(yv)
        between_groups.setdefault(bk, []).append(yv)

    subj_means = {k: float(np.mean(vs)) for k, vs in subj_groups.items()}
    between_means = {k: float(np.mean(vs)) for k, vs in between_groups.items()}

    norm_cell_vals: dict[tuple[str, str], list[float]] = {c: [] for c in combis}
    for yv, pv, sv, oid in zip(y.tolist(), prim, sec, obs_ids):
        key = (pv, sv)
        if key in norm_cell_vals:
            bk = _between_key(pv, sv)
            y_norm = yv - subj_means[(bk, oid)] + between_means[bk]
            norm_cell_vals[key].append(y_norm)

    res_w: dict[tuple[str, str], dict[str, float]] = {}
    for key in combis:
        raw_arr = np.asarray(cell_vals[key], dtype=np.float64)
        norm_arr = np.asarray(norm_cell_vals[key], dtype=np.float64)
        n = len(raw_arr)
        if n == 0:
            res_w[key] = {"mean": math.nan, "sd": math.nan, "se": math.nan, "lo": math.nan, "hi": math.nan}
            continue
        mu = safe_mean(raw_arr)
        sd_adj = safe_std(norm_arr, ddof=1) * morey_corr if n > 1 else math.nan
        se_adj = sd_adj / math.sqrt(n) if (n > 1 and math.isfinite(sd_adj)) else math.nan
        if interval_option == "sd":
            hw = sd_adj
        elif interval_option == "se":
            hw = se_adj
        else:
            if n > 1 and math.isfinite(se_adj):
                t_crit = float(sp_stats.t.ppf(0.5 + 0.5 * ci_width, df=n - 1))
                hw = t_crit * se_adj
            else:
                hw = math.nan
        lo = mu - hw if math.isfinite(hw) else math.nan
        hi = mu + hw if math.isfinite(hw) else math.nan
        res_w[key] = {"mean": mu, "sd": sd_adj, "se": se_adj, "lo": lo, "hi": hi}
    return res_w


# ── Clean Per-Variable Data Preparation ──────────────────────────────────────


def _prepare_raincloud_frame(
    sub: jasp.DatasetView,
    dv: str,
    primary_factor: str,
    secondary_factor: str,
    covariate: str,
    covariate_type_decl: str,
    observation_id: str,
) -> dict[str, Any]:
    """Extract clean finite observations, factor level orders, and exact missing counts."""
    df_all = sub.to_polars(include_row_id=True)
    n_original = df_all.height

    prim_order = ordered_levels_for_col(sub, primary_factor) if primary_factor else ["Total"]
    sec_order = ordered_levels_for_col(sub, secondary_factor) if secondary_factor else ["none"]

    cov_is_numeric = False
    cov_order: list[str] = []
    if covariate:
        cov_s = df_all.get_column(covariate)
        cov_is_numeric = is_numeric_column(cov_s, covariate_type_decl)
        if not cov_is_numeric:
            cov_order = ordered_levels_for_col(sub, covariate)

    # Filter out rows missing any active factor / covariate / observationId first (matching .rainDataInfo)
    mask_factor = pl.lit(True)
    for col in (primary_factor, secondary_factor, covariate, observation_id):
        if col and col in df_all.schema:
            c_expr = pl.col(col).is_not_null()
            if df_all.schema[col].is_float():
                c_expr = c_expr & pl.col(col).is_finite()
            mask_factor = mask_factor & c_expr

    df_fac = df_all.filter(mask_factor)
    n_after_factor = df_fac.height

    # Now filter out missing/non-finite dependent variable values
    dv_float = pl.col(dv).cast(pl.Float64, strict=False)
    df_clean = df_fac.with_columns(dv_float.alias("__dv")).filter(
        pl.col("__dv").is_not_null() & pl.col("__dv").is_finite()
    )
    n_excluded_var = n_after_factor - df_clean.height

    y_vals = df_clean.get_column("__dv").to_numpy()
    row_ids = df_clean.get_column("__row_id").to_list()
    prim_vals = (
        df_clean.get_column(primary_factor).cast(pl.String).to_list()
        if primary_factor
        else ["Total"] * df_clean.height
    )
    sec_vals = (
        df_clean.get_column(secondary_factor).cast(pl.String).to_list()
        if secondary_factor
        else ["none"] * df_clean.height
    )
    obs_vals = (
        df_clean.get_column(observation_id).cast(pl.String).to_list()
        if observation_id
        else None
    )
    cov_num_vals: np.ndarray | None = None
    cov_str_vals: list[str] | None = None
    if covariate:
        if cov_is_numeric:
            cov_num_vals = df_clean.get_column(covariate).cast(pl.Float64, strict=False).to_numpy()
        else:
            cov_str_vals = df_clean.get_column(covariate).cast(pl.String).to_list()

    # Determine observed `(primary, secondary)` combinations in canonical factor-level order
    # (for each primary level, iterate through secondary levels — matching raincloudPlots.R)
    obs_pairs = set(zip(prim_vals, sec_vals))
    # Include any observed level not present in metadata order at the end without alphabetical scramble
    for p in prim_vals:
        if p not in prim_order:
            prim_order.append(p)
    for s in sec_vals:
        if s not in sec_order:
            sec_order.append(s)

    prim_present = [p for p in prim_order if any(pp == p for pp, _ in obs_pairs)]
    sec_present = [s for s in sec_order if any(ss == s for _, ss in obs_pairs)]
    combis: list[tuple[str, str]] = [
        (p, s) for p in prim_present for s in sec_present if (p, s) in obs_pairs
    ]

    return {
        "n_original": n_original,
        "n_after_factor": n_after_factor,
        "n_excluded_var": n_excluded_var,
        "y": y_vals,
        "row_ids": row_ids,
        "prim": prim_vals,
        "sec": sec_vals,
        "obs_ids": obs_vals,
        "cov_is_numeric": cov_is_numeric,
        "cov_num": cov_num_vals,
        "cov_str": cov_str_vals,
        "cov_order": cov_order,
        "prim_levels": prim_present,
        "sec_levels": sec_present,
        "combis": combis,
    }


# ── Per-Variable Cached @jasp.step Workers ───────────────────────────────────


@jasp.step(cache="auto")
def compute_raincloud_stats_step(
    sub: jasp.DatasetView,
    dv: str,
    primary_factor: str,
    secondary_factor: str,
    covariate: str,
    covariate_type_decl: str,
    observation_id: str,
    want_box_stats: bool,
    want_mean: bool,
    want_mean_interval: bool,
    want_mean_interval_custom: bool,
    mean_interval_option: Literal["ci", "se", "sd"],
    mean_ci_width: float,
    number_of_clouds: int,
    custom_lowers: tuple[float, ...],
    custom_uppers: tuple[float, ...],
) -> dict[str, Any]:
    """Compute per-cloud descriptive & interval statistics for ONE dependent variable."""
    prep = _prepare_raincloud_frame(
        sub, dv, primary_factor, secondary_factor, covariate, covariate_type_decl, observation_id
    )
    combis: list[tuple[str, str]] = prep["combis"]
    y: np.ndarray = prep["y"]
    prim: list[str] = prep["prim"]
    sec: list[str] = prep["sec"]

    if len(y) == 0 or not combis:
        return {
            "empty": True,
            "n_after_factor": prep["n_after_factor"],
            "n_excluded_var": prep["n_excluded_var"],
            "rows": [],
            "custom_interval_ok": False,
        }

    intervals: dict[tuple[str, str], dict[str, float]] | None = None
    custom_interval_ok = False
    if want_mean_interval_custom:
        if number_of_clouds == len(combis) and len(custom_lowers) >= len(combis) and len(custom_uppers) >= len(combis):
            custom_interval_ok = True
    elif want_mean_interval or want_mean:
        intervals = _compute_raincloud_intervals(
            y,
            prim,
            sec,
            prep["obs_ids"],
            combis,
            has_primary=bool(primary_factor),
            has_secondary=bool(secondary_factor),
            interval_option=mean_interval_option,
            ci_width=mean_ci_width,
        )

    rows: list[dict[str, Any]] = []
    prev_p: str | None = None
    for c_idx, (p_lvl, s_lvl) in enumerate(combis):
        mask = np.array([(pp == p_lvl and ss == s_lvl) for pp, ss in zip(prim, sec)], dtype=bool)
        g_vals = y[mask]
        row: dict[str, Any] = {
            "primaryFactor": "" if (prev_p is not None and p_lvl == prev_p) else p_lvl,
            "n": int(len(g_vals)),
        }
        prev_p = p_lvl
        if secondary_factor:
            row["secondaryFactor"] = s_lvl
        if want_box_stats:
            ymin, q1, med, q3, ymax = _tukey_box_stats(g_vals)
            row["ymin"] = ymin
            row["lower"] = q1
            row["middle"] = med
            row["upper"] = q3
            row["ymax"] = ymax
        if want_mean:
            row["mean"] = float(np.mean(g_vals)) if len(g_vals) > 0 else math.nan
        if want_mean and want_mean_interval_custom:
            if custom_interval_ok:
                row["lowerBound"] = float(custom_lowers[c_idx])
                row["upperBound"] = float(custom_uppers[c_idx])
            else:
                row["lowerBound"] = math.nan
                row["upperBound"] = math.nan
        elif want_mean and want_mean_interval and intervals is not None:
            iv = intervals[(p_lvl, s_lvl)]
            if mean_interval_option == "ci":
                row["lowerBound"] = iv["lo"]
                row["upperBound"] = iv["hi"]
            elif mean_interval_option == "se":
                row["se"] = iv["se"]
            elif mean_interval_option == "sd":
                row["sd"] = iv["sd"]
        rows.append(row)

    return {
        "empty": False,
        "n_after_factor": prep["n_after_factor"],
        "n_excluded_var": prep["n_excluded_var"],
        "n_clouds": len(combis),
        "rows": rows,
        "custom_interval_ok": custom_interval_ok,
    }


@jasp.step(cache="auto")
def build_raincloud_plot_step(
    sub: jasp.DatasetView,
    dv: str,
    primary_factor: str,
    secondary_factor: str,
    covariate: str,
    covariate_type_decl: str,
    observation_id: str,
    color_palette: str,
    covariate_palette: str,
    color_anyway: bool,
    show_legend: bool,
    horizontal: bool,
    show_vio: bool,
    show_box: bool,
    show_point: bool,
    vio_nudge: float,
    vio_height: float,
    vio_opacity: float,
    vio_outline: str,
    vio_outline_width: float,
    vio_smoothing: float,
    box_nudge: float,
    box_width: float,
    box_padding: float,
    box_opacity: float,
    box_outline: str,
    box_outline_width: float,
    point_nudge: float,
    point_spread: float,
    point_size: float,
    point_opacity: float,
    jitter: bool,
    obs_line_opacity: float,
    obs_line_width: float,
    custom_axis_limits: bool,
    lower_axis_limit: float,
    upper_axis_limit: float,
    show_caption: bool,
    width_plot: int,
    height_plot: int,
    show_mean: bool,
    mean_position: str,
    mean_size: float,
    mean_lines: bool,
    mean_lines_opacity: float,
    mean_lines_width: float,
    mean_interval: bool,
    mean_interval_option: Literal["ci", "se", "sd"],
    mean_ci_width: float,
    mean_interval_custom: bool,
    number_of_clouds: int,
    custom_sides_flag: bool,
    custom_colors_flag: bool,
    custom_sides_vals: tuple[str, ...],
    custom_lowers: tuple[float, ...],
    custom_uppers: tuple[float, ...],
    custom_colors_vals: tuple[str, ...],
) -> dict[str, Any]:
    """Build a customizable theme-free Vega-Lite v6 raincloud plot for ONE dependent variable."""
    prep = _prepare_raincloud_frame(
        sub, dv, primary_factor, secondary_factor, covariate, covariate_type_decl, observation_id
    )
    combis: list[tuple[str, str]] = prep["combis"]
    prim_levels: list[str] = prep["prim_levels"]
    sec_levels: list[str] = prep["sec_levels"]
    y: np.ndarray = prep["y"]
    prim: list[str] = prep["prim"]
    sec: list[str] = prep["sec"]
    rids: list[int] = prep["row_ids"]
    obs_ids: list[str] | None = prep["obs_ids"]

    dv_label = sub.display_name(dv)
    prim_label = sub.display_name(primary_factor) if primary_factor else "Total"
    sec_label = sub.display_name(secondary_factor) if secondary_factor else ""
    cov_label = sub.display_name(covariate) if covariate else ""

    if len(y) == 0 or not combis:
        return {"error": f"No finite observations available for '{dv_label}'."}

    n_clouds = len(combis)
    use_fill_color = bool(secondary_factor) or bool(color_anyway)
    fill_is_secondary = bool(secondary_factor)
    fill_domain = list(sec_levels) if fill_is_secondary else list(prim_levels)
    fill_title = sec_label if fill_is_secondary else prim_label

    # Custom colors (only valid when secondaryFactor == "" and cloud count matches)
    use_custom_colors = (
        custom_colors_flag
        and (not secondary_factor)
        and (number_of_clouds == n_clouds)
        and len(custom_colors_vals) >= n_clouds
    )
    err_custom_colors = (
        custom_colors_flag and (not secondary_factor) and (number_of_clouds != n_clouds)
    )
    if use_fill_color:
        if use_custom_colors:
            fill_scale = discrete_color_scale(fill_domain, custom_colors=list(custom_colors_vals[:n_clouds]))
        else:
            fill_scale = discrete_color_scale(fill_domain, color_palette)
    else:
        fill_scale = alt.Scale(domain=fill_domain, range=["#595959"] * max(1, len(fill_domain)))

    # Custom sides (L / R per cloud)
    if custom_sides_flag and number_of_clouds == n_clouds and len(custom_sides_vals) >= n_clouds:
        sides = [s if s in ("l", "r") else "r" for s in custom_sides_vals[:n_clouds]]
        err_custom_sides = False
    else:
        sides = ["r"] * n_clouds
        err_custom_sides = custom_sides_flag

    # Custom / computed mean intervals
    eff_show_box = show_box and not (mean_interval or mean_interval_custom)
    intervals_map: dict[tuple[str, str], dict[str, float]] = {}
    custom_interval_ok = False
    if show_mean and mean_interval_custom:
        if number_of_clouds == n_clouds and len(custom_lowers) >= n_clouds and len(custom_uppers) >= n_clouds:
            custom_interval_ok = True
            for c_idx, key in enumerate(combis):
                intervals_map[key] = {
                    "lo": float(custom_lowers[c_idx]),
                    "hi": float(custom_uppers[c_idx]),
                }
    elif show_mean and mean_interval:
        intervals_map = _compute_raincloud_intervals(
            y,
            prim,
            sec,
            obs_ids,
            combis,
            has_primary=bool(primary_factor),
            has_secondary=bool(secondary_factor),
            interval_option=mean_interval_option,
            ci_width=mean_ci_width,
        )

    # Group secondary clouds within each primary level for dodging
    prim_to_idx = {p: i for i, p in enumerate(prim_levels)}
    sec_at_prim: dict[str, list[str]] = {p: [] for p in prim_levels}
    for p, s in combis:
        sec_at_prim[p].append(s)

    rng = np.random.default_rng(42)
    y_span = float(np.ptp(y)) if len(y) > 1 else 1.0
    y_jit_amp = 0.015 * (y_span if y_span > 0.0 else 1.0)

    vio_rows: list[dict[str, Any]] = []
    box_rows: list[dict[str, Any]] = []
    whisker_rows: list[dict[str, Any]] = []
    cap_rows: list[dict[str, Any]] = []
    pt_rows: list[dict[str, Any]] = []
    mean_rows: list[dict[str, Any]] = []
    iv_cap_rows: list[dict[str, Any]] = []

    # Map original row index -> computed jittered coordinate for ID connecting lines
    id_line_rows: list[dict[str, Any]] = []

    all_pos_vals: list[float] = [float(i) for i in range(len(prim_levels))]

    for c_idx, (p_lvl, s_lvl) in enumerate(combis):
        p_idx = prim_to_idx[p_lvl]
        m_sec = max(1, len(sec_at_prim[p_lvl]))
        s_pos_in_prim = sec_at_prim[p_lvl].index(s_lvl)
        dir_sign = 1.0 if sides[c_idx] == "r" else -1.0
        fill_grp = s_lvl if fill_is_secondary else p_lvl
        cloud_id = f"{c_idx}_{p_lvl}_{s_lvl}"

        # Dodge offset for secondary factor boxes/means
        if m_sec > 1:
            step = max(0.05, min(0.28, box_width)) * (1.0 + 0.5 * min(box_padding, 1.0))
            dodge = (s_pos_in_prim - 0.5 * (m_sec - 1)) * (step / max(1.0, m_sec * 0.55))
        else:
            dodge = 0.0

        mask_indices = [k for k, (pp, ss) in enumerate(zip(prim, sec)) if pp == p_lvl and ss == s_lvl]
        g_vals = y[mask_indices]
        if len(g_vals) == 0:
            continue

        # 1. Half-violin KDE
        if show_vio and len(g_vals) >= 2 and float(np.ptp(g_vals)) > 0.0:
            bw = safe_bw_nrd0(g_vals) * vio_smoothing
            x_grid, dens_grid, _ = fft_gaussian_kde(g_vals, n_grid=128, bw=bw, cut=1.5)
            # Trim to data range (matching StatHalfYdensity_custom trim=TRUE)
            lo_v, hi_v = float(g_vals.min()), float(g_vals.max())
            in_range = (x_grid >= lo_v) & (x_grid <= hi_v)
            if int(np.sum(in_range)) >= 4:
                x_grid = x_grid[in_range]
                dens_grid = dens_grid[in_range]
            peak = float(np.max(dens_grid)) if float(np.max(dens_grid)) > 0.0 else 1.0
            scale_h = max(0.05, min(0.45, 0.45 * vio_height))
            base_pos = float(p_idx) + dir_sign * vio_nudge
            for xv, dv_val in zip(x_grid.tolist(), dens_grid.tolist()):
                top_pos = base_pos + dir_sign * (dv_val / peak) * scale_h
                vio_rows.append(
                    {
                        "cloud": cloud_id,
                        "group": fill_grp,
                        "primary": p_lvl,
                        "secondary": s_lvl,
                        "value": xv,
                        "pos_base": base_pos,
                        "pos_top": top_pos,
                    }
                )
            all_pos_vals.extend([base_pos, base_pos + dir_sign * scale_h])

        # 2. Boxplot + orthogonal whisker caps
        box_center = float(p_idx) + dir_sign * box_nudge + dodge
        bw_half = max(0.015, min(0.18, 0.5 * box_width / max(1.0, m_sec * 0.75)))
        if eff_show_box:
            ymin, q1, med, q3, ymax = _tukey_box_stats(g_vals)
            box_rows.append(
                {
                    "cloud": cloud_id,
                    "group": fill_grp,
                    "primary": p_lvl,
                    "secondary": s_lvl,
                    "pos": box_center,
                    "pos_lo": box_center - bw_half,
                    "pos_hi": box_center + bw_half,
                    "ymin": ymin,
                    "q1": q1,
                    "median": med,
                    "q3": q3,
                    "ymax": ymax,
                }
            )
            # Two whisker stems (outside box body so transparent boxes stay clean)
            whisker_rows.append({"group": fill_grp, "pos": box_center, "v_lo": ymin, "v_hi": q1})
            whisker_rows.append({"group": fill_grp, "pos": box_center, "v_lo": q3, "v_hi": ymax})
            # End caps
            cap_half = bw_half * 0.75
            cap_rows.append({"group": fill_grp, "p_lo": box_center - cap_half, "p_hi": box_center + cap_half, "val": ymin})
            cap_rows.append({"group": fill_grp, "p_lo": box_center - cap_half, "p_hi": box_center + cap_half, "val": ymax})
            all_pos_vals.extend([box_center - bw_half, box_center + bw_half])

        # 3. Points (and ID connecting lines)
        pt_nudge_eff = 0.0 if custom_sides_flag else -point_nudge
        pt_center = float(p_idx) + pt_nudge_eff
        if show_point:
            jit_x = (
                rng.uniform(-point_spread, point_spread, size=len(mask_indices))
                if point_spread > 0.0
                else np.zeros(len(mask_indices))
            )
            jit_y = (
                rng.uniform(-y_jit_amp, y_jit_amp, size=len(mask_indices))
                if jitter
                else np.zeros(len(mask_indices))
            )
            all_pos_vals.extend([pt_center - point_spread, pt_center + point_spread])
            for local_i, k in enumerate(mask_indices):
                px = float(pt_center + jit_x[local_i])
                py = float(y[k] + jit_y[local_i])
                row_pt: dict[str, Any] = {
                    "_row_id": int(rids[k]),
                    "group": fill_grp,
                    "primary": p_lvl,
                    "secondary": s_lvl,
                    "pos": px,
                    "value": py,
                    "raw_value": float(y[k]),
                }
                if covariate:
                    if prep["cov_is_numeric"] and prep["cov_num"] is not None:
                        row_pt["cov"] = float(prep["cov_num"][k])
                    elif prep["cov_str"] is not None:
                        row_pt["cov"] = str(prep["cov_str"][k])
                pt_rows.append(row_pt)
                if obs_ids is not None and primary_factor:
                    id_line_rows.append(
                        {
                            "obs_id": str(obs_ids[k]),
                            "primary_idx": p_idx,
                            "group": fill_grp,
                            "pos": px,
                            "value": py,
                        }
                    )

        # 4. Mean & Mean Interval
        if show_mean:
            mu = float(np.mean(g_vals))
            mean_pos = box_center if mean_position == "likeBox" else float(p_idx)
            iv = intervals_map.get((p_lvl, s_lvl))
            iv_lo = iv["lo"] if (iv and math.isfinite(iv["lo"])) else None
            iv_hi = iv["hi"] if (iv and math.isfinite(iv["hi"])) else None
            mean_rows.append(
                {
                    "group": fill_grp,
                    "primary": p_lvl,
                    "primary_idx": p_idx,
                    "secondary": s_lvl,
                    "pos": mean_pos,
                    "mean": mu,
                    "lo": iv_lo,
                    "hi": iv_hi,
                }
            )
            if iv_lo is not None and iv_hi is not None:
                cap_h = max(0.02, min(0.15, 0.5 * box_width))
                iv_cap_rows.append({"group": fill_grp, "p_lo": mean_pos - cap_h, "p_hi": mean_pos + cap_h, "val": iv_lo})
                iv_cap_rows.append({"group": fill_grp, "p_lo": mean_pos - cap_h, "p_hi": mean_pos + cap_h, "val": iv_hi})
            all_pos_vals.append(mean_pos)

    # Axis domains & formatting
    pos_lo = min(-0.5, min(all_pos_vals) - 0.12)
    pos_hi = max(len(prim_levels) - 0.5, max(all_pos_vals) + 0.12)
    pos_scale = alt.Scale(domain=[pos_lo, pos_hi])

    if primary_factor:
        tick_values = list(range(len(prim_levels)))
        label_expr = " || ".join(
            f"(datum.value == {i} ? {json.dumps(lbl)} : '')" for i, lbl in enumerate(prim_levels)
        )
        grp_axis = alt.Axis(values=tick_values, labelExpr=label_expr, grid=False, title=prim_label)
    else:
        grp_axis = alt.Axis(values=[], labels=False, ticks=False, grid=False, title=prim_label)

    warning_axis_limits = False
    if custom_axis_limits and math.isfinite(lower_axis_limit) and math.isfinite(upper_axis_limit) and upper_axis_limit > lower_axis_limit:
        val_scale = alt.Scale(domain=[float(lower_axis_limit), float(upper_axis_limit)], zero=False)
        warning_axis_limits = bool(float(y.min()) < lower_axis_limit or float(y.max()) > upper_axis_limit)
    else:
        val_scale = alt.Scale(zero=False)

    want_fill_legend = use_fill_color and (fill_is_secondary or show_legend)
    fill_legend = alt.Legend(title=fill_title) if want_fill_legend else None

    def _fill_enc() -> Any:
        if use_fill_color:
            return alt.Fill("group:N", title=fill_title, sort=fill_domain, scale=fill_scale, legend=fill_legend)
        return alt.value("#7F7F7F")

    def _stroke_enc(outline_mode: str) -> Any:
        if outline_mode == "none":
            return alt.value(None)
        if outline_mode == "black" or not use_fill_color:
            return alt.value("#222222")
        return alt.Stroke("group:N", title=fill_title, sort=fill_domain, scale=fill_scale, legend=fill_legend)

    def _pos_enc(field: str, *, with_axis: bool) -> Any:
        cls = alt.Y if horizontal else alt.X
        if with_axis:
            return cls(field, axis=grp_axis, scale=pos_scale, title=prim_label)
        return cls(field, scale=pos_scale, title=prim_label)

    def _val_enc(field: str) -> Any:
        cls = alt.X if horizontal else alt.Y
        return cls(field, scale=val_scale, title=dv_label)

    layers: list[alt.Chart] = []
    axis_attached = False

    # Layer 1: ID connecting lines (behind points)
    if id_line_rows and obs_line_opacity > 0.0:
        id_df = pl.DataFrame(id_line_rows).sort(["obs_id", "primary_idx"])
        id_enc: dict[str, Any] = {
            "x": _val_enc("value:Q") if horizontal else _pos_enc("pos:Q", with_axis=not axis_attached),
            "y": _pos_enc("pos:Q", with_axis=not axis_attached) if horizontal else _val_enc("value:Q"),
            "detail": alt.Detail("obs_id:N"),
            "order": alt.Order("primary_idx:Q"),
        }
        axis_attached = True
        if fill_is_secondary and not covariate:
            id_enc["color"] = alt.Color("group:N", title=fill_title, sort=fill_domain, scale=fill_scale, legend=fill_legend)
        else:
            id_enc["color"] = alt.value("#444444")
        layers.append(
            alt.Chart(id_df)
            .mark_line(opacity=obs_line_opacity, strokeWidth=max(0.5, obs_line_width), clip=True)
            .encode(**id_enc)
        )

    # Layer 2: Half-violin area + separate outline line (VL6 Rule #5: NO `order` or `line=True` on horizontal area!)
    if vio_rows:
        vio_df = pl.DataFrame(vio_rows)
        if horizontal:
            area_enc: dict[str, Any] = {
                "x": _val_enc("value:Q"),
                "y": _pos_enc("pos_base:Q", with_axis=not axis_attached),
                "y2": "pos_top:Q",
                "detail": alt.Detail("cloud:N"),
                "fill": _fill_enc(),
            }
            layers.append(
                alt.Chart(vio_df)
                .mark_area(opacity=vio_opacity, clip=True)
                .encode(**area_enc)
            )
            axis_attached = True
            if vio_outline != "none" and vio_outline_width > 0.0:
                ol_enc: dict[str, Any] = {
                    "x": _val_enc("value:Q"),
                    "y": _pos_enc("pos_top:Q", with_axis=False),
                    "detail": alt.Detail("cloud:N"),
                    "order": alt.Order("value:Q"),
                }
                if vio_outline == "black" or not use_fill_color:
                    ol_enc["color"] = alt.value("#222222")
                elif not covariate:
                    ol_enc["color"] = alt.Color("group:N", title=fill_title, sort=fill_domain, scale=fill_scale, legend=fill_legend)
                else:
                    ol_enc["color"] = alt.value("#444444")
                layers.append(
                    alt.Chart(vio_df)
                    .mark_line(strokeWidth=max(0.5, vio_outline_width), clip=True)
                    .encode(**ol_enc)
                )
        else:
            area_enc_v: dict[str, Any] = {
                "x": _pos_enc("pos_base:Q", with_axis=not axis_attached),
                "x2": "pos_top:Q",
                "y": _val_enc("value:Q"),
                "detail": alt.Detail("cloud:N"),
                "fill": _fill_enc(),
            }
            layers.append(
                alt.Chart(vio_df)
                .mark_area(orient="horizontal", opacity=vio_opacity, clip=True)
                .encode(**area_enc_v)
            )
            axis_attached = True
            if vio_outline != "none" and vio_outline_width > 0.0:
                ol_enc_v: dict[str, Any] = {
                    "x": _pos_enc("pos_top:Q", with_axis=False),
                    "y": _val_enc("value:Q"),
                    "detail": alt.Detail("cloud:N"),
                    "order": alt.Order("value:Q"),
                }
                if vio_outline == "black" or not use_fill_color:
                    ol_enc_v["color"] = alt.value("#222222")
                elif not covariate:
                    ol_enc_v["color"] = alt.Color("group:N", title=fill_title, sort=fill_domain, scale=fill_scale, legend=fill_legend)
                else:
                    ol_enc_v["color"] = alt.value("#444444")
                layers.append(
                    alt.Chart(vio_df)
                    .mark_line(strokeWidth=max(0.5, vio_outline_width), clip=True)
                    .encode(**ol_enc_v)
                )

    # Layer 3: Boxplot (whisker stems, caps, IQR rect, median rule)
    if box_rows:
        box_df = pl.DataFrame(box_rows)
        wh_df = pl.DataFrame(whisker_rows)
        cap_df = pl.DataFrame(cap_rows)
        b_lw = max(0.6, box_outline_width)
        use_box_color = box_outline == "colorPalette" and use_fill_color and (not covariate)
        box_stroke_val: Any = (
            alt.Color("group:N", title=fill_title, sort=fill_domain, scale=fill_scale, legend=fill_legend)
            if use_box_color
            else alt.value("#222222")
        )
        if box_outline != "none":
            if horizontal:
                layers.append(
                    alt.Chart(wh_df)
                    .mark_rule(strokeWidth=b_lw, clip=True)
                    .encode(
                        x=_val_enc("v_lo:Q"),
                        x2="v_hi:Q",
                        y=_pos_enc("pos:Q", with_axis=not axis_attached),
                        color=box_stroke_val,
                    )
                )
                axis_attached = True
                layers.append(
                    alt.Chart(cap_df)
                    .mark_rule(strokeWidth=b_lw, clip=True)
                    .encode(
                        x=_val_enc("val:Q"),
                        y=_pos_enc("p_lo:Q", with_axis=False),
                        y2="p_hi:Q",
                        color=box_stroke_val,
                    )
                )
            else:
                layers.append(
                    alt.Chart(wh_df)
                    .mark_rule(strokeWidth=b_lw, clip=True)
                    .encode(
                        x=_pos_enc("pos:Q", with_axis=not axis_attached),
                        y=_val_enc("v_lo:Q"),
                        y2="v_hi:Q",
                        color=box_stroke_val,
                    )
                )
                axis_attached = True
                layers.append(
                    alt.Chart(cap_df)
                    .mark_rule(strokeWidth=b_lw, clip=True)
                    .encode(
                        x=_pos_enc("p_lo:Q", with_axis=False),
                        x2="p_hi:Q",
                        y=_val_enc("val:Q"),
                        color=box_stroke_val,
                    )
                )

        box_tooltips = [
            alt.Tooltip("primary:N", title=prim_label),
            alt.Tooltip("q1:Q", format=".3f", title="25th Percentile"),
            alt.Tooltip("median:Q", format=".3f", title="Median"),
            alt.Tooltip("q3:Q", format=".3f", title="75th Percentile"),
        ]
        if secondary_factor:
            box_tooltips.insert(1, alt.Tooltip("secondary:N", title=sec_label))

        rect_enc: dict[str, Any] = {
            "fill": _fill_enc(),
            "tooltip": box_tooltips,
        }
        if box_outline != "none":
            rect_enc["stroke"] = _stroke_enc(box_outline) if (not covariate or box_outline == "black") else alt.value("#222222")
        if horizontal:
            rect_enc.update(
                {
                    "x": _val_enc("q1:Q"),
                    "x2": "q3:Q",
                    "y": _pos_enc("pos_lo:Q", with_axis=not axis_attached),
                    "y2": "pos_hi:Q",
                }
            )
            med_layer = (
                alt.Chart(box_df)
                .mark_rule(strokeWidth=max(1.5, b_lw + 0.8), clip=True)
                .encode(
                    x=_val_enc("median:Q"),
                    y=_pos_enc("pos_lo:Q", with_axis=False),
                    y2="pos_hi:Q",
                    color=box_stroke_val if box_outline != "none" else alt.value("#222222"),
                )
            )
        else:
            rect_enc.update(
                {
                    "x": _pos_enc("pos_lo:Q", with_axis=not axis_attached),
                    "x2": "pos_hi:Q",
                    "y": _val_enc("q1:Q"),
                    "y2": "q3:Q",
                }
            )
            med_layer = (
                alt.Chart(box_df)
                .mark_rule(strokeWidth=max(1.5, b_lw + 0.8), clip=True)
                .encode(
                    x=_pos_enc("pos_lo:Q", with_axis=False),
                    x2="pos_hi:Q",
                    y=_val_enc("median:Q"),
                    color=box_stroke_val if box_outline != "none" else alt.value("#222222"),
                )
            )
        axis_attached = True
        layers.append(
            alt.Chart(box_df)
            .mark_rect(opacity=box_opacity, strokeWidth=b_lw if box_outline != "none" else 0, clip=True)
            .encode(**rect_enc)
        )
        layers.append(med_layer)

    # Layer 4: Raw observation points with `_row_id` + `jasp_select`
    if pt_rows:
        pt_df = pl.DataFrame(pt_rows)
        sel = alt.selection_point(name="jasp_select", fields=["_row_id"], toggle=True)
        pt_area = max(8.0, min(200.0, float(point_size) ** 2 * 6.0))
        pt_tooltips = [
            alt.Tooltip("_row_id:Q", title="Row"),
            alt.Tooltip("primary:N", title=prim_label),
            alt.Tooltip("raw_value:Q", format=".3f", title=dv_label),
        ]
        if secondary_factor:
            pt_tooltips.insert(2, alt.Tooltip("secondary:N", title=sec_label))
        if covariate:
            pt_tooltips.append(
                alt.Tooltip("cov:Q", format=".3f", title=cov_label)
                if prep["cov_is_numeric"]
                else alt.Tooltip("cov:N", title=cov_label)
            )

        pt_enc: dict[str, Any] = {
            "x": _val_enc("value:Q") if horizontal else _pos_enc("pos:Q", with_axis=not axis_attached),
            "y": _pos_enc("pos:Q", with_axis=not axis_attached) if horizontal else _val_enc("value:Q"),
            "opacity": alt.when(sel).then(alt.value(max(0.05, point_opacity))).otherwise(alt.value(max(0.04, point_opacity * 0.25))),
            "tooltip": pt_tooltips,
        }
        axis_attached = True

        if covariate:
            if prep["cov_is_numeric"]:
                scheme = resolve_continuous_scheme(covariate_palette)
                pt_enc["color"] = alt.Color(
                    "cov:Q",
                    title=cov_label,
                    scale=alt.Scale(scheme=scheme),
                    legend=alt.Legend(title=cov_label),
                )
            else:
                cov_dom = [c for c in prep["cov_order"] if c in set(prep["cov_str"] or [])]
                if not cov_dom:
                    cov_dom = sorted(set(prep["cov_str"] or []))
                pt_enc["color"] = alt.Color(
                    "cov:N",
                    title=cov_label,
                    sort=cov_dom,
                    scale=discrete_color_scale(cov_dom, covariate_palette),
                    legend=alt.Legend(title=cov_label),
                )
        elif use_fill_color:
            pt_enc["color"] = alt.Color("group:N", title=fill_title, sort=fill_domain, scale=fill_scale, legend=fill_legend)
        else:
            pt_enc["color"] = alt.value("#333333")

        layers.append(
            alt.Chart(pt_df)
            .mark_circle(size=pt_area, clip=True)
            .encode(**pt_enc)
            .add_params(sel)
        )

    # Layer 5: Mean Lines, Mean Intervals, and Mean Diamond Markers
    if mean_rows:
        mean_df = pl.DataFrame(mean_rows)
        if mean_lines and len(prim_levels) > 1:
            ml_enc: dict[str, Any] = {
                "x": _val_enc("mean:Q") if horizontal else _pos_enc("pos:Q", with_axis=not axis_attached),
                "y": _pos_enc("pos:Q", with_axis=not axis_attached) if horizontal else _val_enc("mean:Q"),
                "order": alt.Order("primary_idx:Q"),
            }
            axis_attached = True
            if secondary_factor:
                ml_enc["detail"] = alt.Detail("secondary:N")
                if not covariate:
                    ml_enc["color"] = alt.Color("group:N", title=fill_title, sort=fill_domain, scale=fill_scale, legend=fill_legend)
                else:
                    ml_enc["color"] = alt.value("#222222")
            else:
                ml_enc["color"] = alt.value("#222222")
            layers.append(
                alt.Chart(mean_df)
                .mark_line(opacity=mean_lines_opacity, strokeWidth=max(0.8, mean_lines_width), clip=True)
                .encode(**ml_enc)
            )

        iv_df = mean_df.filter(pl.col("lo").is_not_null() & pl.col("hi").is_not_null())
        if iv_df.height > 0:
            iv_lw = max(1.0, box_outline_width)
            iv_col: Any = (
                alt.Color("group:N", title=fill_title, sort=fill_domain, scale=fill_scale, legend=fill_legend)
                if (use_fill_color and not covariate)
                else alt.value("#222222")
            )
            if horizontal:
                layers.append(
                    alt.Chart(iv_df)
                    .mark_rule(strokeWidth=iv_lw, clip=True)
                    .encode(x=_val_enc("lo:Q"), x2="hi:Q", y=_pos_enc("pos:Q", with_axis=not axis_attached), color=iv_col)
                )
                axis_attached = True
                if iv_cap_rows:
                    layers.append(
                        alt.Chart(pl.DataFrame(iv_cap_rows))
                        .mark_rule(strokeWidth=iv_lw, clip=True)
                        .encode(x=_val_enc("val:Q"), y=_pos_enc("p_lo:Q", with_axis=False), y2="p_hi:Q", color=iv_col)
                    )
            else:
                layers.append(
                    alt.Chart(iv_df)
                    .mark_rule(strokeWidth=iv_lw, clip=True)
                    .encode(x=_pos_enc("pos:Q", with_axis=not axis_attached), y=_val_enc("lo:Q"), y2="hi:Q", color=iv_col)
                )
                axis_attached = True
                if iv_cap_rows:
                    layers.append(
                        alt.Chart(pl.DataFrame(iv_cap_rows))
                        .mark_rule(strokeWidth=iv_lw, clip=True)
                        .encode(x=_pos_enc("p_lo:Q", with_axis=False), x2="p_hi:Q", y=_val_enc("val:Q"), color=iv_col)
                    )

        m_area = max(36.0, min(320.0, float(mean_size) ** 2 * 3.5))
        m_enc: dict[str, Any] = {
            "x": _val_enc("mean:Q") if horizontal else _pos_enc("pos:Q", with_axis=not axis_attached),
            "y": _pos_enc("pos:Q", with_axis=not axis_attached) if horizontal else _val_enc("mean:Q"),
            "fill": _fill_enc() if use_fill_color else alt.value("#111111"),
            "tooltip": [
                alt.Tooltip("primary:N", title=prim_label),
                alt.Tooltip("mean:Q", format=".3f", title="Mean"),
            ],
        }
        axis_attached = True
        layers.append(
            alt.Chart(mean_df)
            .mark_point(shape="diamond", filled=True, size=m_area, opacity=1.0, clip=True)
            .encode(**m_enc)
        )

    if not layers:
        return {"error": f"No cloud elements selected to display for '{dv_label}'."}

    chart = alt.layer(*layers).properties(width=width_plot, height=height_plot)
    if covariate:
        chart = chart.resolve_scale(fill="shared", color="independent").resolve_legend(fill="shared", color="independent")
    else:
        chart = chart.resolve_scale(fill="shared", color="shared").resolve_legend(fill="shared", color="shared")

    # Build informative caption matching .rainCaption()
    caption_parts: list[str] = []
    if show_caption:
        if prep["n_excluded_var"] > 0:
            caption_parts.append(f"Not shown are {prep['n_excluded_var']} observations due to missing data.")
        if mean_interval_custom:
            if custom_interval_ok:
                caption_parts.append("Interval around mean is custom.")
            else:
                caption_parts.append(
                    "Warning: Specified number of clouds does not match clouds in plot for custom interval."
                )
        elif show_mean and mean_interval:
            if mean_interval_option == "se":
                caption_parts.append("Interval around mean represents ± 1 standard error.")
            elif mean_interval_option == "sd":
                caption_parts.append("Interval around mean represents ± 1 standard deviation.")
            else:
                caption_parts.append(f"Interval around mean represents {mean_ci_width * 100:g}% confidence interval.")
        if jitter:
            caption_parts.append("Points are slightly jittered from their true values.")
        if warning_axis_limits:
            caption_parts.append(
                "Warning: Some observations lie outside the custom axis limits and are clipped."
            )
        if err_custom_sides:
            caption_parts.append(
                "Warning: Specified number of clouds does not match clouds in plot; reverted to default 'R' orientation."
            )
        if err_custom_colors:
            caption_parts.append(
                "Warning: Specified number of clouds does not match clouds in plot; ignoring custom colors."
            )

    return {
        "chart": chart,
        "caption": " ".join(caption_parts) if caption_parts else None,
        "width": width_plot,
        "height": height_plot,
    }


# ── Main @jasp.analysis Entry Point ──────────────────────────────────────────


@jasp.analysis("raincloudPlots")
def raincloud_plots(data: jasp.Dataset, opts: RaincloudPlotsOptions) -> jasp.Report:
    """Complete NEO Python port of Official `jaspDescriptives::raincloudPlots`."""
    report = jasp.Report()

    ready = bool(opts.dependent_variables) and (
        not opts.observation_id or bool(opts.primary_factor)
    )

    if not ready:
        if opts.observation_id and not opts.primary_factor:
            report.callout(
                "raincloud_id_requires_primary",
                "Assign a Primary Factor to connect observations by ID.",
                level="info",
                title="Raincloud Plots",
            )
        elif opts.table:
            cols = [jasp.TableColumn(key="primaryFactor", label="Primary Factor", type="string")]
            if opts.secondary_factor:
                cols.append(jasp.TableColumn(key="secondaryFactor", label="Secondary Factor", type="string"))
            cols.append(jasp.TableColumn(key="n", label="N", type="int"))
            if opts.table_box_statistics:
                cols.extend(
                    [
                        jasp.TableColumn(key="ymin", label="Lower Whisker", type="number"),
                        jasp.TableColumn(key="lower", label="25th Percentile", type="number"),
                        jasp.TableColumn(key="middle", label="Median", type="number"),
                        jasp.TableColumn(key="upper", label="75th Percentile", type="number"),
                        jasp.TableColumn(key="ymax", label="Upper Whisker", type="number"),
                    ]
                )
            report.table("raincloud_stats_preview", "Statistics", columns=cols, rows=[])
        return report

    sides_c, lowers_c, uppers_c, colors_c = _parse_customization_table(opts.customization_table)
    cov_type_decl = opts.covariate_types[0] if opts.covariate_types else ""

    # Effective per-cloud customizations normalized so inactive fields don't bust CAS
    eff_custom_sides = tuple(sides_c) if opts.custom_sides else ()
    eff_custom_lowers = tuple(lowers_c) if opts.mean_interval_custom else ()
    eff_custom_uppers = tuple(uppers_c) if opts.mean_interval_custom else ()
    eff_custom_colors = tuple(colors_c) if (opts.custom_colors and not opts.secondary_factor) else ()
    eff_n_clouds = (
        opts.number_of_clouds
        if (opts.custom_sides or opts.mean_interval_custom or (opts.custom_colors and not opts.secondary_factor))
        else 0
    )

    # CRITICAL CAS INVARIANT: loop over dependentVariables OUTSIDE @jasp.step and project per variable!
    extra_cols = [
        c
        for c in (opts.primary_factor, opts.secondary_factor, opts.covariate, opts.observation_id)
        if c
    ]

    for v_idx, dv in enumerate(opts.dependent_variables):
        jasp.check_cancelled()
        proj_cols = list(dict.fromkeys([dv] + extra_cols))
        sub = data.select(proj_cols)
        dv_disp = data.display_name(dv)
        plot_id = safe_slug_id("raincloud_plot", dv_disp, v_idx)

        out = build_raincloud_plot_step(
            sub,
            dv,
            opts.primary_factor,
            opts.secondary_factor,
            opts.covariate,
            cov_type_decl,
            opts.observation_id,
            opts.color_palette,
            opts.covariate_palette if opts.covariate else "",
            opts.color_anyway,
            opts.show_legend,
            opts.horizontal,
            opts.show_vio,
            opts.show_box,
            opts.show_point,
            opts.vio_nudge,
            opts.vio_height,
            opts.vio_opacity,
            opts.vio_outline,
            opts.vio_outline_width,
            opts.vio_smoothing,
            opts.box_nudge,
            opts.box_width,
            opts.box_padding,
            opts.box_opacity,
            opts.box_outline,
            opts.box_outline_width,
            opts.point_nudge,
            opts.point_spread,
            opts.point_size,
            opts.point_opacity,
            opts.jitter,
            opts.observation_id_line_opacity if opts.observation_id else 0.0,
            opts.observation_id_line_width if opts.observation_id else 0.0,
            opts.custom_axis_limits,
            opts.lower_axis_limit if opts.custom_axis_limits else 0.0,
            opts.upper_axis_limit if opts.custom_axis_limits else 0.0,
            opts.show_caption,
            opts.width_plot,
            opts.height_plot,
            opts.mean,
            opts.mean_position if opts.mean else "likeBox",
            opts.mean_size if opts.mean else 0.0,
            opts.mean_lines if opts.mean else False,
            opts.mean_lines_opacity if (opts.mean and opts.mean_lines) else 0.0,
            opts.mean_lines_width if (opts.mean and opts.mean_lines) else 0.0,
            opts.mean_interval if opts.mean else False,
            opts.mean_interval_option if (opts.mean and opts.mean_interval) else "ci",
            opts.mean_ci_width if (opts.mean and opts.mean_interval and opts.mean_interval_option == "ci") else 0.95,
            opts.mean_interval_custom if opts.mean else False,
            eff_n_clouds,
            opts.custom_sides,
            opts.custom_colors and not bool(opts.secondary_factor),
            eff_custom_sides,
            eff_custom_lowers,
            eff_custom_uppers,
            eff_custom_colors,
        )
        if "error" in out:
            report.callout(f"{plot_id}_err", out["error"], level="warning", title=dv_disp)
        else:
            report.plot(
                plot_id,
                dv_disp,
                out["chart"],
                caption=out.get("caption"),
                width=out["width"],
                height=out["height"],
            )

    # Optional per-variable statistics tables (also per-variable CAS cached!)
    if opts.table:
        for v_idx, dv in enumerate(opts.dependent_variables):
            jasp.check_cancelled()
            proj_cols = list(dict.fromkeys([dv] + extra_cols))
            sub = data.select(proj_cols)
            dv_disp = data.display_name(dv)
            tbl_id = safe_slug_id("raincloud_stats", dv_disp, v_idx)

            st = compute_raincloud_stats_step(
                sub,
                dv,
                opts.primary_factor,
                opts.secondary_factor,
                opts.covariate,
                cov_type_decl,
                opts.observation_id,
                opts.table_box_statistics,
                opts.mean,
                opts.mean_interval if opts.mean else False,
                opts.mean_interval_custom if opts.mean else False,
                opts.mean_interval_option if (opts.mean and opts.mean_interval) else "ci",
                opts.mean_ci_width if (opts.mean and opts.mean_interval and opts.mean_interval_option == "ci") else 0.95,
                eff_n_clouds,
                eff_custom_lowers,
                eff_custom_uppers,
            )

            cols = [jasp.TableColumn(key="primaryFactor", label="Primary Factor", type="string")]
            if opts.secondary_factor:
                cols.append(jasp.TableColumn(key="secondaryFactor", label="Secondary Factor", type="string"))
            cols.append(jasp.TableColumn(key="n", label="N", type="int"))
            if opts.table_box_statistics:
                cols.extend(
                    [
                        jasp.TableColumn(key="ymin", label="Lower Whisker", type="number"),
                        jasp.TableColumn(key="lower", label="25th Percentile", type="number"),
                        jasp.TableColumn(key="middle", label="Median", type="number"),
                        jasp.TableColumn(key="upper", label="75th Percentile", type="number"),
                        jasp.TableColumn(key="ymax", label="Upper Whisker", type="number"),
                    ]
                )
            if opts.mean:
                cols.append(jasp.TableColumn(key="mean", label="Mean", type="number"))
            if opts.mean and (opts.mean_interval or opts.mean_interval_custom) and (
                opts.mean_interval_custom or opts.mean_interval_option == "ci"
            ):
                over = (
                    "Custom Interval"
                    if opts.mean_interval_custom
                    else f"{opts.mean_ci_width * 100:g}% CI for Mean"
                )
                cols.append(jasp.TableColumn(key="lowerBound", label="Lower", type="number", overtitle=over))
                cols.append(jasp.TableColumn(key="upperBound", label="Upper", type="number", overtitle=over))
            elif opts.mean and opts.mean_interval and opts.mean_interval_option == "se":
                cols.append(jasp.TableColumn(key="se", label="Standard Error", type="number"))
            elif opts.mean and opts.mean_interval and opts.mean_interval_option == "sd":
                cols.append(jasp.TableColumn(key="sd", label="Standard Deviation", type="number"))

            fn_parts = [f"N_Total = {st['n_after_factor']}."]
            if st["n_excluded_var"] > 0:
                fn_parts.append(f"This excludes {st['n_excluded_var']} observations due to missing data.")
            if opts.mean and opts.mean_interval_custom:
                fn_parts.append("Interval around mean is custom.")
            elif opts.mean and opts.mean_interval and opts.mean_interval_option == "ci":
                fn_parts.append(
                    f"Interval around mean represents {opts.mean_ci_width * 100:g}% confidence interval."
                )

            report.table(
                tbl_id,
                dv_disp,
                columns=cols,
                rows=st["rows"],
                footnotes=[{"id": f"{tbl_id}_note", "text": " ".join(fn_parts)}],
            )

    return report
