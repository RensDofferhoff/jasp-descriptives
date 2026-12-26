"""NEO JASP Descriptives analysis (`Descriptives`) — full port of Official `jaspDescriptives`."""

from __future__ import annotations

import math
import re
from typing import Any, Literal, Sequence

import numpy as np
import polars as pl
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

import jasp
import jasp_graphs as jg

from .plots import (
    boxplot_chart,
    correlation_matrix_plot,
    custom_frequency_plot,
    distribution_barplot,
    distribution_histogram,
    dot_plot,
    interval_plot_chart,
    likert_plot_chart,
    pareto_plot_chart,
    pie_chart,
    scatter_plot_chart,
    tile_heatmap_chart,
)
from .stats import (
    AssociationUse,
    MeanCiMethod,
    SpreadCiMethod,
    association_matrix,
    compute_mode_continuous,
    compute_mode_discrete,
    geometric_mean,
    harmonic_mean,
    kurtosis_spss,
    mad_stats,
    mean_ci,
    ordinal_quantile,
    ordinal_quantile_type,
    r_quantile,
    r_quantile_scalar,
    safe_mean,
    safe_std,
    safe_var,
    sd_ci,
    sek_spss,
    ses_spss,
    shapiro_wilk,
    skewness_spss,
    stem_and_leaf,
    variance_ci,
)

VarMeasureType = Literal["scale", "ordinal", "nominal", "unstructured"]


from ._common import unwrap_jasp_float, unwrap_qml as _unwrap_qml


def _coerce_str_list(val: Any) -> list[str]:
    v = _unwrap_qml(val)
    if v is None:
        return []
    if isinstance(v, str):
        return [v] if v else []
    if isinstance(v, list):
        out: list[str] = []
        for item in v:
            u = _unwrap_qml(item)
            if isinstance(u, str) and u:
                out.append(u)
        return out
    return []


def _coerce_single_str(val: Any) -> str:
    v = _unwrap_qml(val)
    if v is None:
        return ""
    if isinstance(v, list):
        return str(_unwrap_qml(v[0])) if v else ""
    return str(v)


def _normalize_ci_level(val: Any) -> Any:
    if isinstance(val, (int, float)) and 1.0 < float(val) < 100.0:
        return float(val) / 100.0
    return val


def _coerce_percentiles(val: Any) -> list[float]:
    v = _unwrap_qml(val)
    if v is None:
        return []
    raw_items: list[Any]
    if isinstance(v, str):
        raw_items = [tok for tok in re.split(r"[\s,;]+", v.strip()) if tok]
    elif isinstance(v, (list, tuple)):
        raw_items = list(v)
    elif isinstance(v, (int, float)):
        raw_items = [v]
    else:
        return []
    out: list[float] = []
    seen: set[float] = set()
    for item in raw_items:
        try:
            f = float(item)
        except (TypeError, ValueError):
            out.append(math.nan)
            continue
        if not math.isfinite(f):
            out.append(math.nan)
            continue
        if f not in seen:
            seen.add(f)
            out.append(f)
    return out


class DescriptivesOptions(BaseModel):
    model_config = ConfigDict(populate_by_name=True, extra="ignore")

    # Input variables & split
    variables: list[str] = jasp.Vars()
    variables_types: list[str] = Field(default_factory=list, alias="variables.types")
    split_by: str = jasp.Var(alias="splitBy", min_levels=2, max_levels=256)
    transposed: bool = Field(default=False, alias="descriptivesTableTransposed")
    statistics_values_are_group_midpoints: bool = Field(default=False, alias="statisticsValuesAreGroupMidpoints")

    # Sample size
    valid: bool = True
    missing: bool = True

    # Quantiles
    quantiles_type: int = Field(default=7, ge=1, le=9, alias="quantilesType")
    quartiles: bool = False
    quantiles_for_equal_groups: bool = Field(default=False, alias="quantilesForEqualGroups")
    quantiles_for_equal_groups_number: int = Field(default=4, ge=2, le=1000, alias="quantilesForEqualGroupsNumber")
    percentiles: bool = False
    percentile_values: list[float] = Field(default_factory=list, alias="percentileValues")

    # Central tendency
    mode: bool = False
    median: bool = False
    mean_arithmetic: bool = Field(default=True, alias="meanArithmetic")
    mean_geometric: bool = Field(default=False, alias="meanGeometric")
    mean_harmonic: bool = Field(default=False, alias="meanHarmonic")

    # Distribution
    skewness: bool = False
    kurtosis: bool = False
    shapiro_wilk_test: bool = Field(default=False, alias="shapiroWilkTest")
    sum: bool = False

    # Dispersion
    sd: bool = True
    coefficient_of_variation: bool = Field(default=False, alias="coefficientOfVariation")
    mad: bool = False
    mad_robust: bool = Field(default=False, alias="madRobust")
    iqr: bool = False
    variance: bool = False
    range: bool = False
    minimum: bool = True
    maximum: bool = True

    # Inference
    se_mean: bool = Field(default=False, alias="seMean")
    mean_ci: bool = Field(default=False, alias="meanCi")
    mean_ci_level: float = Field(default=0.95, gt=0.0, lt=1.0, alias="meanCiLevel")
    mean_ci_method: MeanCiMethod = Field(default="oneSampleTTest", alias="meanCiMethod")
    sd_ci: bool = Field(default=False, alias="sdCi")
    sd_ci_level: float = Field(default=0.95, gt=0.0, lt=1.0, alias="sdCiLevel")
    sd_ci_method: SpreadCiMethod = Field(default="chiSquaredModel", alias="sdCiMethod")
    variance_ci: bool = Field(default=False, alias="varianceCi")
    variance_ci_level: float = Field(default=0.95, gt=0.0, lt=1.0, alias="varianceCiLevel")
    variance_ci_method: SpreadCiMethod = Field(default="chiSquaredModel", alias="varianceCiMethod")
    ci_bootstrap_samples: int = Field(default=1000, ge=1, le=50_000, alias="ciBootstrapSamples")

    # Association matrices
    covariance: bool = False
    correlation: bool = False
    association_matrix_use: AssociationUse = Field(default="everything", alias="associationMatrixUse")

    # Basic plots
    distribution_plots: bool = Field(default=False, alias="distributionPlots")
    correlation_plots: bool = Field(default=False, alias="correlationPlots")
    dist_corr_density: bool = Field(default=False, alias="distributionAndCorrelationPlotDensity")
    dist_corr_rug_marks: bool = Field(default=False, alias="distributionAndCorrelationPlotRugMarks")
    dist_corr_bin_width_type: Literal["sturges", "scott", "doane", "fd", "manual"] = Field(
        default="sturges", alias="distributionAndCorrelationPlotHistogramBinWidthType"
    )
    dist_corr_manual_bins: int = Field(
        default=30, ge=3, le=10_000, alias="distributionAndCorrelationPlotHistogramManualNumberOfBins"
    )
    interval_plot: bool = Field(default=False, alias="intervalPlot")
    pie_chart: bool = Field(default=False, alias="pieChart")
    dot_plot: bool = Field(default=False, alias="dotPlot")
    qq_plot: bool = Field(default=False, alias="qqPlot")
    qq_plot_ci: bool = Field(default=False, alias="qqPlotCi")
    qq_plot_ci_level: float = Field(default=0.95, gt=0.0, lt=1.0, alias="qqPlotCiLevel")

    # Categorical plots
    pareto_plot: bool = Field(default=False, alias="paretoPlot")
    pareto_plot_rule: bool = Field(default=False, alias="paretoPlotRule")
    pareto_plot_rule_ci: float = Field(default=0.80, gt=0.0, lt=1.0, alias="paretoPlotRuleCi")
    pareto_shift_accumulation_line: bool = Field(default=False, alias="paretoShiftAccumulationLine")
    pareto_plot_tilt_x_axis_labels: bool = Field(default=False, alias="paretoPlotTiltXAxisLabels")
    pareto_add_count_variable: str = Field(default="", alias="paretoAddCountVariable")
    likert_plot: bool = Field(default=False, alias="likertPlot")
    likert_plot_assume_same_level: bool = Field(default=False, alias="likertPlotAssumeVariablesSameLevel")
    likert_plot_font_size: Literal["normal", "small", "medium", "large"] = Field(
        default="normal", alias="likertPlotAdjustableFontSize"
    )

    # Customizable plots
    color_palette: str = Field(default="colorblind", alias="colorPalette")
    box_plot: bool = Field(default=False, alias="boxPlot")
    box_plot_box: bool = Field(default=True, alias="boxPlotBoxPlot")
    box_plot_violin: bool = Field(default=False, alias="boxPlotViolin")
    box_plot_jitter: bool = Field(default=False, alias="boxPlotJitter")
    box_plot_color_palette: bool = Field(default=False, alias="boxPlotColourPalette")
    box_plot_outlier_label: bool = Field(default=False, alias="boxPlotOutlierLabel")

    scatter_plot: bool = Field(default=False, alias="scatterPlot")
    scatter_plot_above: Literal["density", "histogram", "none"] = Field(
        default="density", alias="scatterPlotGraphTypeAbove"
    )
    scatter_plot_right: Literal["density", "histogram", "none"] = Field(
        default="density", alias="scatterPlotGraphTypeRight"
    )
    scatter_plot_regression: bool = Field(default=True, alias="scatterPlotRegressionLine")
    scatter_plot_regression_type: Literal["linear", "smooth"] = Field(
        default="linear", alias="scatterPlotRegressionLineType"
    )
    scatter_plot_regression_ci: bool = Field(default=True, alias="scatterPlotRegressionLineCi")
    scatter_plot_regression_ci_level: float = Field(
        default=0.95, gt=0.0, lt=1.0, alias="scatterPlotRegressionLineCiLevel"
    )
    scatter_plot_legend: bool = Field(default=True, alias="scatterPlotLegend")

    density_plot: bool = Field(default=False, alias="densityPlot")
    density_plot_separate: str = Field(default="", alias="densityPlotSeparate")
    density_plot_type: Literal["density", "histogram"] = Field(default="density", alias="densityPlotType")
    custom_histogram_position: Literal["stack", "identity", "dodge"] = Field(
        default="stack", alias="customHistogramPosition"
    )
    density_plot_categorical_type: Literal["count", "prop", "condProp"] = Field(
        default="count", alias="densityPlotCategoricalType"
    )
    density_plot_transparency: float = Field(default=20.0, ge=0.0, le=100.0, alias="densityPlotTransparency")

    heatmap_plot: bool = Field(default=False, alias="heatmapPlot")
    heatmap_horizontal_axis: str = jasp.Var(alias="heatmapHorizontalAxis", min_levels=2)
    heatmap_vertical_axis: str = jasp.Var(alias="heatmapVerticalAxis", min_levels=2)
    heatmap_tile_ratio: float = Field(default=1.0, gt=0.0, alias="heatmapTileWidthHeightRatio")
    heatmap_display_value: bool = Field(default=False, alias="heatmapDisplayValue")
    heatmap_stat_continuous: Literal["mean", "median", "identity", "length"] = Field(
        default="mean", alias="heatmapStatisticContinuous"
    )
    heatmap_stat_discrete: Literal["mode", "identity", "length"] = Field(
        default="mode", alias="heatmapStatisticDiscrete"
    )
    heatmap_text_rel_size: float = Field(default=1.0, gt=0.0, alias="heatmapDisplayValueRelativeTextSize")
    heatmap_legend: bool = Field(default=False, alias="heatmapLegend")

    # Additional tables
    frequency_tables: bool = Field(default=False, alias="frequencyTables")
    frequency_tables_max_distinct: int = Field(
        default=10, ge=1, le=200, alias="frequencyTablesMaximumDistinctValues"
    )
    stem_and_leaf: bool = Field(default=False, alias="stemAndLeaf")
    stem_and_leaf_scale: float = Field(default=1.0, gt=0.0, le=200.0, alias="stemAndLeafScale")

    # Wrapper plot sizing options (matching R descriptivesWrapper.R)
    plot_width: int = Field(default=480, ge=100, le=2400, alias="plotWidth")
    plot_height: int = Field(default=320, ge=100, le=2400, alias="plotHeight")

    @model_validator(mode="before")
    @classmethod
    def _coerce_qml_envelope(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        out = unwrap_jasp_float(dict(data))
        raw_vars = out.get("variables")
        if (
            isinstance(raw_vars, dict)
            and "types" in raw_vars
            and "variables.types" not in out
            and "variables_types" not in out
        ):
            t_raw = raw_vars.get("types")
            if isinstance(t_raw, list):
                out["variables.types"] = [str(t) for t in t_raw]
            elif isinstance(t_raw, str):
                out["variables.types"] = [t_raw]
        # Back-compat alias `mean` -> `meanArithmetic`
        if "mean" in out and "meanArithmetic" not in out and "mean_arithmetic" not in out:
            out["meanArithmetic"] = out["mean"]
        return out

    @field_validator("variables", "variables_types", mode="before")
    @classmethod
    def _v_str_list(cls, v: Any) -> list[str]:
        return _coerce_str_list(v)

    @field_validator(
        "split_by",
        "pareto_add_count_variable",
        "density_plot_separate",
        "heatmap_horizontal_axis",
        "heatmap_vertical_axis",
        mode="before",
    )
    @classmethod
    def _v_single_str(cls, v: Any) -> str:
        return _coerce_single_str(v)

    @field_validator("percentile_values", mode="before")
    @classmethod
    def _v_percentiles(cls, v: Any) -> list[float]:
        return _coerce_percentiles(v)

    @field_validator("quantiles_type", mode="before")
    @classmethod
    def _v_qtype(cls, v: Any) -> Any:
        return int(v) if v is not None else 7

    @field_validator("dist_corr_manual_bins", mode="before")
    @classmethod
    def _v_manual_bins(cls, v: Any) -> Any:
        return int(round(float(v))) if v is not None else 30

    @field_validator(
        "mean_ci_level",
        "sd_ci_level",
        "variance_ci_level",
        "qq_plot_ci_level",
        "pareto_plot_rule_ci",
        "scatter_plot_regression_ci_level",
        mode="before",
    )
    @classmethod
    def _v_ci_level(cls, v: Any) -> Any:
        return _normalize_ci_level(v)


# ── Helpers for Column Types, Split Levels, and Series Extraction ────────────


def _infer_measure_type(series: pl.Series) -> VarMeasureType:
    dt = series.dtype
    if dt.is_float() or dt.is_integer():
        return "scale"
    if dt == pl.String:
        return "unstructured"
    return "nominal"


def _resolve_var_types(
    data: jasp.Dataset,
    variables: list[str],
    declared_types: list[str],
) -> list[VarMeasureType]:
    resolved: list[VarMeasureType] = []
    for idx, var in enumerate(variables):
        raw = declared_types[idx].lower() if idx < len(declared_types) else ""
        if raw in ("scale", "ordinal", "nominal", "unstructured"):
            resolved.append(raw)  # type: ignore[arg-type]
        else:
            try:
                m = data.column_meta(var).measure
                if m in ("scale", "ordinal", "nominal", "unstructured"):
                    resolved.append(m)  # type: ignore[arg-type]
                    continue
            except Exception:
                pass
            s = data.select([var]).scan_polars().head(0).collect().get_column(var)
            resolved.append(_infer_measure_type(s))
    return resolved


def _ordered_levels(series: pl.Series) -> list[str]:
    """Return ordered unique non-null, non-NaN level strings (honoring Polars Enum categories)."""
    dt = series.dtype
    if isinstance(dt, pl.Enum):
        return [str(c) for c in dt.categories.to_list()]
    clean = series.drop_nulls()
    if clean.dtype.is_float():
        clean = clean.filter(~clean.is_nan())
    if isinstance(dt, pl.Categorical):
        vals = clean.cast(pl.String).unique().sort().to_list()
        return [str(v) for v in vals]
    if clean.dtype.is_float() or clean.dtype.is_integer():
        vals = clean.unique().sort().to_list()
        return [str(v) for v in vals]
    vals = clean.cast(pl.String).unique().sort().to_list()
    return [str(v) for v in vals]


def _ordered_levels_for_col(view: jasp.Dataset | jasp.DatasetView, col: str) -> list[str]:
    """Extract canonical JASP factor level order from a `jasp-table-v3` column."""
    series = view.select([col]).to_polars().get_column(col)
    return jasp.factor_levels(series, observed_only=False)


def _filter_valid_split(df: pl.DataFrame, split_by: str) -> pl.DataFrame:
    if not split_by or split_by not in df.schema:
        return df
    expr = pl.col(split_by).is_not_null()
    if df.schema[split_by].is_float():
        expr = expr & (~pl.col(split_by).is_nan())
    return df.filter(expr)


def _filter_split_level(df: pl.DataFrame, split_by: str, level: str | None) -> pl.DataFrame:
    if not split_by or level is None:
        return df
    return _filter_valid_split(df, split_by).filter(pl.col(split_by).cast(pl.String) == level)


def _drop_null_and_nan(df: pl.DataFrame, cols: Sequence[str]) -> pl.DataFrame:
    out = df.drop_nulls(subset=list(cols))
    for c in cols:
        if c in out.schema and out.schema[c].is_float():
            out = out.filter(~pl.col(c).is_nan())
    return out


def _fmt_freq_scale_val(val: float) -> str:
    if math.isfinite(val) and float(val).is_integer():
        return str(int(val))
    return str(val)


def _extract_scale_array(series: pl.Series) -> tuple[np.ndarray, int, int, bool]:
    """Return `(finite_arr, valid_count, missing_count, has_nonfinite)`."""
    n_total = len(series)
    if n_total == 0:
        return (np.array([], dtype=np.float64), 0, 0, False)
    casted = series.cast(pl.Float64, strict=False)
    non_null = casted.drop_nulls().to_numpy()
    arr = np.asarray(non_null, dtype=np.float64)
    is_nan = np.isnan(arr)
    arr_no_nan = arr[~is_nan]
    has_inf = bool(np.any(np.isinf(arr_no_nan)))
    valid = len(arr_no_nan)
    missing = n_total - valid
    return (arr_no_nan, valid, missing, has_inf)


def _extract_discrete_values(
    series: pl.Series,
    *,
    level_order: list[str] | None = None,
) -> tuple[list[str], int, int, list[str], np.ndarray | None]:
    """Return `(clean_str_vals, valid_count, missing_count, ordered_levels, ordinal_numeric_vals)`."""
    n_total = len(series)
    levels = level_order if level_order is not None else _ordered_levels(series)
    clean_s = series.drop_nulls()
    if clean_s.dtype.is_float():
        clean_s = clean_s.filter(~clean_s.is_nan())
    valid = len(clean_s)
    missing = n_total - valid
    # Preserve numeric values if the ordinal column is numeric-coded (for exact numeric IQR/quantiles)
    num_vals: np.ndarray | None = None
    if clean_s.dtype.is_float() or clean_s.dtype.is_integer():
        num_vals = clean_s.cast(pl.Float64).to_numpy()
    str_vals = [str(v) for v in clean_s.cast(pl.String).to_list()]
    return (str_vals, valid, missing, levels, num_vals)


# ── Cached @jasp.step Workers ────────────────────────────────────────────────


class VarSummaryResult(BaseModel):
    """Compact summary statistics + footnote flags for one `(variable, split_level)` cell."""

    var: str
    var_type: VarMeasureType
    level: str | None = None
    stats: dict[str, Any] = Field(default_factory=dict)
    identical_footnote: bool = False
    empty_set_footnote: bool = False
    multimodal_footnote: bool = False
    geom_harm_nonpos_footnote: bool = False
    ordinal_qtype_footnote: bool = False
    nominal_footnote: bool = False


@jasp.step
def compute_variable_summary(
    sub: jasp.DatasetView,
    var: str,
    var_type: VarMeasureType,
    split_by: str,
    level: str | None,
    # Pass only the exact active option knobs affecting this summary (inactive ones normalized to None/False)
    want_valid: bool,
    want_missing: bool,
    want_mode: bool,
    want_median: bool,
    want_mean: bool,
    want_se_mean: bool,
    want_mean_geom: bool,
    want_mean_harm: bool,
    want_mean_ci: bool,
    mean_ci_level: float | None,
    mean_ci_method: MeanCiMethod | None,
    want_sd: bool,
    want_sd_ci: bool,
    sd_ci_level: float | None,
    sd_ci_method: SpreadCiMethod | None,
    want_cv: bool,
    want_mad: bool,
    want_mad_robust: bool,
    want_iqr: bool,
    want_var: bool,
    want_var_ci: bool,
    var_ci_level: float | None,
    var_ci_method: SpreadCiMethod | None,
    want_skew: bool,
    want_kurt: bool,
    want_range: bool,
    want_min: bool,
    want_max: bool,
    want_quartiles: bool,
    want_eq_groups: bool,
    eq_groups_n: int | None,
    want_percentiles: bool,
    percentile_values: tuple[float, ...] | None,
    qtype: int | None,
    want_sum: bool,
) -> VarSummaryResult:
    res = VarSummaryResult(var=var, var_type=var_type, level=level)
    out = res.stats

    # Pure lazy Polars fast path for Unstructured Text (Valid/Missing only) and Nominal
    # columns when Mode is not requested — zero `.to_list()` or full-column materialization!
    if var_type == "unstructured" or (var_type == "nominal" and not want_mode):
        lf = sub.scan_polars()
        if split_by and level is not None:
            lf = lf.filter(
                pl.col(split_by).is_not_null() & (pl.col(split_by).cast(pl.String) == level)
            )
        counts = lf.select(
            pl.len().alias("_n"),
            pl.col(var).null_count().alias("_m"),
        ).collect()
        n_total = int(counts["_n"][0])
        missing = int(counts["_m"][0])
        valid = n_total - missing
        if want_valid:
            out["valid"] = valid
        if want_missing:
            out["missing"] = missing
        return res

    df = sub.to_polars()
    global_levels = _ordered_levels_for_col(sub, var) if var_type != "scale" else None

    if split_by and level is not None:
        df = _filter_split_level(df, split_by, level)
    col = df.get_column(var)

    eff_qtype = qtype if qtype is not None else 7

    if var_type == "scale":
        arr, valid, missing, has_inf = _extract_scale_array(col)
        finite = arr[np.isfinite(arr)] if has_inf else arr
        if want_valid:
            out["valid"] = valid
        if want_missing:
            out["missing"] = missing

        all_identical = valid > 0 and bool(np.all(arr == arr[0]))
        is_const_finite = valid > 0 and (not has_inf) and bool(np.all(finite == finite[0]))
        res.identical_footnote = all_identical and (want_skew or want_kurt)
        res.empty_set_footnote = (want_min or want_max) and valid == 0
        res.geom_harm_nonpos_footnote = (
            (want_mean_geom or want_mean_harm) and valid > 0 and bool(np.any(arr <= 0.0))
        )

        if want_median:
            out["median"] = r_quantile_scalar(arr, 0.5, qtype=eff_qtype) if valid > 0 else math.nan
        if want_mean:
            if valid == 0:
                out["mean"] = math.nan
            elif has_inf:
                has_pos = bool(np.any(arr == np.inf))
                has_neg = bool(np.any(arr == -np.inf))
                out["mean"] = math.nan if (has_pos and has_neg) else (math.inf if has_pos else -math.inf)
            else:
                out["mean"] = safe_mean(arr)
        if want_se_mean:
            if valid < 2 or has_inf:
                out["se_mean"] = math.nan
            elif is_const_finite:
                out["se_mean"] = 0.0
            else:
                out["se_mean"] = safe_std(arr, ddof=1) / math.sqrt(valid)
        if want_mean_geom:
            out["mean_geom"] = geometric_mean(arr) if valid > 0 else math.nan
        if want_mean_harm:
            out["mean_harm"] = harmonic_mean(arr) if valid > 0 else math.nan

        if want_mean_ci:
            assert mean_ci_level is not None and mean_ci_method is not None
            lo, hi = (
                mean_ci(
                    finite,
                    ci_level=mean_ci_level,
                    method=mean_ci_method,
                )
                if valid > 0 and not has_inf
                else (math.nan, math.nan)
            )
            out["mean_ci_ub"] = hi
            out["mean_ci_lb"] = lo
        if want_sd:
            if valid < 2 or has_inf:
                out["sd"] = math.nan
            elif is_const_finite:
                out["sd"] = 0.0
            else:
                out["sd"] = safe_std(arr, ddof=1)
        if want_sd_ci:
            assert sd_ci_level is not None and sd_ci_method is not None
            lo, hi = (
                sd_ci(
                    finite,
                    ci_level=sd_ci_level,
                    method=sd_ci_method,
                )
                if valid > 0 and not has_inf
                else (math.nan, math.nan)
            )
            out["sd_ci_ub"] = hi
            out["sd_ci_lb"] = lo
        if want_cv:
            if valid >= 2 and not has_inf:
                if is_const_finite:
                    out["cv"] = 0.0 if float(arr[0]) != 0.0 else math.nan
                else:
                    mu = safe_mean(arr)
                    out["cv"] = safe_std(arr, ddof=1) / mu if mu != 0.0 else math.nan
            else:
                out["cv"] = math.nan
        if want_mad or want_mad_robust:
            m_raw, m_rob = mad_stats(arr) if valid > 0 else (math.nan, math.nan)
            if want_mad:
                out["mad"] = m_raw
            if want_mad_robust:
                out["mad_robust"] = m_rob
        if want_iqr:
            if valid > 0:
                q75, q25 = r_quantile(arr, [0.75, 0.25], qtype=eff_qtype).tolist()
                with np.errstate(invalid="ignore"):
                    out["iqr"] = float(q75 - q25)
            else:
                out["iqr"] = math.nan
        if want_var:
            if valid < 2 or has_inf:
                out["variance"] = math.nan
            elif is_const_finite:
                out["variance"] = 0.0
            else:
                out["variance"] = safe_var(arr, ddof=1)
        if want_var_ci:
            assert var_ci_level is not None and var_ci_method is not None
            lo, hi = (
                variance_ci(
                    finite,
                    ci_level=var_ci_level,
                    method=var_ci_method,
                )
                if valid > 0 and not has_inf
                else (math.nan, math.nan)
            )
            out["var_ci_ub"] = hi
            out["var_ci_lb"] = lo
        if want_skew:
            out["skewness"] = skewness_spss(finite) if not has_inf else math.nan
            out["se_skewness"] = ses_spss(valid)
        if want_kurt:
            out["kurtosis"] = kurtosis_spss(finite) if not has_inf else math.nan
            out["se_kurtosis"] = sek_spss(valid)
        if want_range:
            if valid == 0:
                out["range"] = math.nan
            elif is_const_finite:
                out["range"] = 0.0
            else:
                lo_v, hi_v = float(np.min(arr)), float(np.max(arr))
                if math.isinf(lo_v) and math.isinf(hi_v) and lo_v == hi_v:
                    out["range"] = math.nan
                else:
                    with np.errstate(invalid="ignore"):
                        out["range"] = float(hi_v - lo_v)
        if want_min:
            out["min"] = float(np.min(arr)) if valid > 0 else float("inf")
        if want_max:
            out["max"] = float(np.max(arr)) if valid > 0 else float("-inf")
        if want_quartiles:
            if valid > 0:
                q1, q2, q3 = r_quantile(arr, [0.25, 0.5, 0.75], qtype=eff_qtype).tolist()
                out["q1"], out["q2"], out["q3"] = q1, q2, q3
            else:
                out["q1"] = out["q2"] = out["q3"] = math.nan
        if want_eq_groups and eq_groups_n is not None:
            probs = [i / eq_groups_n for i in range(1, eq_groups_n)]
            qs = r_quantile(arr, probs, qtype=eff_qtype).tolist() if valid > 0 else [math.nan] * len(probs)
            for i, qv in enumerate(qs, start=1):
                out[f"eg_{i}"] = qv
        if want_percentiles and percentile_values is not None:
            probs = [p / 100.0 for p in percentile_values]
            qs = r_quantile(arr, probs, qtype=eff_qtype).tolist() if valid > 0 else [math.nan] * len(probs)
            for p_val, qv in zip(percentile_values, qs):
                out[f"pc_{p_val:g}"] = qv
        if want_sum:
            if valid == 0:
                out["sum"] = 0.0
            elif has_inf:
                has_pos = bool(np.any(arr == np.inf))
                has_neg = bool(np.any(arr == -np.inf))
                out["sum"] = math.nan if (has_pos and has_neg) else (math.inf if has_pos else -math.inf)
            else:
                out["sum"] = float(np.sum(arr))
        return res

    # Ordinal or Nominal
    str_vals, valid, missing, levels, _ = _extract_discrete_values(
        col, level_order=global_levels
    )
    if want_valid:
        out["valid"] = valid
    if want_missing:
        out["missing"] = missing

    if want_mode:
        m_val, n_modes = compute_mode_discrete(str_vals, level_order=levels)
        out["mode"] = m_val
        res.multimodal_footnote = n_modes > 1

    if var_type == "ordinal":
        wants_any_q = (
            want_median or want_iqr or want_quartiles or want_eq_groups or want_percentiles
        )
        res.ordinal_qtype_footnote = wants_any_q and eff_qtype not in (1, 3)
        ord_qtype = ordinal_quantile_type(eff_qtype)
        # Map values to 1-based ordinal rank in `levels`
        rank_map = {lv: i + 1 for i, lv in enumerate(levels)}
        ranks = np.array([rank_map[s] for s in str_vals if s in rank_map], dtype=np.float64)

        if want_median:
            out["median"] = ordinal_quantile(ranks, levels, [0.5], qtype=ord_qtype)[0]
        if want_iqr:
            if len(ranks) > 0:
                q75, q25 = r_quantile(ranks, [0.75, 0.25], qtype=ord_qtype).tolist()
                iqr_val = float(q75 - q25)
                out["iqr"] = int(round(iqr_val)) if iqr_val.is_integer() else iqr_val
            else:
                out["iqr"] = None
        if want_min:
            out["min"] = levels[int(ranks.min()) - 1] if len(ranks) > 0 else None
        if want_max:
            out["max"] = levels[int(ranks.max()) - 1] if len(ranks) > 0 else None
        if want_quartiles:
            q1, q2, q3 = ordinal_quantile(ranks, levels, [0.25, 0.5, 0.75], qtype=ord_qtype)
            out["q1"], out["q2"], out["q3"] = q1, q2, q3
        if want_eq_groups and eq_groups_n is not None:
            probs = [i / eq_groups_n for i in range(1, eq_groups_n)]
            qs = ordinal_quantile(ranks, levels, probs, qtype=ord_qtype)
            for i, qv in enumerate(qs, start=1):
                out[f"eg_{i}"] = qv
        if want_percentiles and percentile_values is not None:
            probs = [p / 100.0 for p in percentile_values]
            qs = ordinal_quantile(ranks, levels, probs, qtype=ord_qtype)
            for p_val, qv in zip(percentile_values, qs):
                out[f"pc_{p_val:g}"] = qv
    return res


@jasp.step
def compute_continuous_mode_step(
    sub: jasp.DatasetView,
    var: str,
    split_by: str,
    level: str | None,
) -> dict[str, Any]:
    df = sub.to_polars()
    if split_by and level is not None:
        df = _filter_split_level(df, split_by, level)
    arr, valid, _, has_inf = _extract_scale_array(df.get_column(var))
    if valid == 0 or has_inf:
        return {"mode": math.nan, "multimodal": False}
    if valid == 1:
        return {"mode": float(arr[0]), "multimodal": False}
    m_val, n_modes = compute_mode_continuous(arr)
    return {"mode": m_val, "multimodal": n_modes > 1}


@jasp.step
def compute_shapiro_wilk_step(
    sub: jasp.DatasetView,
    var: str,
    split_by: str,
    level: str | None,
) -> dict[str, Any]:
    df = sub.to_polars()
    if split_by and level is not None:
        df = _filter_split_level(df, split_by, level)
    arr, valid, _, has_inf = _extract_scale_array(df.get_column(var))
    all_identical = valid > 0 and bool(np.all(arr == arr[0]))
    if has_inf:
        return {"shapiro_w": math.nan, "shapiro_p": math.nan, "identical": all_identical}
    w_stat, p_val = shapiro_wilk(arr)
    return {"shapiro_w": w_stat, "shapiro_p": p_val, "identical": all_identical}


@jasp.step
def compute_frequency_table(
    sub: jasp.DatasetView,
    var: str,
    var_type: VarMeasureType,
    split_by: str,
    split_levels: tuple[str, ...],
    max_distinct: int,
) -> dict[str, Any]:
    """Compute Official JASP frequency table rows (all variable types, combined split levels)."""
    df = _filter_valid_split(sub.to_polars(), split_by)
    if var_type != "scale":
        global_levels = _ordered_levels_for_col(sub, var)
        distinct_obs = len(global_levels)
    else:
        arr_all, _, _, _ = _extract_scale_array(df.get_column(var))
        uniq_vals = np.unique(arr_all)
        global_levels = [_fmt_freq_scale_val(v) for v in uniq_vals.tolist()]
        distinct_obs = len(global_levels)

    if distinct_obs > max_distinct:
        return {"skipped": True, "distinct": distinct_obs, "max_distinct": max_distinct, "rows": []}

    iter_levels: list[str | None] = list(split_levels) if split_by else [None]
    rows: list[dict[str, Any]] = []
    for lvl in iter_levels:
        sub_df = _filter_split_level(df, split_by, lvl) if (split_by and lvl is not None) else df
        col = sub_df.get_column(var)
        n_total = len(col)
        if var_type != "scale":
            str_vals, valid, missing, _, _ = _extract_discrete_values(col, level_order=global_levels)
            lvl_list = global_levels
        else:
            arr_s, valid, missing, _ = _extract_scale_array(col)
            str_vals = [_fmt_freq_scale_val(v) for v in arr_s.tolist()]
            lvl_list = [_fmt_freq_scale_val(v) for v in np.unique(arr_s).tolist()]

        counts: dict[str, int] = {lv: 0 for lv in lvl_list}
        for s in str_vals:
            counts[s] = counts.get(s, 0) + 1

        cum = 0.0
        for lv in lvl_list:
            c = counts.get(lv, 0)
            pct = (100.0 * c / n_total) if n_total > 0 else math.nan
            if valid > 0:
                vpct = 100.0 * c / valid
                cum += vpct
                cpct = min(100.0, cum)
            else:
                vpct = math.nan
                cpct = math.nan
            row_r: dict[str, Any] = {
                "level": lv,
                "freq": c,
                "percent": pct,
                "valid_percent": vpct,
                "cum_percent": cpct,
            }
            if split_by:
                row_r["factor"] = str(lvl)
            rows.append(row_r)

        miss_row: dict[str, Any] = {
            "level": "Missing",
            "freq": missing,
            "percent": (100.0 * missing / n_total) if n_total > 0 else math.nan,
            "valid_percent": None,
            "cum_percent": None,
        }
        tot_row: dict[str, Any] = {
            "level": "Total",
            "freq": n_total,
            "percent": 100.0,
            "valid_percent": None,
            "cum_percent": None,
        }
        if split_by:
            miss_row["factor"] = ""
            tot_row["factor"] = ""
        rows.append(miss_row)
        rows.append(tot_row)

    return {"skipped": False, "rows": rows}


@jasp.step(
    cache="never",
    max_rows=50_000,
    limit_id="descriptives_bootstrap_ci",
    title="Bootstrap confidence intervals",
)
def _guard_bootstrap_ci(sub: jasp.DatasetView) -> None:
    return None


@jasp.step(
    cache="always",
    max_rows=50_000,
    limit_id="descriptives_bootstrap_ci",
    title="Bootstrap confidence intervals",
)
def compute_bootstrap_ci_stat(
    sub: jasp.DatasetView,
    var: str,
    split_by: str,
    level: str | None,
    stat_kind: Literal["mean", "sd", "var"],
    ci_level: float,
    n_boot: int,
) -> tuple[float, float]:
    df = sub.to_polars()
    if split_by and level is not None:
        df = _filter_split_level(df, split_by, level)
    arr, valid, _, has_inf = _extract_scale_array(df.get_column(var))
    finite = arr[np.isfinite(arr)] if has_inf else arr
    if valid <= 0 or has_inf:
        return (math.nan, math.nan)
    seed_tag = f"{stat_kind}:{var}:{level or ''}"
    if stat_kind == "mean":
        return mean_ci(
            finite,
            ci_level=ci_level,
            method="bootstrap",
            n_boot=n_boot,
            seed_tag=seed_tag,
        )
    if stat_kind == "sd":
        return sd_ci(
            finite,
            ci_level=ci_level,
            method="bootstrap",
            n_boot=n_boot,
            seed_tag=seed_tag,
        )
    return variance_ci(
        finite,
        ci_level=ci_level,
        method="bootstrap",
        n_boot=n_boot,
        seed_tag=seed_tag,
    )


@jasp.step(
    cache="never",
    max_rows=50_000,
    limit_id="descriptives_stem_and_leaf",
    title="Stem and leaf",
)
def _guard_stem_and_leaf(sub: jasp.DatasetView) -> None:
    return None


@jasp.step(
    max_rows=50_000,
    limit_id="descriptives_stem_and_leaf",
    title="Stem and leaf",
)
def compute_stem_and_leaf(
    sub: jasp.DatasetView,
    var: str,
    split_by: str,
    level: str | None,
    scale: float,
) -> dict[str, Any]:
    df = sub.to_polars()
    if split_by and level is not None:
        df = _filter_split_level(df, split_by, level)
    arr, _, _, _ = _extract_scale_array(df.get_column(var))
    finite = arr[np.isfinite(arr)]
    if len(finite) < 2:
        return {
            "error": "A stem and leaf table could not be made because there are fewer than 2 non-missing observations",
            "rows": [],
            "footnote": "",
        }
    rows_raw, footnote = stem_and_leaf(finite, scale=scale)
    return {
        "error": None,
        "rows": [{"stem": s, "sep": "|", "leaf": lf} for s, lf in rows_raw],
        "footnote": footnote,
    }


@jasp.step
def compute_association_table(
    sub: jasp.DatasetView,
    scale_vars: tuple[str, ...],
    split_by: str,
    level: str | None,
    kind: Literal["covariance", "correlation"],
    use: AssociationUse,
) -> dict[str, Any]:
    df = sub.to_polars()
    if split_by and level is not None:
        df = _filter_split_level(df, split_by, level)
    cols = []
    for v in scale_vars:
        s = df.get_column(v).cast(pl.Float64, strict=False)
        cols.append(s.fill_null(math.nan).to_numpy())
    data_mat = np.column_stack([np.asarray(c, dtype=np.float64) for c in cols]) if cols else np.empty((0, 0))
    complete_count = int(np.sum(np.all(np.isfinite(data_mat), axis=1))) if data_mat.size > 0 else 0
    mat = association_matrix(cols, kind=kind, use=use)
    return {
        "matrix": mat.tolist(),
        "complete_count": complete_count,
        "has_na": bool(np.any(np.isnan(mat))),
    }


# ── Cached Plot Steps (with row guards where individual observations are plotted) ──


@jasp.step
def build_dist_plot_step(
    sub: jasp.DatasetView,
    var: str,
    var_type: VarMeasureType,
    split_by: str,
    level: str | None,
    display_density: bool | None,
    rugs: bool | None,
    bin_width_type: str | None,
    manual_bins: int | None,
    plot_width: int = 440,
    plot_height: int = 300,
) -> dict[str, Any]:
    df = sub.to_polars()
    global_levels = _ordered_levels_for_col(sub, var) if var_type != "scale" else None
    if split_by and level is not None:
        df = _filter_split_level(df, split_by, level)
    col = df.get_column(var)
    if var_type == "scale":
        arr, valid, _, has_inf = _extract_scale_array(col)
        if has_inf:
            return {"error": f"Variable '{sub.display_name(var)}' contains infinite values."}
        if valid < 3:
            return {"error": f"Variable '{sub.display_name(var)}' has fewer than 3 valid observations."}
        chart, capped_fd = distribution_histogram(
            arr,
            sub.display_name(var),
            display_density=bool(display_density),
            rugs=bool(rugs),
            bin_width_type=bin_width_type or "sturges",
            manual_bins=manual_bins if manual_bins is not None else 30,
            width=plot_width,
            height=plot_height,
        )
        return {"chart": chart, "capped_fd": capped_fd}

    str_vals, valid, _, levels, _ = _extract_discrete_values(col, level_order=global_levels)
    if valid < 3:
        return {"error": f"Variable '{sub.display_name(var)}' has fewer than 3 valid observations."}
    chart = distribution_barplot(
        str_vals,
        sub.display_name(var),
        level_order=levels,
        width=plot_width,
        height=plot_height,
    )
    return {"chart": chart, "capped_fd": False}


@jasp.step(
    cache="never",
    max_rows=50_000,
    max_cols=10,
    limit_id="descriptives_corr_plot",
    title="Correlation plot",
)
def _guard_corr_matrix(sub_scale: jasp.DatasetView) -> None:
    return None


@jasp.step(
    max_rows=50_000,
    limit_id="descriptives_corr_plot",
    title="Correlation plot",
)
def build_corr_matrix_plot_step(
    sub: jasp.DatasetView,
    scale_vars: tuple[str, ...],
    split_by: str,
    level: str | None,
    display_density: bool,
    rugs: bool,
    bin_width_type: str,
    manual_bins: int | None,
) -> dict[str, Any]:
    df = sub.to_polars()
    if split_by and level is not None:
        df = _filter_split_level(df, split_by, level)
    cols: dict[str, np.ndarray] = {}
    decoded_vars: list[str] = []
    for v in scale_vars:
        label = sub.display_name(v)
        decoded_vars.append(label)
        arr = df.get_column(v).cast(pl.Float64, strict=False).fill_null(math.nan).to_numpy()
        cols[label] = arr
    chart = correlation_matrix_plot(
        cols,
        decoded_vars,
        display_density=display_density,
        rugs=rugs,
        bin_width_type=bin_width_type,
        manual_bins=manual_bins if manual_bins is not None else 30,
    )
    return {"chart": chart}


def _build_boxplot_impl(
    sub: jasp.DatasetView,
    var: str,
    split_by: str,
    show_box: bool,
    show_violin: bool,
    show_jitter: bool,
    label_outliers: bool,
    use_color_palette: bool,
    color_palette: str | None,
    qtype: int,
    plot_width: int = 460,
    plot_height: int = 320,
) -> dict[str, Any]:
    if not (show_box or show_violin or show_jitter):
        return {"error": "Plotting is not possible: No plot type selected!"}
    df = _filter_valid_split(sub.to_polars(include_row_id=True), split_by)
    y_s = df.get_column(var).cast(pl.Float64, strict=False)
    non_null_y = y_s.drop_nulls()
    if bool(non_null_y.is_infinite().any()):
        return {"error": f"Plotting not possible: Variable '{sub.display_name(var)}' contains infinite values."}
    rids = df.get_column("__row_id").to_list()
    try:
        if split_by:
            group_order = _ordered_levels_for_col(sub, split_by)
            g_s = df.get_column(split_by).cast(pl.String)
            clean = (
                pl.DataFrame({"_row_id": rids, "y": y_s, "g": g_s})
                .drop_nulls()
                .filter(pl.col("y").is_finite())
            )
            if clean.height < (2 if show_violin else 1):
                return {"error": f"Plotting not possible: Variable '{sub.display_name(var)}' has too few observations."}
            y_np = clean.get_column("y").to_numpy()
            g_list = clean.get_column("g").to_list()
            if show_violin:
                for g_val in set(g_list):
                    gv = y_np[np.array([x == g_val for x in g_list], dtype=bool)]
                    if len(gv) < 2 or float(np.ptp(gv)) == 0.0:
                        return {
                            "error": (
                                f"Plotting not possible: Variable '{sub.display_name(var)}' has fewer than 2 "
                                "observations or zero variance in at least one group."
                            )
                        }
            chart = boxplot_chart(
                g_list,
                y_np,
                row_ids=clean.get_column("_row_id").to_list(),
                group_order=group_order,
                group_label=sub.display_name(split_by),
                value_label=sub.display_name(var),
                show_box=show_box,
                show_violin=show_violin,
                show_jitter=show_jitter,
                label_outliers=label_outliers,
                use_color_palette=use_color_palette,
                color_palette=color_palette or "colorblind",
                qtype=qtype,
                width=plot_width,
                height=plot_height,
            )
            return {"chart": chart}

        clean = pl.DataFrame({"_row_id": rids, "y": y_s}).drop_nulls().filter(pl.col("y").is_finite())
        if clean.height < (2 if show_violin else 1):
            return {"error": f"Plotting not possible: Variable '{sub.display_name(var)}' has too few observations."}
        y_np = clean.get_column("y").to_numpy()
        if show_violin and float(np.ptp(y_np)) == 0.0:
            return {"error": f"Plotting not possible: Variable '{sub.display_name(var)}' has zero variance."}
        chart = boxplot_chart(
            ["Total"] * clean.height,
            y_np,
            row_ids=clean.get_column("_row_id").to_list(),
            group_order=["Total"],
            group_label="Total",
            value_label=sub.display_name(var),
            show_box=show_box,
            show_violin=show_violin,
            show_jitter=show_jitter,
            label_outliers=label_outliers,
            use_color_palette=use_color_palette,
            color_palette=color_palette or "colorblind",
            qtype=qtype,
            width=plot_width,
            height=plot_height,
        )
        return {"chart": chart}
    except ValueError as exc:
        return {"error": str(exc)}


@jasp.step
def build_boxplot_summary_step(
    sub: jasp.DatasetView,
    var: str,
    split_by: str,
    show_box: bool,
    show_violin: bool,
    label_outliers: bool,
    use_color_palette: bool,
    color_palette: str | None,
    qtype: int,
    plot_width: int = 460,
    plot_height: int = 320,
) -> dict[str, Any]:
    """Summary boxplot / violin (no jitter points — O(1) marks, unlimited rows)."""
    return _build_boxplot_impl(
        sub,
        var,
        split_by,
        show_box,
        show_violin,
        False,
        label_outliers,
        use_color_palette,
        color_palette,
        qtype,
        plot_width,
        plot_height,
    )


@jasp.step(
    cache="never",
    max_rows=50_000,
    limit_id="descriptives_box_jitter",
    title="Box plot with jitter points",
)
def _guard_boxplot_jitter(sub: jasp.DatasetView) -> None:
    return None


@jasp.step(
    max_rows=50_000,
    limit_id="descriptives_box_jitter",
    title="Box plot with jitter points",
)
def build_boxplot_jitter_step(
    sub: jasp.DatasetView,
    var: str,
    split_by: str,
    show_box: bool,
    show_violin: bool,
    label_outliers: bool,
    use_color_palette: bool,
    color_palette: str | None,
    qtype: int,
    plot_width: int = 460,
    plot_height: int = 320,
) -> dict[str, Any]:
    """Boxplot with raw observation-level jitter points (guarded at 50k rows)."""
    return _build_boxplot_impl(
        sub,
        var,
        split_by,
        show_box,
        show_violin,
        True,
        label_outliers,
        use_color_palette,
        color_palette,
        qtype,
        plot_width,
        plot_height,
    )


@jasp.step
def build_interval_plot_step(
    sub: jasp.DatasetView,
    var: str,
    split_by: str,
) -> dict[str, Any]:
    df = _filter_valid_split(sub.to_polars(), split_by)
    y_s = df.get_column(var).cast(pl.Float64, strict=False)
    if bool(y_s.drop_nulls().is_infinite().any()):
        return {"error": f"Plotting not possible: Variable '{sub.display_name(var)}' contains infinite values."}
    if split_by:
        group_order = _ordered_levels_for_col(sub, split_by)
        clean = pl.DataFrame({"y": y_s, "g": df.get_column(split_by).cast(pl.String)}).drop_nulls()
        clean = clean.filter(pl.col("y").is_finite())
        if clean.height < 1:
            return {"error": f"Variable '{sub.display_name(var)}' has no finite observations."}
        chart = interval_plot_chart(
            clean.get_column("g").to_list(),
            clean.get_column("y").to_numpy(),
            group_order=group_order,
            group_label=sub.display_name(split_by),
            value_label=sub.display_name(var),
        )
        return {"chart": chart}
    clean = pl.DataFrame({"y": y_s}).drop_nulls().filter(pl.col("y").is_finite())
    if clean.height < 1:
        return {"error": f"Variable '{sub.display_name(var)}' has no finite observations."}
    chart = interval_plot_chart(
        ["Total"] * clean.height,
        clean.get_column("y").to_numpy(),
        group_order=["Total"],
        group_label="Total",
        value_label=sub.display_name(var),
    )
    return {"chart": chart}


@jasp.step(
    cache="never",
    max_rows=100_000,
    limit_id="descriptives_qq_plot",
    title="Q-Q plot",
)
def _guard_qq_plot(sub: jasp.DatasetView) -> None:
    return None


@jasp.step(
    max_rows=100_000,
    limit_id="descriptives_qq_plot",
    title="Q-Q plot",
)
def build_qq_plot_step(
    sub: jasp.DatasetView,
    var: str,
    split_by: str,
    level: str | None,
    ci_level: float | None,
) -> dict[str, Any]:
    df = sub.to_polars(include_row_id=True)
    if split_by and level is not None:
        df = _filter_split_level(df, split_by, level)
    y_s = df.get_column(var).cast(pl.Float64, strict=False)
    if bool(y_s.drop_nulls().is_infinite().any()):
        return {"error": f"Plotting not possible: Variable '{sub.display_name(var)}' contains infinite values."}
    clean = (
        df.select(["__row_id", pl.col(var).cast(pl.Float64, strict=False).alias("y")])
        .drop_nulls()
        .filter(pl.col("y").is_finite())
    )
    if clean.height < 2:
        return {
            "error": f"Plotting not possible: Variable '{sub.display_name(var)}' has fewer than 2 valid observations."
        }
    chart = jg.qq_plot(
        clean.get_column("y").to_numpy(),
        row_ids=clean.get_column("__row_id").to_list(),
        y_label="Standardized sample quantiles",
        standardize=True,
        ci_level=ci_level,
        selectable=True,
    )
    return {"chart": chart}


@jasp.step(
    cache="never",
    max_rows=5_000,
    limit_id="descriptives_dot_plot",
    title="Dot plot",
)
def _guard_dot_plot(sub: jasp.DatasetView) -> None:
    return None


@jasp.step(
    max_rows=5_000,
    limit_id="descriptives_dot_plot",
    title="Dot plot",
)
def build_dot_plot_step(
    sub: jasp.DatasetView,
    var: str,
    var_type: VarMeasureType,
    split_by: str,
    level: str | None,
) -> dict[str, Any]:
    df = sub.to_polars(include_row_id=True)
    global_levels = _ordered_levels_for_col(sub, var) if var_type != "scale" else None
    if split_by and level is not None:
        df = _filter_split_level(df, split_by, level)
    if var_type == "scale":
        clean = (
            df.select(["__row_id", pl.col(var).cast(pl.Float64, strict=False).alias("x")])
            .drop_nulls()
            .filter(pl.col("x").is_finite())
        )
        if clean.height == 0:
            return {"error": "No non-missing values!"}
        chart = dot_plot(
            clean.get_column("x").to_numpy(),
            sub.display_name(var),
            is_scale=True,
            row_ids=clean.get_column("__row_id").to_list(),
        )
        return {"chart": chart}
    clean = _drop_null_and_nan(df.select(["__row_id", pl.col(var).alias("x")]), ["x"])
    if clean.height == 0:
        return {"error": "No non-missing values!"}
    chart = dot_plot(
        clean.get_column("x").cast(pl.String).to_list(),
        sub.display_name(var),
        is_scale=False,
        row_ids=clean.get_column("__row_id").to_list(),
        level_order=global_levels,
    )
    return {"chart": chart}


@jasp.step(
    cache="never",
    max_rows=50_000,
    max_cols=8,
    limit_id="descriptives_scatter_plot",
    title="Scatter plots",
)
def _guard_scatter_plots(sub_scale: jasp.DatasetView) -> None:
    return None


@jasp.step(
    max_rows=50_000,
    limit_id="descriptives_scatter_plot",
    title="Scatter plot",
)
def build_scatter_plot_step(
    sub: jasp.DatasetView,
    v1: str,
    v2: str,
    split_by: str,
    show_legend: bool,
    add_regression: bool,
    regression_type: str | None,
    add_ci: bool,
    ci_level: float | None,
    plot_above: str,
    plot_right: str,
    color_palette: str | None = "colorblind",
) -> dict[str, Any]:
    df = _filter_valid_split(sub.to_polars(include_row_id=True), split_by)
    x_raw = df.get_column(v1).cast(pl.Float64, strict=False)
    y_raw = df.get_column(v2).cast(pl.Float64, strict=False)
    if bool(x_raw.drop_nulls().is_infinite().any()) or bool(y_raw.drop_nulls().is_infinite().any()):
        return {"error": f"Plotting not possible: '{sub.display_name(v1)}' or '{sub.display_name(v2)}' contains infinite values."}
    cols = [
        pl.col("__row_id"),
        pl.col(v1).cast(pl.Float64, strict=False).alias("x"),
        pl.col(v2).cast(pl.Float64, strict=False).alias("y"),
    ]
    group_order: list[str] | None = None
    if split_by:
        group_order = _ordered_levels_for_col(sub, split_by)
        cols.append(pl.col(split_by).cast(pl.String).alias("g"))
    clean = df.select(cols).drop_nulls().filter(pl.col("x").is_finite() & pl.col("y").is_finite())
    if clean.height < 2:
        return {"error": f"Plotting not possible: fewer than 2 complete observations for '{sub.display_name(v1)}' and '{sub.display_name(v2)}'."}
    chart = scatter_plot_chart(
        clean.get_column("x").to_numpy(),
        clean.get_column("y").to_numpy(),
        row_ids=clean.get_column("__row_id").to_list(),
        groups=clean.get_column("g").to_list() if split_by else None,
        group_order=group_order,
        x_label=sub.display_name(v1),
        y_label=sub.display_name(v2),
        group_label=sub.display_name(split_by) if split_by else None,
        show_legend=show_legend,
        add_regression=add_regression,
        regression_type=regression_type or "linear",
        add_ci=add_ci,
        ci_level=ci_level if ci_level is not None else 0.95,
        plot_above=plot_above,
        plot_right=plot_right,
        color_palette=color_palette or "colorblind",
    )
    return {"chart": chart}


@jasp.step
def build_pie_chart_step(
    sub: jasp.DatasetView,
    var: str,
    split_by: str,
    level: str | None,
    color_palette: str = "colorblind",
    plot_width: int = 420,
    plot_height: int = 320,
) -> dict[str, Any]:
    df = sub.to_polars()
    global_levels = _ordered_levels_for_col(sub, var)
    if split_by and level is not None:
        df = _filter_split_level(df, split_by, level)
    str_vals, valid, _, levels, _ = _extract_discrete_values(
        df.get_column(var), level_order=global_levels
    )
    if valid < 3:
        return {"error": f"Plotting not possible: Variable '{sub.display_name(var)}' has fewer than 3 valid observations."}
    chart = pie_chart(
        str_vals,
        sub.display_name(var),
        level_order=levels,
        color_palette=color_palette,
        width=plot_width,
        height=plot_height,
    )
    return {"chart": chart}


@jasp.step
def build_pareto_plot_step(
    sub: jasp.DatasetView,
    var: str,
    count_var: str,
    split_by: str,
    level: str | None,
    show_rule: bool,
    rule_ci: float | None,
    shift_line: bool,
    tilt_labels: bool,
    plot_width: int = 480,
    plot_height: int = 320,
) -> dict[str, Any]:
    if count_var and count_var == var:
        return {"error": "The variable used for counts must be different from the variable used for categories."}
    df = sub.to_polars()
    if split_by and level is not None:
        df = _filter_split_level(df, split_by, level)
    if count_var:
        cnt_dt = df.schema[count_var]
        cnt_expr = (
            pl.col(count_var).cast(pl.String).cast(pl.Float64, strict=False)
            if isinstance(cnt_dt, (pl.Categorical, pl.Enum, pl.String))
            else pl.col(count_var).cast(pl.Float64, strict=False)
        )
        clean_raw = _drop_null_and_nan(
            df.select([pl.col(var).alias("cat_raw"), cnt_expr.alias("cnt")]),
            ["cat_raw", "cnt"],
        )
        if bool(clean_raw.get_column("cnt").is_infinite().any()):
            return {"error": f"Plotting not possible: Count variable '{sub.display_name(count_var)}' contains infinite values."}
        clean = clean_raw.select(
            [pl.col("cat_raw").cast(pl.String).alias("cat"), pl.col("cnt")]
        ).filter(pl.col("cnt").is_finite())
        if clean.height < 1:
            return {"error": f"Plotting not possible: fewer than 1 valid observation for '{sub.display_name(var)}'."}
        agg = clean.group_by("cat", maintain_order=True).agg(pl.col("cnt").sum())
        cats = agg.get_column("cat").to_list()
        cnts = agg.get_column("cnt").to_list()
    else:
        clean_raw = _drop_null_and_nan(df.select([pl.col(var).alias("cat_raw")]), ["cat_raw"])
        clean = clean_raw.select([pl.col("cat_raw").cast(pl.String).alias("cat")])
        if clean.height < 2:
            return {"error": f"Plotting not possible: fewer than 2 valid observations for '{sub.display_name(var)}'."}
        agg = clean.group_by("cat", maintain_order=True).len(name="cnt")
        cats = agg.get_column("cat").to_list()
        cnts = [float(c) for c in agg.get_column("cnt").to_list()]

    try:
        chart = pareto_plot_chart(
            cats,
            cnts,
            variable_name=sub.display_name(var),
            show_rule=show_rule,
            rule_ci=rule_ci if rule_ci is not None else 0.80,
            shift_line=shift_line,
            tilt_labels=tilt_labels,
            width=plot_width,
            height=plot_height,
        )
        return {"chart": chart}
    except ValueError as exc:
        return {"error": str(exc)}


@jasp.step
def build_likert_plot_step(
    sub: jasp.DatasetView,
    cat_vars: tuple[str, ...],
    split_by: str,
    level: str | None,
    font_size: str,
    color_palette: str = "colorblind",
) -> dict[str, Any]:
    df = sub.to_polars()
    global_levels = {v: _ordered_levels_for_col(sub, v) for v in cat_vars}
    if split_by and level is not None:
        df = _filter_split_level(df, split_by, level)

    first_levels = global_levels[cat_vars[0]]
    if len(first_levels) < 2:
        return {"error": "Items must have 2 or more levels!"}
    if not all(len(global_levels[v]) == len(first_levels) for v in cat_vars):
        return {"error": "All categorical variables must have the same number of levels!"}

    item_pcts: dict[str, list[float]] = {}
    for v in cat_vars:
        str_vals, valid, _, v_levels, _ = _extract_discrete_values(
            df.get_column(v), level_order=global_levels[v]
        )
        if valid < 2:
            return {"error": f"Plotting not possible: Variable '{sub.display_name(v)}' has fewer than 2 observations."}
        cnts = {lv: 0 for lv in v_levels}
        for s in str_vals:
            cnts[s] = cnts.get(s, 0) + 1
        item_pcts[sub.display_name(v)] = [100.0 * cnts[lv] / valid for lv in v_levels]

    try:
        chart = likert_plot_chart(
            item_pcts, first_levels, font_size=font_size, color_palette=color_palette
        )
        return {"chart": chart}
    except ValueError as exc:
        return {"error": str(exc)}


@jasp.step
def build_custom_freq_plot_step(
    sub: jasp.DatasetView,
    var: str,
    var_type: VarMeasureType,
    split_by: str,
    level: str | None,
    separate_var: str,
    scale_type: str | None,
    hist_position: str | None,
    cat_type: str | None,
    transparency: float,
    color_palette: str | None = "colorblind",
) -> dict[str, Any]:
    df = sub.to_polars()
    global_levels = _ordered_levels_for_col(sub, var) if var_type != "scale" else None
    sep_order = _ordered_levels_for_col(sub, separate_var) if separate_var else None
    if split_by and level is not None:
        df = _filter_split_level(df, split_by, level)
    cols = [pl.col(var).alias("v")]
    keep_cols = ["v"]
    if separate_var:
        cols.append(pl.col(separate_var).alias("sep"))
        keep_cols.append("sep")
    clean = _drop_null_and_nan(df.select(cols), keep_cols)
    if var_type == "scale":
        clean_num = clean.with_columns(pl.col("v").cast(pl.Float64, strict=False)).drop_nulls(subset=["v"])
        if bool(clean_num.get_column("v").is_infinite().any()):
            return {"error": f"Plotting not possible: Variable '{sub.display_name(var)}' contains infinite values."}
        clean = clean_num.filter(pl.col("v").is_finite())
        vals: Any = clean.get_column("v").to_numpy()
    else:
        vals = clean.get_column("v").cast(pl.String).to_list()
    sep_vals = clean.get_column("sep").cast(pl.String).to_list() if separate_var else None
    try:
        chart = custom_frequency_plot(
            vals,
            sub.display_name(var),
            is_scale=(var_type == "scale"),
            separator=sep_vals,
            separator_name=sub.display_name(separate_var) if separate_var else "",
            sep_order=sep_order,
            scale_type=scale_type or "density",
            hist_position=hist_position or "stack",
            cat_type=cat_type or "count",
            transparency=transparency,
            level_order=global_levels,
            color_palette=color_palette or "colorblind",
        )
        return {"chart": chart}
    except ValueError as exc:
        return {"error": str(exc)}


@jasp.step
def build_heatmap_plot_step(
    sub: jasp.DatasetView,
    var: str,
    var_type: VarMeasureType,
    horiz_var: str,
    vert_var: str,
    split_by: str,
    level: str | None,
    stat: str,
    display_value: bool,
    text_rel_size: float | None,
    aspect_ratio: float,
    show_legend: bool,
    color_palette: str = "colorblind",
) -> dict[str, Any]:
    df = sub.to_polars()
    x_order = _ordered_levels_for_col(sub, horiz_var)
    y_order = _ordered_levels_for_col(sub, vert_var)
    val_order = _ordered_levels_for_col(sub, var) if var_type != "scale" else None
    if split_by and level is not None:
        df = _filter_split_level(df, split_by, level)
    clean = _drop_null_and_nan(
        df.select(
            [
                pl.col(horiz_var).alias("h"),
                pl.col(vert_var).alias("v"),
                pl.col(var).alias("val"),
            ]
        ),
        ["h", "v", "val"],
    )
    if var_type == "scale":
        clean = (
            clean.with_columns(pl.col("val").cast(pl.Float64, strict=False))
            .drop_nulls(subset=["val"])
            .filter(pl.col("val").is_finite())
        )
        vals: list[Any] = clean.get_column("val").to_list()
    else:
        vals = clean.get_column("val").cast(pl.String).to_list()
    try:
        chart = tile_heatmap_chart(
            clean.get_column("h").cast(pl.String).to_list(),
            clean.get_column("v").cast(pl.String).to_list(),
            vals,
            x_order=x_order,
            y_order=y_order,
            value_order=val_order,
            x_label=sub.display_name(horiz_var),
            y_label=sub.display_name(vert_var),
            value_label=sub.display_name(var),
            is_scale=(var_type == "scale"),
            stat=stat,
            display_value=display_value,
            text_rel_size=(text_rel_size if text_rel_size is not None else 1.0),
            aspect_ratio=aspect_ratio,
            show_legend=show_legend,
            color_palette=color_palette,
        )
        return {"chart": chart}
    except ValueError as exc:
        return {"error": str(exc)}


# ── Main Table Assembly ──────────────────────────────────────────────────────


def _selected_stat_defs(opts: DescriptivesOptions) -> list[tuple[str, str, str, str | None]]:
    """Ordered `(stat_key, display_label, semantic_col_type, overtitle)` matching Official `Descriptives` table."""
    defs: list[tuple[str, str, str, str | None]] = []
    if opts.valid:
        defs.append(("valid", "Valid", "int", None))
    if opts.missing:
        defs.append(("missing", "Missing", "int", None))
    if opts.mode:
        defs.append(("mode", "Mode", "mixed", None))
    if opts.median:
        defs.append(("median", "Median", "mixed", None))
    if opts.mean_arithmetic:
        defs.append(("mean", "Mean (arithmetic)", "number", None))
    if opts.se_mean:
        defs.append(("se_mean", "Std. Error of A. Mean", "number", None))
    if opts.mean_ci:
        pct = f"{round(opts.mean_ci_level * 100.0, 3):g}"
        if opts.transposed:
            ot = f"{pct}% Confidence Interval Mean"
            defs.append(("mean_ci_lb", "Lower", "number", ot))
            defs.append(("mean_ci_ub", "Upper", "number", ot))
        else:
            defs.append(("mean_ci_lb", f"{pct}% CI A. Mean Lower", "number", None))
            defs.append(("mean_ci_ub", f"{pct}% CI A. Mean Upper", "number", None))
    if opts.mean_geometric:
        defs.append(("mean_geom", "Mean (geometric)", "number", None))
    if opts.mean_harmonic:
        defs.append(("mean_harm", "Mean (harmonic)", "number", None))
    if opts.sd:
        defs.append(("sd", "Std. Deviation", "number", None))
    if opts.sd_ci:
        pct = f"{round(opts.sd_ci_level * 100.0, 3):g}"
        if opts.transposed:
            ot = f"{pct}% Confidence Interval Std. Dev."
            defs.append(("sd_ci_lb", "Lower", "number", ot))
            defs.append(("sd_ci_ub", "Upper", "number", ot))
        else:
            defs.append(("sd_ci_lb", f"{pct}% CI Std. Dev. Lower", "number", None))
            defs.append(("sd_ci_ub", f"{pct}% CI Std. Dev. Upper", "number", None))
    if opts.coefficient_of_variation:
        defs.append(("cv", "Coefficient of variation", "number", None))
    if opts.mad:
        defs.append(("mad", "MAD", "number", None))
    if opts.mad_robust:
        defs.append(("mad_robust", "MAD robust", "number", None))
    if opts.iqr:
        defs.append(("iqr", "IQR", "number", None))
    if opts.variance:
        defs.append(("variance", "Variance", "number", None))
    if opts.variance_ci:
        pct = f"{round(opts.variance_ci_level * 100.0, 3):g}"
        if opts.transposed:
            ot = f"{pct}% Confidence Interval Variance"
            defs.append(("var_ci_lb", "Lower", "number", ot))
            defs.append(("var_ci_ub", "Upper", "number", ot))
        else:
            defs.append(("var_ci_lb", f"{pct}% CI Variance Lower", "number", None))
            defs.append(("var_ci_ub", f"{pct}% CI Variance Upper", "number", None))
    if opts.skewness:
        defs.append(("skewness", "Skewness", "number", None))
        defs.append(("se_skewness", "Std. Error of Skewness", "number", None))
    if opts.kurtosis:
        defs.append(("kurtosis", "Kurtosis", "number", None))
        defs.append(("se_kurtosis", "Std. Error of Kurtosis", "number", None))
    if opts.shapiro_wilk_test:
        defs.append(("shapiro_w", "Shapiro-Wilk", "number", None))
        defs.append(("shapiro_p", "P-value of Shapiro-Wilk", "pvalue", None))
    if opts.range:
        defs.append(("range", "Range", "number", None))
    if opts.minimum:
        defs.append(("min", "Minimum", "mixed", None))
    if opts.maximum:
        defs.append(("max", "Maximum", "mixed", None))
    if opts.quartiles:
        defs.append(("q1", "25th percentile", "mixed", None))
        defs.append(("q2", "50th percentile", "mixed", None))
        defs.append(("q3", "75th percentile", "mixed", None))
    if opts.quantiles_for_equal_groups:
        n_eq = opts.quantiles_for_equal_groups_number
        for i in range(1, n_eq):
            pct = round(100.0 * i / n_eq, 2)
            lbl = f"{pct:g}th percentile"
            defs.append((f"eg_{i}", lbl, "mixed", None))
    if opts.percentiles:
        for p_val in opts.percentile_values:
            defs.append((f"pc_{p_val:g}", f"{p_val:g}th percentile", "mixed", None))
    if opts.sum:
        defs.append(("sum", "Sum", "number", None))
    return defs


def _fmt_string_cell(val: Any) -> Any:
    if val is None:
        return None
    if isinstance(val, str):
        return val
    if isinstance(val, bool):
        return str(val)
    if isinstance(val, int):
        return val
    if isinstance(val, float):
        if math.isnan(val):
            return "NaN"
        if math.isinf(val):
            return "Inf" if val > 0 else "-Inf"
        return val
    return str(val)


def _emit_main_table(
    report: jasp.Report,
    data: jasp.Dataset,
    opts: DescriptivesOptions,
    summaries: list[VarSummaryResult],
    stat_defs: list[tuple[str, str, str, str | None]],
    n_missing_split: int = 0,
) -> None:
    footnotes: list[dict[str, Any]] = []
    if n_missing_split > 0 and opts.split_by.strip():
        footnotes.append(
            {
                "id": "split_missing",
                "text": (
                    f"Excluded {n_missing_split} rows from the analysis that correspond to the "
                    f"missing values of the split-by variable {data.display_name(opts.split_by.strip())}"
                ),
            }
        )
    if any(s.identical_footnote for s in summaries):
        footnotes.append({"id": "identical", "text": "All values are identical."})
    if any(s.empty_set_footnote for s in summaries):
        footnotes.append(
            {
                "id": "empty_set",
                "text": "Infimum (minimum) of an empty set is ∞, supremum (maximum) of an empty set is -∞.",
            }
        )
    multimodal_vars = list(
        dict.fromkeys(data.display_name(s.var) for s in summaries if s.multimodal_footnote)
    )
    if multimodal_vars:
        has_nom_ord = any(
            s.multimodal_footnote and s.var_type in ("nominal", "ordinal") for s in summaries
        )
        has_scale = any(s.multimodal_footnote and s.var_type == "scale" for s in summaries)
        parts = [f"Multiple modes were detected in {', '.join(multimodal_vars)}."]
        if has_nom_ord:
            parts.append(
                "For nominal and ordinal data, only the first of the tied modes is reported."
            )
        if has_scale:
            parts.append(
                "For scale data, the mode corresponding to the highest estimated density is reported."
            )
        parts.append("We recommend visualizing the data to check for multimodality.")
        footnotes.append({"id": "multimodal", "text": " ".join(parts)})
    if any(s.geom_harm_nonpos_footnote for s in summaries):
        footnotes.append(
            {
                "id": "geom_harm_nonpos",
                "text": (
                    "Geometric and harmonic means are defined only for strictly positive variables, "
                    "but the data contain some non-positive values."
                ),
            }
        )
    if any(s.ordinal_qtype_footnote for s in summaries):
        footnotes.append(
            {
                "id": "ordinal_qtype",
                "text": "For ordinal variables, quantile type 3 was used because the selected type is not supported.",
            }
        )

    wants_split = bool(opts.split_by)

    if not opts.transposed:
        # JASP default: statistics as rows, variables (or variable x split level) as columns
        columns: list[jasp.TableColumn] = [jasp.TableColumn(key="stat", label="", type="string")]
        col_keys: list[tuple[str, VarSummaryResult]] = []
        for idx, s in enumerate(summaries):
            ck = f"c_{idx}"
            col_keys.append((ck, s))
            col_type: Literal["number", "string"] = "number" if s.var_type == "scale" else "string"
            if wants_split:
                columns.append(
                    jasp.TableColumn(
                        key=ck,
                        label=str(s.level or ""),
                        overtitle=data.display_name(s.var),
                        type=col_type,
                    )
                )
            else:
                columns.append(
                    jasp.TableColumn(
                        key=ck,
                        label=data.display_name(s.var),
                        type=col_type,
                    )
                )

        rows: list[dict[str, Any]] = []
        for skey, slabel, _, _ in stat_defs:
            row: dict[str, Any] = {"stat": slabel}
            for ck, s in col_keys:
                val = s.stats.get(skey)
                row[ck] = val if s.var_type == "scale" else _fmt_string_cell(val)
            rows.append(row)

        report.table(
            "descriptives_main",
            "Descriptive Statistics",
            columns=columns,
            rows=rows,
            footnotes=footnotes,
        )
        return

    # Non-transposed (`descriptivesTableTransposed: true`): variables as rows, stats as columns
    any_non_scale = any(s.var_type != "scale" for s in summaries)
    columns_t: list[jasp.TableColumn] = [
        jasp.TableColumn(key="variable", label="Variable", type="string", combineAbove=wants_split)
    ]
    if wants_split:
        columns_t.append(
            jasp.TableColumn(key="level", label=data.display_name(opts.split_by), type="string")
        )
    for skey, slabel, stype, overtitle in stat_defs:
        eff_type: Literal["string", "int", "number", "pvalue"]
        if stype == "mixed":
            eff_type = "string" if any_non_scale else "number"
        elif stype == "int":
            eff_type = "int"
        elif stype == "pvalue":
            eff_type = "pvalue"
        else:
            eff_type = "number"
        columns_t.append(
            jasp.TableColumn(key=skey, label=slabel, type=eff_type, overtitle=overtitle)
        )

    rows_t: list[dict[str, Any]] = []
    for s in summaries:
        row_t: dict[str, Any] = {"variable": data.display_name(s.var)}
        if wants_split:
            row_t["level"] = str(s.level or "")
        for skey, _, stype, _ in stat_defs:
            val = s.stats.get(skey)
            if stype == "mixed" and any_non_scale:
                row_t[skey] = val if s.var_type == "scale" else _fmt_string_cell(val)
            else:
                row_t[skey] = val
        rows_t.append(row_t)

    report.table(
        "descriptives_main",
        "Descriptive Statistics",
        columns=columns_t,
        rows=rows_t,
        footnotes=footnotes,
    )


# ── Main @jasp.analysis Entry Point ──────────────────────────────────────────


@jasp.analysis("Descriptives")
def descriptives(data: jasp.Dataset, opts: DescriptivesOptions) -> jasp.Report:
    """Complete NEO Python port of Official `jaspDescriptives::Descriptives`."""
    report = jasp.Report()

    if opts.percentiles and any(
        (not math.isfinite(p) or p < 0.0 or p > 100.0) for p in opts.percentile_values
    ):
        report.callout(
            "percentiles_error",
            "Error in Percentiles, all values should >=0 and <=100",
            level="error",
            title="Descriptive Statistics",
        )
        return report

    stat_defs = _selected_stat_defs(opts)

    if not opts.variables:
        # Clean empty preview table before user assigns variables
        if not opts.transposed:
            report.table(
                "descriptives_main",
                "Descriptive Statistics",
                columns=[jasp.TableColumn(key="stat", label="", type="string")],
                rows=[{"stat": lbl} for _, lbl, _, _ in stat_defs],
            )
        else:
            cols = [jasp.TableColumn(key="variable", label="Variable", type="string")]
            for skey, slabel, stype, overtitle in stat_defs:
                ct = "number" if stype == "mixed" else stype
                cols.append(
                    jasp.TableColumn(key=skey, label=slabel, type=ct, overtitle=overtitle)  # type: ignore[arg-type]
                )
            report.table("descriptives_main", "Descriptive Statistics", columns=cols, rows=[])
        return report

    var_types = _resolve_var_types(data, opts.variables, opts.variables_types)
    scale_vars = [v for v, t in zip(opts.variables, var_types) if t == "scale"]
    cat_vars = [v for v, t in zip(opts.variables, var_types) if t in ("nominal", "ordinal")]

    split_by = opts.split_by.strip()
    split_levels: list[str | None]
    n_missing_split = 0
    if split_by:
        split_view = data.select([split_by])
        split_s = split_view.to_polars().get_column(split_by)
        n_missing_split = int(split_s.null_count())
        if split_s.dtype.is_float():
            n_missing_split += int(split_s.drop_nulls().is_nan().sum())
        lvls = _ordered_levels_for_col(split_view, split_by)
        if not lvls:
            report.callout(
                "split_empty",
                f"Splitting variable '{data.display_name(split_by)}' contains no valid levels.",
                level="warning",
                title="Empty Split Variable",
            )
            return report
        split_levels = list(lvls)
    else:
        split_levels = [None]

    # 1. Main Descriptive Statistics Table (column-granular cached steps)
    want_boot_mean = opts.mean_ci and opts.mean_ci_method == "bootstrap"
    want_boot_sd = opts.sd_ci and opts.sd_ci_method == "bootstrap"
    want_boot_var = opts.variance_ci and opts.variance_ci_method == "bootstrap"
    needs_boot = bool(scale_vars) and (want_boot_mean or want_boot_sd or want_boot_var)
    bootstrap_allowed = False
    if needs_boot:
        with report.optional("bootstrap_ci_lim", title="Bootstrap Confidence Intervals"):
            _guard_bootstrap_ci(data.select([scale_vars[0]]))
            bootstrap_allowed = True

    summaries: list[VarSummaryResult] = []
    pct_tuple = tuple(opts.percentile_values)
    for var, vtype in zip(opts.variables, var_types):
        jasp.check_cancelled()
        proj_cols = [var, split_by] if split_by else [var]
        sub = data.select(proj_cols)
        is_scale = vtype == "scale"
        is_ord = vtype == "ordinal"
        is_cat = vtype in ("nominal", "ordinal")
        want_mean_ci_an = is_scale and opts.mean_ci and not want_boot_mean
        want_sd_ci_an = is_scale and opts.sd_ci and not want_boot_sd
        want_var_ci_an = is_scale and opts.variance_ci and not want_boot_var
        want_q_any = (is_scale or is_ord) and (
            opts.median
            or opts.iqr
            or opts.quartiles
            or opts.quantiles_for_equal_groups
            or opts.percentiles
        )
        for lvl in split_levels:
            summary = compute_variable_summary(
                sub,
                var,
                vtype,
                split_by,
                lvl,
                opts.valid,
                opts.missing,
                (opts.mode if is_cat else False),
                (opts.median if (is_scale or is_ord) else False),
                (opts.mean_arithmetic if is_scale else False),
                (opts.se_mean if is_scale else False),
                (opts.mean_geometric if is_scale else False),
                (opts.mean_harmonic if is_scale else False),
                want_mean_ci_an,
                (opts.mean_ci_level if want_mean_ci_an else None),
                (opts.mean_ci_method if want_mean_ci_an else None),
                (opts.sd if is_scale else False),
                want_sd_ci_an,
                (opts.sd_ci_level if want_sd_ci_an else None),
                (opts.sd_ci_method if want_sd_ci_an else None),
                (opts.coefficient_of_variation if is_scale else False),
                (opts.mad if is_scale else False),
                (opts.mad_robust if is_scale else False),
                (opts.iqr if (is_scale or is_ord) else False),
                (opts.variance if is_scale else False),
                want_var_ci_an,
                (opts.variance_ci_level if want_var_ci_an else None),
                (opts.variance_ci_method if want_var_ci_an else None),
                (opts.skewness if is_scale else False),
                (opts.kurtosis if is_scale else False),
                (opts.range if is_scale else False),
                (opts.minimum if (is_scale or is_ord) else False),
                (opts.maximum if (is_scale or is_ord) else False),
                (opts.quartiles if (is_scale or is_ord) else False),
                (opts.quantiles_for_equal_groups if (is_scale or is_ord) else False),
                (
                    opts.quantiles_for_equal_groups_number
                    if ((is_scale or is_ord) and opts.quantiles_for_equal_groups)
                    else None
                ),
                (opts.percentiles if (is_scale or is_ord) else False),
                (pct_tuple if ((is_scale or is_ord) and opts.percentiles) else None),
                (opts.quantiles_type if want_q_any else None),
                (opts.sum if is_scale else False),
            )
            extra_stats: dict[str, Any] = {}
            extra_updates: dict[str, Any] = {}
            if is_scale and opts.mode:
                m_res = compute_continuous_mode_step(sub, var, split_by, lvl)
                extra_stats["mode"] = m_res["mode"]
                if m_res["multimodal"]:
                    extra_updates["multimodal_footnote"] = True
            if is_scale and opts.shapiro_wilk_test:
                sw_res = compute_shapiro_wilk_step(sub, var, split_by, lvl)
                extra_stats["shapiro_w"] = sw_res["shapiro_w"]
                extra_stats["shapiro_p"] = sw_res["shapiro_p"]
                if sw_res["identical"]:
                    extra_updates["identical_footnote"] = True
            if is_scale and needs_boot and bootstrap_allowed:
                if want_boot_mean:
                    lo, hi = compute_bootstrap_ci_stat(
                        sub,
                        var,
                        split_by,
                        lvl,
                        "mean",
                        opts.mean_ci_level,
                        opts.ci_bootstrap_samples,
                    )
                    extra_stats["mean_ci_lb"], extra_stats["mean_ci_ub"] = lo, hi
                if want_boot_sd:
                    lo, hi = compute_bootstrap_ci_stat(
                        sub,
                        var,
                        split_by,
                        lvl,
                        "sd",
                        opts.sd_ci_level,
                        opts.ci_bootstrap_samples,
                    )
                    extra_stats["sd_ci_lb"], extra_stats["sd_ci_ub"] = lo, hi
                if want_boot_var:
                    lo, hi = compute_bootstrap_ci_stat(
                        sub,
                        var,
                        split_by,
                        lvl,
                        "var",
                        opts.variance_ci_level,
                        opts.ci_bootstrap_samples,
                    )
                    extra_stats["var_ci_lb"], extra_stats["var_ci_ub"] = lo, hi
            if extra_stats or extra_updates:
                summary = summary.model_copy(
                    update={"stats": {**summary.stats, **extra_stats}, **extra_updates}
                )
            summaries.append(summary)
    _emit_main_table(report, data, opts, summaries, stat_defs, n_missing_split=n_missing_split)

    # 2. Association Matrices (Covariance & Correlation — requires >1 scale variable)
    for assoc_kind, enabled, title_base in (
        ("covariance", opts.covariance, "Covariance"),
        ("correlation", opts.correlation, "Correlation"),
    ):
        if enabled and len(scale_vars) > 1:
            proj = list(scale_vars) + ([split_by] if split_by else [])
            sub_assoc = data.select(proj)
            for l_idx, lvl in enumerate(split_levels):
                res_a = compute_association_table(
                    sub_assoc,
                    tuple(scale_vars),
                    split_by,
                    lvl,
                    assoc_kind,
                    opts.association_matrix_use,
                )
                t_title = f"{title_base} — {lvl}" if lvl is not None else title_base
                if opts.association_matrix_use == "complete.obs" and res_a["complete_count"] == 0:
                    report.callout(
                        f"assoc_err_{assoc_kind}_{l_idx}",
                        "Association cannot be computed due to missing values. Try a different 'Use' setting.",
                        level="error",
                        title=t_title,
                    )
                    continue
                mat = res_a["matrix"]
                cols_a = [jasp.TableColumn(key="var", label="", type="string")] + [
                    jasp.TableColumn(key=f"v_{j}", label=data.display_name(v), type="number")
                    for j, v in enumerate(scale_vars)
                ]
                rows_a = []
                for i, v in enumerate(scale_vars):
                    r_a: dict[str, Any] = {"var": data.display_name(v)}
                    for j in range(len(scale_vars)):
                        r_a[f"v_{j}"] = mat[i][j]
                    rows_a.append(r_a)
                footnotes_a = (
                    [
                        {
                            "id": "assoc_missing",
                            "text": "Some associations cannot be computed due to missing values. Try a different 'Use' setting.",
                        }
                    ]
                    if res_a["has_na"]
                    else []
                )
                report.table(
                    f"assoc_{assoc_kind}_{l_idx}",
                    t_title,
                    columns=cols_a,
                    rows=rows_a,
                    footnotes=footnotes_a,
                )

    # 3. Frequency Tables (all variables with global distinct count <= max_distinct; split levels combined)
    if opts.frequency_tables:
        split_levels_tuple = tuple(str(lvl) for lvl in split_levels if lvl is not None)
        omitted_vars: list[str] = []
        emitted_freq = 0
        for v_idx, (var, vtype) in enumerate(zip(opts.variables, var_types)):
            if vtype == "unstructured":
                continue
            proj_cols = [var, split_by] if split_by else [var]
            sub = data.select(proj_cols)
            ft = compute_frequency_table(
                sub,
                var,
                vtype,
                split_by,
                split_levels_tuple,
                opts.frequency_tables_max_distinct,
            )
            var_disp = data.display_name(var)
            if ft["skipped"]:
                omitted_vars.append(var_disp)
                continue
            emitted_freq += 1
            cols_f: list[jasp.TableColumn] = []
            if split_by:
                cols_f.append(
                    jasp.TableColumn(
                        key="factor",
                        label=data.display_name(split_by),
                        type="string",
                        combineAbove=True,
                    )
                )
            cols_f.extend(
                [
                    jasp.TableColumn(key="level", label=var_disp, type="string"),
                    jasp.TableColumn(key="freq", label="Frequency", type="int"),
                    jasp.TableColumn(key="percent", label="Percent", type="number"),
                    jasp.TableColumn(key="valid_percent", label="Valid Percent", type="number"),
                    jasp.TableColumn(key="cum_percent", label="Cumulative Percent", type="number"),
                ]
            )
            report.table(
                f"freq_{v_idx}",
                f"Frequencies for {var_disp}",
                columns=cols_f,
                rows=ft["rows"],
            )

        if omitted_vars:
            if emitted_freq > 0:
                if len(omitted_vars) == 1:
                    omit_msg = (
                        f"{omitted_vars[0]} has more than "
                        f"{opts.frequency_tables_max_distinct} distinct values and is omitted."
                    )
                else:
                    omit_msg = (
                        f"The following variables have more than "
                        f"{opts.frequency_tables_max_distinct} distinct values and are omitted: "
                        f"{', '.join(omitted_vars)}."
                    )
                report.callout("freq_omitted", omit_msg, level="info", title="Frequency Tables")
            else:
                cols_dummy: list[jasp.TableColumn] = []
                if split_by:
                    cols_dummy.append(
                        jasp.TableColumn(
                            key="factor",
                            label=data.display_name(split_by),
                            type="string",
                            combineAbove=True,
                        )
                    )
                cols_dummy.extend(
                    [
                        jasp.TableColumn(key="level", label="", type="string"),
                        jasp.TableColumn(key="freq", label="Frequency", type="int"),
                        jasp.TableColumn(key="percent", label="Percent", type="number"),
                        jasp.TableColumn(key="valid_percent", label="Valid Percent", type="number"),
                        jasp.TableColumn(key="cum_percent", label="Cumulative Percent", type="number"),
                    ]
                )
                report.table(
                    "freq_dummy",
                    "Frequencies",
                    columns=cols_dummy,
                    rows=[],
                    footnotes=[
                        {
                            "id": "freq_all_omitted",
                            "text": f"All variables have more than {opts.frequency_tables_max_distinct} distinct values",
                        }
                    ],
                )

    # 4. Stem and Leaf Tables (scale variables — guarded at 50k rows)
    if opts.stem_and_leaf and scale_vars:
        with report.optional("stem_lim", title="Stem and Leaf"):
            _guard_stem_and_leaf(data.select([scale_vars[0]]))
            for v_idx, var in enumerate(scale_vars):
                proj_cols = [var, split_by] if split_by else [var]
                sub = data.select(proj_cols)
                for l_idx, lvl in enumerate(split_levels):
                    sl = compute_stem_and_leaf(sub, var, split_by, lvl, opts.stem_and_leaf_scale)
                    t_title = (
                        f"Stem and Leaf — {data.display_name(var)} ({lvl})"
                        if lvl is not None
                        else f"Stem and Leaf — {data.display_name(var)}"
                    )
                    if sl["error"]:
                        report.callout(
                            f"stem_err_{v_idx}_{l_idx}",
                            sl["error"],
                            level="warning",
                            title=t_title,
                        )
                    else:
                        report.table(
                            f"stem_{v_idx}_{l_idx}",
                            t_title,
                            columns=[
                                jasp.TableColumn(key="stem", label="Stem", type="string"),
                                jasp.TableColumn(key="sep", label="", type="string"),
                                jasp.TableColumn(key="leaf", label="Leaf", type="string"),
                            ],
                            rows=sl["rows"],
                            footnotes=[{"id": "decimal", "text": sl["footnote"]}],
                        )

    # 5. Distribution Plots (all structured variables; unstructured text skipped)
    if opts.distribution_plots:
        for v_idx, (var, vtype) in enumerate(zip(opts.variables, var_types)):
            if vtype == "unstructured":
                continue
            jasp.check_cancelled()
            proj_cols = [var, split_by] if split_by else [var]
            sub = data.select(proj_cols)
            dist_w = 440 if vtype == "scale" else 460
            dist_h = 300 if vtype == "scale" else 320
            for l_idx, lvl in enumerate(split_levels):
                out = build_dist_plot_step(
                    sub,
                    var,
                    vtype,
                    split_by,
                    lvl,
                    (opts.dist_corr_density if vtype == "scale" else None),
                    (opts.dist_corr_rug_marks if vtype == "scale" else None),
                    (opts.dist_corr_bin_width_type if vtype == "scale" else None),
                    (
                        opts.dist_corr_manual_bins
                        if (vtype == "scale" and opts.dist_corr_bin_width_type == "manual")
                        else None
                    ),
                    dist_w,
                    dist_h,
                )
                p_title = (
                    f"Distribution — {data.display_name(var)} ({lvl})"
                    if lvl is not None
                    else f"Distribution — {data.display_name(var)}"
                )
                if "error" in out:
                    report.callout(f"dist_err_{v_idx}_{l_idx}", out["error"], level="warning", title=p_title)
                else:
                    caption = (
                        "Freedman-Diaconis bin count was capped at 10,000 bins."
                        if out.get("capped_fd")
                        else None
                    )
                    report.plot(
                        f"dist_{v_idx}_{l_idx}",
                        p_title,
                        out["chart"],
                        caption=caption,
                        width=dist_w,
                        height=dist_h,
                    )

    # 6. Correlation Matrix Plots (requires >1 scale variable — guarded at 50k rows and 10 scale vars)
    if opts.correlation_plots and len(scale_vars) > 1:
        with report.optional("corr_mat_lim", title="Correlation Plot"):
            _guard_corr_matrix(data.select(list(scale_vars)))
            proj = list(scale_vars) + ([split_by] if split_by else [])
            sub_c = data.select(proj)
            for l_idx, lvl in enumerate(split_levels):
                p_title = f"Correlation Plot ({lvl})" if lvl is not None else "Correlation Plot"
                out = build_corr_matrix_plot_step(
                    sub_c,
                    tuple(scale_vars),
                    split_by,
                    lvl,
                    opts.dist_corr_density,
                    opts.dist_corr_rug_marks,
                    opts.dist_corr_bin_width_type,
                    (
                        opts.dist_corr_manual_bins
                        if opts.dist_corr_bin_width_type == "manual"
                        else None
                    ),
                )
                sz = min(840, max(320, 200 * len(scale_vars)))
                report.plot(f"corr_mat_{l_idx}", p_title, out["chart"], width=sz, height=sz)

    # 7. Boxplots (scale variables; pure box/violin unlimited, jitter guarded at 50k rows)
    if opts.box_plot and scale_vars:
        if opts.box_plot_jitter:
            with report.optional("box_lim", title="Boxplots"):
                _guard_boxplot_jitter(data.select([scale_vars[0]]))
                for v_idx, var in enumerate(scale_vars):
                    jasp.check_cancelled()
                    proj_cols = [var, split_by] if split_by else [var]
                    sub = data.select(proj_cols)
                    p_title = f"Boxplot — {data.display_name(var)}"
                    out = build_boxplot_jitter_step(
                        sub,
                        var,
                        split_by,
                        opts.box_plot_box,
                        opts.box_plot_violin,
                        opts.box_plot_outlier_label,
                        opts.box_plot_color_palette,
                        (opts.color_palette if opts.box_plot_color_palette else None),
                        opts.quantiles_type,
                        460,
                        320,
                    )
                    if "error" in out:
                        report.callout(f"box_err_{v_idx}", out["error"], level="warning", title=p_title)
                    else:
                        report.plot(
                            f"box_{v_idx}",
                            p_title,
                            out["chart"],
                            width=460,
                            height=320,
                        )
        else:
            for v_idx, var in enumerate(scale_vars):
                jasp.check_cancelled()
                proj_cols = [var, split_by] if split_by else [var]
                sub = data.select(proj_cols)
                p_title = f"Boxplot — {data.display_name(var)}"
                out = build_boxplot_summary_step(
                    sub,
                    var,
                    split_by,
                    opts.box_plot_box,
                    opts.box_plot_violin,
                    opts.box_plot_outlier_label,
                    opts.box_plot_color_palette,
                    (opts.color_palette if opts.box_plot_color_palette else None),
                    opts.quantiles_type,
                    460,
                    320,
                )
                if "error" in out:
                    report.callout(f"box_err_{v_idx}", out["error"], level="warning", title=p_title)
                else:
                    report.plot(
                        f"box_{v_idx}",
                        p_title,
                        out["chart"],
                        width=460,
                        height=320,
                    )

    # 8. Interval Plots (scale variables)
    if opts.interval_plot and scale_vars:
        for v_idx, var in enumerate(scale_vars):
            proj_cols = [var, split_by] if split_by else [var]
            sub = data.select(proj_cols)
            p_title = f"Interval Plot — {data.display_name(var)}"
            out = build_interval_plot_step(sub, var, split_by)
            if "error" in out:
                report.callout(f"int_err_{v_idx}", out["error"], level="warning", title=p_title)
            else:
                report.plot(f"int_{v_idx}", p_title, out["chart"], width=420, height=300)

    # 9. Pie Charts (nominal & ordinal variables)
    if opts.pie_chart and cat_vars:
        for v_idx, var in enumerate(cat_vars):
            proj_cols = [var, split_by] if split_by else [var]
            sub = data.select(proj_cols)
            for l_idx, lvl in enumerate(split_levels):
                out = build_pie_chart_step(
                    sub, var, split_by, lvl, opts.color_palette, 420, 320
                )
                p_title = (
                    f"Pie Chart — {data.display_name(var)} ({lvl})"
                    if lvl is not None
                    else f"Pie Chart — {data.display_name(var)}"
                )
                if "error" in out:
                    report.callout(f"pie_err_{v_idx}_{l_idx}", out["error"], level="warning", title=p_title)
                else:
                    report.plot(
                        f"pie_{v_idx}_{l_idx}",
                        p_title,
                        out["chart"],
                        width=420,
                        height=320,
                    )

    # 10. Dot Plots (structured variables — guarded at 5k rows)
    if opts.dot_plot:
        with report.optional("dot_lim", title="Dot Plots"):
            _guard_dot_plot(data.select([opts.variables[0]]))
            for v_idx, (var, vtype) in enumerate(zip(opts.variables, var_types)):
                if vtype == "unstructured":
                    continue
                proj_cols = [var, split_by] if split_by else [var]
                sub = data.select(proj_cols)
                for l_idx, lvl in enumerate(split_levels):
                    p_title = (
                        f"Dot Plot — {data.display_name(var)} ({lvl})"
                        if lvl is not None
                        else f"Dot Plot — {data.display_name(var)}"
                    )
                    out = build_dot_plot_step(sub, var, vtype, split_by, lvl)
                    if "error" in out:
                        report.callout(f"dot_err_{v_idx}_{l_idx}", out["error"], level="warning", title=p_title)
                    else:
                        report.plot(f"dot_{v_idx}_{l_idx}", p_title, out["chart"], width=460, height=300)

    # 11. Q-Q Plots (scale variables — guarded at 100k rows matching jasp-ttests/jasp-anova)
    if opts.qq_plot and scale_vars:
        ci_lvl = opts.qq_plot_ci_level if opts.qq_plot_ci else None
        with report.optional("qq_lim", title="Q-Q Plots"):
            _guard_qq_plot(data.select([scale_vars[0]]))
            for v_idx, var in enumerate(scale_vars):
                proj_cols = [var, split_by] if split_by else [var]
                sub = data.select(proj_cols)
                for l_idx, lvl in enumerate(split_levels):
                    p_title = (
                        f"Q-Q Plot — {data.display_name(var)} ({lvl})"
                        if lvl is not None
                        else f"Q-Q Plot — {data.display_name(var)}"
                    )
                    out = build_qq_plot_step(sub, var, split_by, lvl, ci_lvl)
                    if "error" in out:
                        report.callout(f"qq_err_{v_idx}_{l_idx}", out["error"], level="warning", title=p_title)
                    else:
                        report.plot(f"qq_{v_idx}_{l_idx}", p_title, out["chart"], width=440, height=320)

    # 12. Scatter Plots (pairwise for scale variables — guarded at 50k rows and 8 scale vars = 28 pairs)
    if opts.scatter_plot and len(scale_vars) >= 2:
        with report.optional("scat_lim", title="Scatter Plots"):
            _guard_scatter_plots(data.select(list(scale_vars)))
            pair_idx = 0
            for i in range(len(scale_vars) - 1):
                for j in range(i + 1, len(scale_vars)):
                    jasp.check_cancelled()
                    v1, v2 = scale_vars[i], scale_vars[j]
                    proj_cols = [v1, v2, split_by] if split_by else [v1, v2]
                    sub = data.select(proj_cols)
                    p_title = f"Scatter Plot — {data.display_name(v1)} vs {data.display_name(v2)}"
                    out = build_scatter_plot_step(
                        sub,
                        v1,
                        v2,
                        split_by,
                        (opts.scatter_plot_legend if split_by else False),
                        opts.scatter_plot_regression,
                        (
                            opts.scatter_plot_regression_type
                            if opts.scatter_plot_regression
                            else None
                        ),
                        (
                            opts.scatter_plot_regression_ci
                            if opts.scatter_plot_regression
                            else False
                        ),
                        (
                            opts.scatter_plot_regression_ci_level
                            if (opts.scatter_plot_regression and opts.scatter_plot_regression_ci)
                            else None
                        ),
                        opts.scatter_plot_above,
                        opts.scatter_plot_right,
                        (opts.color_palette if split_by else None),
                    )
                    if "error" in out:
                        report.callout(f"scat_err_{pair_idx}", out["error"], level="warning", title=p_title)
                    else:
                        scat_w = 620 if (split_by and opts.scatter_plot_legend) else 540
                        report.plot(f"scat_{pair_idx}", p_title, out["chart"], width=scat_w, height=430)
                    pair_idx += 1

    # 13. Pareto Plots (categorical variables)
    if opts.pareto_plot and cat_vars:
        count_var = opts.pareto_add_count_variable.strip()
        for v_idx, var in enumerate(cat_vars):
            if count_var and var == count_var and len(cat_vars) > 1:
                continue
            proj_cols = [var]
            if count_var and count_var != var:
                proj_cols.append(count_var)
            if split_by and split_by not in proj_cols:
                proj_cols.append(split_by)
            sub = data.select(proj_cols)
            for l_idx, lvl in enumerate(split_levels):
                p_title = (
                    f"Pareto Plot — {data.display_name(var)} ({lvl})"
                    if lvl is not None
                    else f"Pareto Plot — {data.display_name(var)}"
                )
                out = build_pareto_plot_step(
                    sub,
                    var,
                    count_var,
                    split_by,
                    lvl,
                    opts.pareto_plot_rule,
                    (opts.pareto_plot_rule_ci if opts.pareto_plot_rule else None),
                    opts.pareto_shift_accumulation_line,
                    opts.pareto_plot_tilt_x_axis_labels,
                    480,
                    320,
                )
                if "error" in out:
                    report.callout(f"pareto_err_{v_idx}_{l_idx}", out["error"], level="warning", title=p_title)
                else:
                    report.plot(
                        f"pareto_{v_idx}_{l_idx}",
                        p_title,
                        out["chart"],
                        width=480,
                        height=320,
                    )

    # 14. Likert Plots (categorical variables)
    if opts.likert_plot and cat_vars:
        if opts.likert_plot_assume_same_level:
            proj_cols = list(cat_vars) + ([split_by] if split_by else [])
            sub = data.select(proj_cols)
            for l_idx, lvl in enumerate(split_levels):
                p_title = f"Likert Plot ({lvl})" if lvl is not None else "Likert Plot"
                out = build_likert_plot_step(
                    sub, tuple(cat_vars), split_by, lvl, opts.likert_plot_font_size, opts.color_palette
                )
                if "error" in out:
                    report.callout(f"likert_err_{l_idx}", out["error"], level="warning", title=p_title)
                else:
                    report.plot(
                        f"likert_{l_idx}",
                        p_title,
                        out["chart"],
                        width=520,
                        height=max(180, min(640, 44 * len(cat_vars) + 60)),
                    )
        else:
            for v_idx, var in enumerate(cat_vars):
                proj_cols = [var, split_by] if split_by else [var]
                sub = data.select(proj_cols)
                for l_idx, lvl in enumerate(split_levels):
                    p_title = (
                        f"Likert Plot — {data.display_name(var)} ({lvl})"
                        if lvl is not None
                        else f"Likert Plot — {data.display_name(var)}"
                    )
                    out = build_likert_plot_step(
                        sub, (var,), split_by, lvl, opts.likert_plot_font_size, opts.color_palette
                    )
                    if "error" in out:
                        report.callout(f"likert_err_{v_idx}_{l_idx}", out["error"], level="warning", title=p_title)
                    else:
                        report.plot(f"likert_{v_idx}_{l_idx}", p_title, out["chart"], width=520, height=180)

    # 15. Customizable Frequency Plots (density / histogram / categorical counts-props)
    if opts.density_plot:
        sep_var = opts.density_plot_separate.strip()
        for v_idx, (var, vtype) in enumerate(zip(opts.variables, var_types)):
            if vtype == "unstructured":
                continue
            proj_cols = [var]
            if sep_var and sep_var not in proj_cols:
                proj_cols.append(sep_var)
            if split_by and split_by not in proj_cols:
                proj_cols.append(split_by)
            sub = data.select(proj_cols)
            for l_idx, lvl in enumerate(split_levels):
                p_title = (
                    f"Frequency Plot — {data.display_name(var)} ({lvl})"
                    if lvl is not None
                    else f"Frequency Plot — {data.display_name(var)}"
                )
                out = build_custom_freq_plot_step(
                    sub,
                    var,
                    vtype,
                    split_by,
                    lvl,
                    sep_var,
                    (opts.density_plot_type if vtype == "scale" else None),
                    (
                        opts.custom_histogram_position
                        if (vtype == "scale" and opts.density_plot_type == "histogram")
                        else None
                    ),
                    (opts.density_plot_categorical_type if vtype != "scale" else None),
                    opts.density_plot_transparency,
                    (opts.color_palette if (sep_var or vtype != "scale") else None),
                )
                if "error" in out:
                    report.callout(f"freqplot_err_{v_idx}_{l_idx}", out["error"], level="warning", title=p_title)
                else:
                    report.plot(f"freqplot_{v_idx}_{l_idx}", p_title, out["chart"], width=480, height=320)

    # 16. Tile Heatmaps
    if opts.heatmap_plot and opts.heatmap_horizontal_axis and opts.heatmap_vertical_axis:
        h_var = opts.heatmap_horizontal_axis.strip()
        v_var = opts.heatmap_vertical_axis.strip()
        for v_idx, (var, vtype) in enumerate(zip(opts.variables, var_types)):
            if vtype == "unstructured":
                continue
            proj_cols = list(dict.fromkeys([var, h_var, v_var] + ([split_by] if split_by else [])))
            sub = data.select(proj_cols)
            stat = opts.heatmap_stat_continuous if vtype == "scale" else opts.heatmap_stat_discrete
            for l_idx, lvl in enumerate(split_levels):
                p_title = (
                    f"Heatmap — {data.display_name(var)} ({lvl})"
                    if lvl is not None
                    else f"Heatmap — {data.display_name(var)}"
                )
                out = build_heatmap_plot_step(
                    sub,
                    var,
                    vtype,
                    h_var,
                    v_var,
                    split_by,
                    lvl,
                    stat,
                    opts.heatmap_display_value,
                    (opts.heatmap_text_rel_size if opts.heatmap_display_value else None),
                    opts.heatmap_tile_ratio,
                    opts.heatmap_legend,
                    opts.color_palette,
                )
                if "error" in out:
                    report.callout(f"heat_err_{v_idx}_{l_idx}", out["error"], level="warning", title=p_title)
                else:
                    report.plot(f"heat_{v_idx}_{l_idx}", p_title, out["chart"], width=480, height=360)

    return report
