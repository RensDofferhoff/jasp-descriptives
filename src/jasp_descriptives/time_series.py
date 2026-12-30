"""NEO JASP Time Series Descriptives (`DescriptivesTimeSeries`) — full port of Official `jaspDescriptives`."""

from __future__ import annotations

import math
import re
from typing import Any, Literal

import numpy as np
from pydantic import Field
from scipy import stats as sp_stats

import jasp
import jasp_graphs as jg
from jasp.time import (
    column_meta_to_dict,
    epoch_to_display_utc,
    interpret_time_values,
    series_to_numeric_float,
)
from jasp_graphs.timeseries import acf_pacf_chart, lag_plot_chart, time_series_chart
from jasp_stats.timeseries import (
    complete_series,
    compute_acf_bartlett_bounds,
    compute_sample_acf,
    compute_sample_pacf,
    fit_smoother_1d,
)

from .stats import safe_corrcoef_pair, safe_mean, safe_std, safe_var


# ── Options Model (1:1 parity with DescriptivesTimeSeriesForm.qml) ───────────


class DescriptivesTimeSeriesOptions(jasp.OptionsModel):
    dependent: jasp.QmlVar = ""
    dependent_types: jasp.QmlVars = Field(default_factory=list, alias="dependent.types")
    time: jasp.QmlVar = ""
    time_types: jasp.QmlVars = Field(default_factory=list, alias="time.types")
    descriptives_table_transposed: jasp.QmlBool = False

    # Filtering
    filter: jasp.QmlBool = False
    filter_by: Literal["row", "time", "date"] = "row"
    row_start: Any = 1
    row_end: Any = 100
    time_start: Any = 1.0
    time_end: Any = 100.0
    date_start: jasp.QmlStr = ""
    date_end: jasp.QmlStr = ""

    # Time series plot
    time_series_plot: jasp.QmlBool = True
    time_series_plot_type: Literal["points", "line", "both"] = "both"
    time_series_plot_distribution: Literal["density", "histogram", "none"] = "none"

    # Lag plot
    lag_plot: jasp.QmlBool = False
    lag_plot_lag: jasp.QmlInt = Field(default=1, ge=1)
    lag_plot_regression_line: jasp.QmlBool = True
    lag_plot_regression_type: Literal["smooth", "linear"] = "smooth"
    lag_plot_regression_ci: jasp.QmlBool = True
    lag_plot_regression_ci_level: jasp.QmlCI = Field(default=0.95, gt=0.0, lt=1.0)

    # ACF
    acf: jasp.QmlBool = False
    acf_na_action: Literal["listwise", "longest"] = "listwise"
    acf_max_lag: jasp.QmlInt = Field(default=10, ge=1)
    acf_zero_lag: jasp.QmlBool = False
    acf_ci: jasp.QmlBool = True
    acf_ci_level: jasp.QmlCI = Field(default=0.95, gt=0.0, lt=1.0)
    acf_ci_type: Literal["whiteNoise", "movingAverage"] = "whiteNoise"

    # PACF
    pacf: jasp.QmlBool = False
    pacf_na_action: Literal["listwise", "longest"] = "listwise"
    pacf_max_lag: jasp.QmlInt = Field(default=10, ge=1)
    pacf_ci: jasp.QmlBool = True
    pacf_ci_level: jasp.QmlCI = Field(default=0.95, gt=0.0, lt=1.0)

    # Wrapper plot sizing
    plot_width: jasp.QmlInt = Field(default=480, ge=100, le=2400)
    plot_height: jasp.QmlInt = Field(default=320, ge=100, le=2400)


# ── Cached @jasp.step Workers ────────────────────────────────────────────────


@jasp.step(cache="auto")
def prepare_time_series_step(
    sub: jasp.DatasetView,
    dependent: str,
    time_col: str,
    do_filter: bool,
    filter_by: Literal["row", "time", "date"],
    row_start_raw: Any,
    row_end_raw: Any,
    time_start_raw: Any,
    time_end_raw: Any,
    date_start_raw: str,
    date_end_raw: str,
) -> dict[str, Any]:
    """Prepare, sort, and filter the time series matching Classic `.tsPrepareData`."""
    df = sub.to_polars(include_row_id=True)
    n = df.height
    if n == 0:
        return {"empty": True, "notes": [], "error": None}

    dep_meta = sub.column_meta(dependent)
    y_series = series_to_numeric_float(df.get_column(dependent), dep_meta)
    y_list = [math.nan if v is None else float(v) for v in y_series.to_list()]
    # 1-based original spreadsheet row IDs
    row_nums = [int(r) + 1 for r in df.get_column("__row_id").to_list()]
    base_rids = [int(r) for r in df.get_column("__row_id").to_list()]

    notes: list[dict[str, str]] = []
    time_fallback = False
    is_date = False

    if time_col:
        t_series = df.get_column(time_col)
        interp = interpret_time_values(t_series.to_list(), dtype=t_series.dtype)
    else:
        interp = {"t": [float(i + 1) for i in range(n)], "status": "row", "affected_rows": [], "reason": None, "date_conventions": []}

    t_vals: list[float] = list(interp["t"])
    status = interp["status"]

    if status in ("invalid", "ambiguous"):
        time_fallback = True
        reason = interp["reason"]
        if reason == "yearMonth":
            msg = (
                "Warning: Time could represent decimal numbers or year.month dates, giving conflicting orders or ties. "
                "Time was ignored, and the analysis used spreadsheet row order. Use a numeric (Scale) variable for "
                "decimal indices, or dates in year-month-day order (YYYY-MM-DD). Leave Time empty to use spreadsheet row order."
            )
        elif reason == "missing":
            msg = (
                "Warning: Time contains missing or non-finite values. Time was ignored, and the analysis used spreadsheet "
                "row order. Select a complete numeric variable or one containing complete, unambiguous dates, or leave "
                "Time empty to use spreadsheet row order."
            )
        elif reason == "inconsistent":
            msg = (
                "Warning: Time contains inconsistent day/month ordering. Time was ignored, and the analysis used "
                "spreadsheet row order. Use dates in year-month-day order (YYYY-MM-DD), for example 2020-10-01 for "
                "1 October 2020, or leave Time empty to use spreadsheet row order."
            )
        elif status == "ambiguous":
            msg = (
                "Warning: The date format in Time is ambiguous. Time was ignored, and the analysis used spreadsheet "
                "row order. Use dates in year-month-day order (YYYY-MM-DD), for example 2020-10-01 for 1 October 2020, "
                "or leave Time empty to use spreadsheet row order."
            )
        else:
            msg = (
                "Warning: The selected Time variable contains values that cannot be interpreted as numbers or dates. "
                "Time was ignored, and the analysis used spreadsheet row order. Select a numeric variable or one "
                "containing unambiguous dates, or leave Time empty to use spreadsheet row order."
            )
        affected = interp["affected_rows"]
        if affected and len(affected) < n:
            sample_rows = ", ".join(str(row_nums[i]) for i in affected[:5])
            msg = f"{msg} Affected spreadsheet rows (first few): {sample_rows}."
        notes.append({"id": "time_warning", "title": "Warning: Time ignored", "level": "warning", "text": msg})
    elif status in ("numeric", "date"):
        is_date = status == "date"
        convs = interp["date_conventions"]
        if convs:
            desc_map = {
                "ymd": "year-month-day (YYYY-MM-DD), for example 2020-01-10 as 10 January 2020",
                "dmy": "day-month-year (DD-MM-YYYY), for example 10-01-2020 as 10 January 2020",
                "mdy": "month-day-year (MM-DD-YYYY), for example 01-10-2020 as 10 January 2020",
            }
            desc_txt = "; ".join(desc_map[c] for c in convs if c in desc_map)
            note_txt = (
                f"Time was interpreted in {desc_txt}."
                if len(convs) == 1
                else f"Dates in Time were interpreted using these date orders: {desc_txt}."
            )
            notes.append({"id": "time_interpretation", "title": "Date interpretation", "level": "info", "text": note_txt})

        if len(set(t_vals)) < len(t_vals):
            notes.append(
                {
                    "id": "time_ties",
                    "title": "Repeated time values",
                    "level": "info",
                    "text": (
                        "Time contains repeated values. Spreadsheet row order is retained within tied values. "
                        "Tied observations are analysed as successive steps in that order."
                    ),
                }
            )

        is_unsorted = any(t_vals[i] > t_vals[i + 1] for i in range(n - 1))
        if is_unsorted:
            order = sorted(range(n), key=lambda k: (t_vals[k], k))
            t_vals = [t_vals[k] for k in order]
            y_list = [y_list[k] for k in order]
            row_nums = [row_nums[k] for k in order]
            base_rids = [base_rids[k] for k in order]
            notes.append(
                {
                    "id": "time_sorting",
                    "title": "Time ordering",
                    "level": "info",
                    "text": "Observations were sorted by Time for this analysis.",
                }
            )

    # Filtering
    if do_filter:
        end_exclusive = False
        if filter_by == "row":
            f_vals = [float(r) for r in row_nums]
            r_start_u = jasp.qml.unwrap_component_scalar(row_start_raw)
            r_end_u = jasp.qml.unwrap_component_scalar(row_end_raw)
            if r_start_u is None or r_start_u == "":
                start_v = min(f_vals)
            else:
                try:
                    start_v = float(r_start_u)
                except (TypeError, ValueError):
                    return {"empty": True, "notes": notes, "error": "Filter limits must be valid, finite values."}
            if r_end_u is None or r_end_u == "":
                end_v = max(f_vals)
            else:
                try:
                    end_v = float(r_end_u)
                except (TypeError, ValueError):
                    return {"empty": True, "notes": notes, "error": "Filter limits must be valid, finite values."}
        else:
            if time_fallback or not time_col:
                return {
                    "empty": True,
                    "notes": notes,
                    "error": (
                        "Filtering by Time requires a usable numeric or date variable assigned to Time. "
                        "Select an appropriate Time variable, choose Row number to filter spreadsheet rows, "
                        "or disable filtering."
                    ),
                }
            f_vals = t_vals
            if filter_by == "time":
                if is_date:
                    return {
                        "empty": True,
                        "notes": notes,
                        "error": (
                            "The selected Time variable contains dates. Choose Date to filter it, "
                            "or assign a numeric variable to Time."
                        ),
                    }
                ts_u = jasp.qml.unwrap_component_scalar(time_start_raw)
                te_u = jasp.qml.unwrap_component_scalar(time_end_raw)
                if ts_u is None or ts_u == "":
                    start_v = min(f_vals)
                else:
                    try:
                        start_v = float(ts_u)
                    except (TypeError, ValueError):
                        return {"empty": True, "notes": notes, "error": "Filter limits must be valid, finite values."}
                if te_u is None or te_u == "":
                    end_v = max(f_vals)
                else:
                    try:
                        end_v = float(te_u)
                    except (TypeError, ValueError):
                        return {"empty": True, "notes": notes, "error": "Filter limits must be valid, finite values."}
            else:  # date
                if not is_date:
                    return {
                        "empty": True,
                        "notes": notes,
                        "error": "Assign a date variable to Time, or choose Time index to filter the selected numeric variable.",
                    }
                start_v = min(f_vals)
                end_v = max(f_vals)
                ds = date_start_raw.strip()
                de = date_end_raw.strip()
                if ds:
                    p_s = interpret_time_values([ds])
                    if p_s["status"] != "date" or len(p_s["t"]) != 1:
                        return {
                            "empty": True,
                            "notes": notes,
                            "error": (
                                "Enter Start in year-month-day order (YYYY-MM-DD), for example 2020-10-01 for "
                                "1 October 2020. For a specific time, use YYYY-MM-DD HH:MM:SS."
                            ),
                        }
                    start_v = float(p_s["t"][0])
                if de:
                    p_e = interpret_time_values([de])
                    if p_e["status"] != "date" or len(p_e["t"]) != 1:
                        return {
                            "empty": True,
                            "notes": notes,
                            "error": (
                                "Enter End in year-month-day order (YYYY-MM-DD), for example 2020-10-01 for "
                                "1 October 2020. For a specific time, use YYYY-MM-DD HH:MM:SS."
                            ),
                        }
                    end_v = float(p_e["t"][0])
                    end_exclusive = not bool(re.search(r"[T ]", de))
                    if end_exclusive:
                        end_v += 86400.0

        if not (math.isfinite(start_v) and math.isfinite(end_v)):
            return {"empty": True, "notes": notes, "error": "Filter limits must be valid, finite values."}
        if end_v < start_v or (end_exclusive and end_v == start_v):
            return {
                "empty": True,
                "notes": notes,
                "error": "The 'End' value of the filter should be larger/later than the 'Start' value.",
            }

        sel_idx = [
            i
            for i, fv in enumerate(f_vals)
            if (fv >= start_v and (fv < end_v if end_exclusive else fv <= end_v))
        ]
        if not sel_idx:
            if filter_by == "time":
                err = (
                    f"No observations have Time values between {start_v:g} and {end_v:g}. "
                    f"The selected Time variable ranges from {min(f_vals):g} to {max(f_vals):g}. "
                    "Adjust the limits, or choose Row number to filter spreadsheet rows."
                )
            elif filter_by == "date":
                err = (
                    "No observations have dates within the selected range. "
                    f"The selected Time variable ranges from {epoch_to_display_utc(min(f_vals))} to "
                    f"{epoch_to_display_utc(max(f_vals))} (UTC). "
                    "Adjust the date limits, or choose Row number to filter spreadsheet rows."
                )
            else:
                err = "The selected filter contains no observations. Adjust the filter limits."
            return {"empty": True, "notes": notes, "error": err}

        if (
            filter_by == "row"
            and time_col
            and (not time_fallback)
            and any((sel_idx[j + 1] - sel_idx[j]) != 1 for j in range(len(sel_idx) - 1))
        ):
            notes.append(
                {
                    "id": "time_filter_warning",
                    "title": "Warning: Filtering",
                    "level": "warning",
                    "text": (
                        "Warning: The selected spreadsheet rows skip observations within Time order. "
                        "The selected observations are analysed as successive steps. "
                        "Use a Time or date filter to select a continuous block in Time order."
                    ),
                }
            )

        t_vals = [t_vals[i] for i in sel_idx]
        y_list = [y_list[i] for i in sel_idx]
        row_nums = [row_nums[i] for i in sel_idx]
        base_rids = [base_rids[i] for i in sel_idx]

    return {
        "empty": len(y_list) == 0,
        "error": None,
        "notes": notes,
        "y": y_list,
        "t": t_vals,
        "is_date": is_date,
        "row_nums": row_nums,
        "base_rids": base_rids,
    }


@jasp.step(cache="auto")
def compute_ts_descriptives_step(y_list: list[float]) -> dict[str, Any]:
    """Compute exact Time Series Descriptive Statistics matching Classic `.tsDescriptivesTable`."""
    arr = np.asarray(y_list, dtype=np.float64)
    n_total = len(arr)
    valid_arr = arr[~np.isnan(arr)]
    n_valid = len(valid_arr)
    n_missing = n_total - n_valid

    if n_valid == 0:
        return {
            "valid": 0,
            "missing": n_missing,
            "mean": math.nan,
            "sd": math.nan,
            "var": math.nan,
            "range": math.nan,
            "min": math.nan,
            "max": math.nan,
            "start": math.nan,
            "end": math.nan,
            "ar": math.nan,
        }

    min_y = float(np.min(valid_arr))
    max_y = float(np.max(valid_arr))
    has_inf = bool(np.any(np.isinf(valid_arr)))
    mean_y = safe_mean(valid_arr) if not has_inf else math.nan
    sd_y = safe_std(valid_arr, ddof=1) if (n_valid >= 2 and not has_inf) else math.nan
    var_y = safe_var(valid_arr, ddof=1) if (n_valid >= 2 and not has_inf) else math.nan
    range_y = float(max_y - min_y) if (math.isfinite(min_y) and math.isfinite(max_y)) else math.nan
    start_y = float(valid_arr[0])
    end_y = float(valid_arr[-1])

    # Lag-1 autocorrelation matching R: cor(y[2:n], y[1:(n-1)], use="complete.obs")
    ar1 = math.nan
    if n_total >= 3:
        y_curr = arr[1:]
        y_prev = arr[:-1]
        mask = np.isfinite(y_curr) & np.isfinite(y_prev)
        if int(np.sum(mask)) >= 2:
            yc, yp = y_curr[mask], y_prev[mask]
            if float(np.ptp(yc)) > 0.0 and float(np.ptp(yp)) > 0.0:
                ar1 = safe_corrcoef_pair(yc, yp)

    return {
        "valid": int(n_valid),
        "missing": int(n_missing),
        "mean": mean_y,
        "sd": sd_y,
        "var": var_y,
        "range": range_y,
        "min": min_y,
        "max": max_y,
        "start": start_y,
        "end": end_y,
        "ar": ar1,
    }


def _semantic_axis_kwargs(meta: dict[str, Any] | None, title: str) -> tuple[dict[str, Any], str]:
    """Return `(axis_kwargs_without_title, effective_title)` for rich semantic/duration columns."""
    if not meta:
        return ({}, title)
    sem = meta.get("semantic")
    dt_tag = meta.get("data_type")
    if sem in ("currency", "percent", "unit", "fixed", "scientific") or dt_tag in ("duration", "time"):
        ax = jg.vl_axis_format_for_meta(meta, title=title)
        eff_title = str(ax.pop("title", None) or title)
        return (ax, eff_title)
    return ({}, title)


def _tooltip_format_for_meta(meta: dict[str, Any] | None) -> str:
    if not meta:
        return ".3f"
    sem = meta.get("semantic")
    if sem == "percent":
        dec = meta.get("decimals")
        return f".{dec if isinstance(dec, int) and dec >= 0 else 1}%"
    if sem == "currency":
        dec = meta.get("decimals")
        if isinstance(dec, int) and dec >= 0:
            return f",.{dec}f"
        cc = str(meta.get("currency_code") or "").upper()
        return ",.0f" if cc in ("JPY", "KRW", "CLP", "ISK", "VND") else ",.2f"
    return ".3f"


@jasp.step(cache="auto")
def build_ts_plot_step(
    y_list: list[float],
    t_list: list[float],
    base_rids: list[int],
    is_date: bool,
    y_label: str,
    x_label: str,
    plot_type: Literal["points", "line", "both"],
    distribution: Literal["density", "histogram", "none"],
    width: int = 620,
    height: int = 320,
    time_meta: dict[str, Any] | None = None,
    dep_meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build theme-free Vega-Lite v6 Time Series Plot with optional right marginal distribution."""
    y_arr = np.asarray(y_list, dtype=np.float64)
    if int(np.sum(np.isfinite(y_arr))) < 1:
        return {"error": f"No finite observations to plot for '{y_label}'."}

    chart = time_series_chart(
        t_list,
        y_list,
        row_ids=base_rids,
        is_date=is_date,
        time_meta=time_meta,
        y_meta=dep_meta,
        x_label=x_label,
        y_label=y_label,
        plot_type=plot_type,
        distribution=distribution,
        selectable=True,
        width=width,
        height=height,
    )
    return {"chart": chart, "width": width, "height": height}


@jasp.step(cache="auto")
def build_lag_plot_step(
    y_list: list[float],
    base_rids: list[int],
    y_label: str,
    lag: int,
    add_regression: bool,
    regression_type: Literal["smooth", "linear"],
    add_ci: bool,
    ci_level: float,
    width: int = 440,
    height: int = 380,
    dep_meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build theme-free Vega-Lite v6 Lag Plot (`y_t` vs `y_{t - lag}`)."""
    n = len(y_list)
    if lag >= n:
        return {
            "error": (
                f"The specified lag, {lag}, is too large given the {n} observations in the data. "
                "Please choose a smaller lag."
            )
        }
    x_vals: list[float] = []
    y_vals: list[float] = []
    rids: list[int] = []
    for i in range(lag, n):
        yt = y_list[i]
        ylag = y_list[i - lag]
        if math.isfinite(yt) and math.isfinite(ylag):
            x_vals.append(float(ylag))
            y_vals.append(float(yt))
            rids.append(int(base_rids[i]))
    if len(x_vals) < 2:
        return {"error": f"Fewer than 2 complete lagged pairs available at lag {lag}."}

    smoother_xy = None
    if add_regression:
        fit = fit_smoother_1d(
            np.asarray(x_vals, dtype=np.float64),
            np.asarray(y_vals, dtype=np.float64),
            method="lm" if regression_type == "linear" else "loess",
            ci_level=ci_level,
        )
        if fit is not None:
            xg, yh, clo, chi = fit
            smoother_xy = (xg, yh, clo, chi) if add_ci else (xg, yh)

    chart = lag_plot_chart(
        x_vals,
        y_vals,
        lag=lag,
        y_title=y_label,
        smoother_xy=smoother_xy,
        row_ids=rids,
        selectable=True,
        y_meta=dep_meta,
        width=width,
        height=height,
    )
    return {"chart": chart, "width": width, "height": height}


@jasp.step(cache="auto")
def build_acf_pacf_step(
    y_list: list[float],
    kind: Literal["ACF", "PACF"],
    max_lag: int,
    zero_lag: bool,
    show_ci: bool,
    ci_level: float,
    ci_type: Literal["whiteNoise", "movingAverage"],
    missing_values: Literal["listwise", "longest"],
    width: int = 480,
    height: int = 320,
) -> dict[str, Any]:
    """Compute ACF or PACF values, confidence bands, and theme-free Vega-Lite v6 stem plot."""
    prep = complete_series(np.asarray(y_list, dtype=np.float64), missing_values=missing_values)
    if prep["error"] is not None:
        return {"error": prep["error"], "note": None}

    y = prep["y"]
    n_used = len(y)
    if kind == "ACF":
        lags_all, vals_all = compute_sample_acf(y, max_lag)
        if not bool(np.all(np.isfinite(vals_all))):
            return {
                "error": (
                    "Autocorrelation could not be calculated for the selected observations. "
                    "Select a longer complete range with varying values."
                ),
                "note": None,
            }
        pos_mask = lags_all > 0
        pos_lags = lags_all[pos_mask]
        pos_vals = vals_all[pos_mask]
        if zero_lag:
            lags, vals = lags_all, vals_all
        else:
            lags, vals = pos_lags, pos_vals
    else:
        lags, vals = compute_sample_pacf(y, max_lag)
        if len(vals) == 0 or not bool(np.all(np.isfinite(vals))):
            return {
                "error": (
                    "Autocorrelation could not be calculated for the selected observations. "
                    "Select a longer complete range with varying values."
                ),
                "note": None,
            }
        pos_lags, pos_vals = lags, vals

    eff_ci_type = "whiteNoise" if kind == "PACF" else ci_type
    band_lags: list[float] = []
    band_upper: list[float] = []
    band_lower: list[float] = []
    if show_ci and len(lags) > 0:
        if eff_ci_type == "whiteNoise":
            bound = float(sp_stats.norm.ppf(0.5 + 0.5 * ci_level)) / math.sqrt(float(n_used))
            band_lags = [float(lg) for lg in lags.tolist()]
            band_upper = [bound] * len(band_lags)
            band_lower = [-bound] * len(band_lags)
        else:
            se_pos = compute_acf_bartlett_bounds(pos_vals, n_used, ci_level)
            band_lags = [float(lg) for lg in pos_lags.tolist()]
            band_upper = se_pos.tolist()
            band_lower = (-se_pos).tolist()

    chart = acf_pacf_chart(
        lags,
        vals,
        ci_upper=band_upper if (show_ci and band_lags) else None,
        ci_lower=band_lower if (show_ci and band_lags) else None,
        ci_lags=band_lags if (show_ci and band_lags) else None,
        y_title=kind,
        show_ci=bool(show_ci and band_lags),
        style="stem",
        width=width,
        height=height,
    )
    return {
        "chart": chart,
        "note": prep["note"],
        "lags": [int(lg) for lg in lags.tolist()],
        "values": [float(v) for v in vals.tolist()],
        "band_lags": band_lags,
        "band_upper": band_upper,
        "band_lower": band_lower,
        "width": width,
        "height": height,
    }


# ── Main @jasp.analysis Entry Point ──────────────────────────────────────────


_TS_STAT_DEFS: list[tuple[str, str, Literal["int", "number"]]] = [
    ("valid", "Valid", "int"),
    ("missing", "Missing", "int"),
    ("mean", "Mean", "number"),
    ("sd", "Std. Deviation", "number"),
    ("var", "Variance", "number"),
    ("range", "Range", "number"),
    ("min", "Minimum", "number"),
    ("max", "Maximum", "number"),
    ("start", "Start", "number"),
    ("end", "End", "number"),
    ("ar", "Lag 1 Autocorrelation", "number"),
]


@jasp.analysis("DescriptivesTimeSeries")
def descriptives_time_series(data: jasp.Dataset, opts: DescriptivesTimeSeriesOptions) -> jasp.Report:
    """Complete NEO Python port of Official `jaspDescriptives::DescriptivesTimeSeries`."""
    report = jasp.Report()

    if not opts.dependent:
        # Clean preview table before dependent variable is assigned
        if not opts.descriptives_table_transposed:
            report.table(
                "ts_descriptives",
                "Descriptive Statistics",
                columns=[jasp.TableColumn(key="stat", label="", type="string")],
                rows=[{"stat": lbl} for _, lbl, _ in _TS_STAT_DEFS],
            )
        else:
            cols = [jasp.TableColumn(key="variable", label="", type="string")] + [
                jasp.TableColumn(key=k, label=lbl, type=t) for k, lbl, t in _TS_STAT_DEFS
            ]
            report.table("ts_descriptives", "Descriptive Statistics", columns=cols, rows=[])
        return report

    proj_cols = list(dict.fromkeys([c for c in (opts.dependent, opts.time) if c]))
    sub = data.select(proj_cols)
    dep_disp = data.display_name(opts.dependent)
    time_disp = data.display_name(opts.time) if opts.time else "t"
    dep_meta_obj = data.column_meta(opts.dependent)
    time_meta_obj = data.column_meta(opts.time) if opts.time else None
    dep_meta_dict = (
        column_meta_to_dict(dep_meta_obj)
        if (
            dep_meta_obj.semantic in ("currency", "percent", "unit", "fixed", "scientific")
            or dep_meta_obj.data_type in ("duration", "time")
        )
        else None
    )
    time_meta_dict = (
        column_meta_to_dict(time_meta_obj)
        if (time_meta_obj is not None and time_meta_obj.data_type in ("date", "datetime"))
        else None
    )
    dep_fmt_spec = (
        jasp.ColumnFormatSpec.from_column_meta(dep_meta_obj)
        if (
            dep_meta_obj.semantic in ("currency", "percent", "unit")
            or dep_meta_obj.data_type == "duration"
        )
        else None
    )

    prep = prepare_time_series_step(
        sub,
        opts.dependent,
        opts.time,
        opts.filter,
        opts.filter_by if opts.filter else "row",
        opts.row_start if (opts.filter and opts.filter_by == "row") else "",
        opts.row_end if (opts.filter and opts.filter_by == "row") else "",
        opts.time_start if (opts.filter and opts.filter_by == "time") else "",
        opts.time_end if (opts.filter and opts.filter_by == "time") else "",
        opts.date_start if (opts.filter and opts.filter_by == "date") else "",
        opts.date_end if (opts.filter and opts.filter_by == "date") else "",
    )

    for note in prep.get("notes") or []:
        report.callout(
            note["id"],
            note["text"],
            level=note.get("level", "info"),  # type: ignore[arg-type]
            title=note.get("title"),
        )

    if prep.get("error"):
        report.callout(
            "ts_filter_error",
            prep["error"],
            level="error",
            title="Time Series Descriptives",
        )
        return report

    if prep.get("empty"):
        report.callout(
            "ts_empty",
            "No observations available for Time Series Descriptives.",
            level="warning",
            title="Time Series Descriptives",
        )
        return report

    y_list: list[float] = prep["y"]
    t_list: list[float] = prep["t"]
    is_date: bool = prep["is_date"]
    base_rids: list[int] = prep["base_rids"]

    # 1. Descriptive Statistics Table
    stats_out = compute_ts_descriptives_step(y_list)
    _VALUE_SCALE_KEYS = frozenset({"mean", "sd", "range", "min", "max", "start", "end"})
    _, dep_col_header = _semantic_axis_kwargs(dep_meta_dict, dep_disp)
    if not opts.descriptives_table_transposed:
        # Default: transposed (stats as rows, variable as column — matching Classic casesAcrossColumns=true)
        report.table(
            "ts_descriptives",
            "Descriptive Statistics",
            columns=[
                jasp.TableColumn(key="stat", label="", type="string"),
                jasp.TableColumn(key="val", label=dep_col_header, type="number"),
            ],
            rows=[{"stat": lbl, "val": stats_out[k]} for k, lbl, _ in _TS_STAT_DEFS],
        )
    else:
        cols_nt = [jasp.TableColumn(key="variable", label="", type="string")] + [
            jasp.TableColumn(
                key=k,
                label=lbl,
                type=t,
                format_spec=(dep_fmt_spec if (dep_fmt_spec is not None and k in _VALUE_SCALE_KEYS) else None),
            )
            for k, lbl, t in _TS_STAT_DEFS
        ]
        row_nt: dict[str, Any] = {"variable": dep_disp}
        for k, _, _ in _TS_STAT_DEFS:
            row_nt[k] = stats_out[k]
        report.table("ts_descriptives", "Descriptive Statistics", columns=cols_nt, rows=[row_nt])

    # 2. Time Series Plot
    if opts.time_series_plot:
        ts_out = build_ts_plot_step(
            y_list,
            t_list,
            base_rids,
            is_date,
            dep_disp,
            time_disp if opts.time else "t",
            opts.time_series_plot_type,
            opts.time_series_plot_distribution,
            660,
            320,
            time_meta_dict,
            dep_meta_dict,
        )
        if "error" in ts_out:
            report.callout("ts_plot_err", ts_out["error"], level="warning", title="Time Series Plot")
        else:
            report.plot(
                "ts_plot",
                "Time Series Plot",
                ts_out["chart"],
                width=ts_out["width"],
                height=ts_out["height"],
            )

    # 3. Lag Plot
    if opts.lag_plot:
        lag_out = build_lag_plot_step(
            y_list,
            base_rids,
            dep_disp,
            opts.lag_plot_lag,
            opts.lag_plot_regression_line,
            opts.lag_plot_regression_type if opts.lag_plot_regression_line else "smooth",
            opts.lag_plot_regression_ci if opts.lag_plot_regression_line else False,
            opts.lag_plot_regression_ci_level if (opts.lag_plot_regression_line and opts.lag_plot_regression_ci) else 0.95,
            440,
            380,
            dep_meta_dict,
        )
        if "error" in lag_out:
            report.callout("ts_lag_err", lag_out["error"], level="warning", title="Lag Plot")
        else:
            report.plot(
                "ts_lag_plot",
                "Lag Plot",
                lag_out["chart"],
                width=lag_out["width"],
                height=lag_out["height"],
            )

    # 4. Autocorrelation Function (ACF)
    if opts.acf:
        acf_out = build_acf_pacf_step(
            y_list,
            "ACF",
            opts.acf_max_lag,
            opts.acf_zero_lag,
            opts.acf_ci,
            opts.acf_ci_level if opts.acf_ci else 0.95,
            opts.acf_ci_type if opts.acf_ci else "whiteNoise",
            opts.acf_na_action,
            480,
            320,
        )
        if "error" in acf_out:
            report.callout("ts_acf_err", acf_out["error"], level="warning", title="Autocorrelation Function")
        else:
            report.plot(
                "ts_acf_plot",
                "Autocorrelation Function",
                acf_out["chart"],
                caption=acf_out.get("note"),
                width=acf_out["width"],
                height=acf_out["height"],
            )
            if acf_out.get("note"):
                report.callout("ts_acf_note", acf_out["note"], level="info", title="ACF Missing Values")

    # 5. Partial Autocorrelation Function (PACF)
    if opts.pacf:
        pacf_out = build_acf_pacf_step(
            y_list,
            "PACF",
            opts.pacf_max_lag,
            False,
            opts.pacf_ci,
            opts.pacf_ci_level if opts.pacf_ci else 0.95,
            "whiteNoise",
            opts.pacf_na_action,
            480,
            320,
        )
        if "error" in pacf_out:
            report.callout("ts_pacf_err", pacf_out["error"], level="warning", title="Partial Autocorrelation Function")
        else:
            report.plot(
                "ts_pacf_plot",
                "Partial Autocorrelation Function",
                pacf_out["chart"],
                caption=pacf_out.get("note"),
                width=pacf_out["width"],
                height=pacf_out["height"],
            )
            if pacf_out.get("note"):
                report.callout("ts_pacf_note", pacf_out["note"], level="info", title="PACF Missing Values")

    return report
