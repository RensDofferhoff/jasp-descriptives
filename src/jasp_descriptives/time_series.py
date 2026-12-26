"""NEO JASP Time Series Descriptives (`DescriptivesTimeSeries`) — full port of Official `jaspDescriptives`."""

from __future__ import annotations

import datetime as dt
import math
import re
from typing import Any, Literal

import altair as alt
import numpy as np
import polars as pl
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator
from scipy import stats as sp_stats

import jasp
import jasp_graphs as jg

from ._common import (
    coerce_int,
    coerce_single_str,
    coerce_str_list,
    column_meta_to_dict,
    extract_qml_types,
    fit_smoother_1d,
    normalize_ci_level,
    series_to_numeric_float,
    unwrap_component_scalar,
    unwrap_jasp_float,
)
from .stats import fft_gaussian_kde, safe_corrcoef_pair, safe_mean, safe_std, safe_var


# ── Options Model (1:1 parity with DescriptivesTimeSeriesForm.qml) ───────────


class DescriptivesTimeSeriesOptions(BaseModel):
    model_config = ConfigDict(populate_by_name=True, extra="ignore")

    dependent: str = ""
    dependent_types: list[str] = Field(default_factory=list, alias="dependent.types")
    time: str = ""
    time_types: list[str] = Field(default_factory=list, alias="time.types")
    descriptives_table_transposed: bool = Field(default=False, alias="descriptivesTableTransposed")

    # Filtering
    filter: bool = False
    filter_by: Literal["row", "time", "date"] = Field(default="row", alias="filterBy")
    row_start: Any = Field(default=1, alias="rowStart")
    row_end: Any = Field(default=100, alias="rowEnd")
    time_start: Any = Field(default=1.0, alias="timeStart")
    time_end: Any = Field(default=100.0, alias="timeEnd")
    date_start: str = Field(default="", alias="dateStart")
    date_end: str = Field(default="", alias="dateEnd")

    # Time series plot
    time_series_plot: bool = Field(default=True, alias="timeSeriesPlot")
    time_series_plot_type: Literal["points", "line", "both"] = Field(
        default="both", alias="timeSeriesPlotType"
    )
    time_series_plot_distribution: Literal["density", "histogram", "none"] = Field(
        default="none", alias="timeSeriesPlotDistribution"
    )

    # Lag plot
    lag_plot: bool = Field(default=False, alias="lagPlot")
    lag_plot_lag: int = Field(default=1, ge=1, alias="lagPlotLag")
    lag_plot_regression_line: bool = Field(default=True, alias="lagPlotRegressionLine")
    lag_plot_regression_type: Literal["smooth", "linear"] = Field(
        default="smooth", alias="lagPlotRegressionType"
    )
    lag_plot_regression_ci: bool = Field(default=True, alias="lagPlotRegressionCi")
    lag_plot_regression_ci_level: float = Field(
        default=0.95, gt=0.0, lt=1.0, alias="lagPlotRegressionCiLevel"
    )

    # ACF
    acf: bool = False
    acf_na_action: Literal["listwise", "longest"] = Field(default="listwise", alias="acfNaAction")
    acf_max_lag: int = Field(default=10, ge=1, alias="acfMaxLag")
    acf_zero_lag: bool = Field(default=False, alias="acfZeroLag")
    acf_ci: bool = Field(default=True, alias="acfCi")
    acf_ci_level: float = Field(default=0.95, gt=0.0, lt=1.0, alias="acfCiLevel")
    acf_ci_type: Literal["whiteNoise", "movingAverage"] = Field(
        default="whiteNoise", alias="acfCiType"
    )

    # PACF
    pacf: bool = False
    pacf_na_action: Literal["listwise", "longest"] = Field(default="listwise", alias="pacfNaAction")
    pacf_max_lag: int = Field(default=10, ge=1, alias="pacfMaxLag")
    pacf_ci: bool = Field(default=True, alias="pacfCi")
    pacf_ci_level: float = Field(default=0.95, gt=0.0, lt=1.0, alias="pacfCiLevel")

    # Wrapper plot sizing
    plot_width: int = Field(default=480, ge=100, le=2400, alias="plotWidth")
    plot_height: int = Field(default=320, ge=100, le=2400, alias="plotHeight")

    @model_validator(mode="before")
    @classmethod
    def _coerce_qml(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        out = unwrap_jasp_float(dict(data))
        for key, tkey in (("dependent", "dependent.types"), ("time", "time.types")):
            if key in out and tkey not in out and tkey.replace(".", "_") not in out:
                t = extract_qml_types(out[key])
                if t:
                    out[tkey] = t
        return out

    @field_validator("dependent_types", "time_types", mode="before")
    @classmethod
    def _v_list(cls, v: Any) -> list[str]:
        return coerce_str_list(v)

    @field_validator("dependent", "time", "date_start", "date_end", mode="before")
    @classmethod
    def _v_str(cls, v: Any) -> str:
        return coerce_single_str(v)

    @field_validator("lag_plot_lag", "acf_max_lag", "pacf_max_lag", "plot_width", "plot_height", mode="before")
    @classmethod
    def _v_int(cls, v: Any) -> int:
        return max(1, coerce_int(v, default=1))

    @field_validator(
        "lag_plot_regression_ci_level",
        "acf_ci_level",
        "pacf_ci_level",
        mode="before",
    )
    @classmethod
    def _v_ci(cls, v: Any) -> float:
        return normalize_ci_level(v, default=0.95)


# ── Strict Time / Date Interpretation (exact port of timeSeriesInput.R) ──────


_NUMBER_RE = re.compile(r"^[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?$")
_YEAR_MONTH_RE = re.compile(r"^[0-9]{4}\.[0-9]{1,2}$")
_SHORT_DATE_RE = re.compile(r"^([0-9]{1,2})[-/.]([0-9]{1,2})(?:[-/.]([0-9]{1,2}))?\.?$")
_DATE_RE = re.compile(
    r"^([0-9]{4}[-/.][0-9]{1,2}[-/.][0-9]{1,2}|[0-9]{1,2}[-/.][0-9]{1,2}[-/.][0-9]{4})"
    r"(?:[T ]([0-9]{2}):([0-9]{2})(?::([0-9]{2})(\.[0-9]+)?)?(Z|[+-][0-9]{2}:?[0-9]{2})?)?$"
)
_NONFINITE_STRS = frozenset({"Inf", "+Inf", "-Inf", "Infinity", "+Infinity", "-Infinity", "NaN", "NA"})

_EPOCH = dt.datetime(1970, 1, 1, tzinfo=dt.timezone.utc)
_LOWER_EPOCH = (dt.datetime(1, 1, 1, tzinfo=dt.timezone.utc) - _EPOCH).total_seconds()
_UPPER_EPOCH = (dt.datetime(9999, 12, 31, tzinfo=dt.timezone.utc) - _EPOCH).total_seconds() + 86400.0


def _valid_gregorian_date(year: int, month: int, day: int) -> bool:
    if year < 1 or year > 9999 or month < 1 or month > 12 or day < 1:
        return False
    leap = (year % 4 == 0) and (year % 100 != 0 or year % 400 == 0)
    days = (31, 29 if leap else 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31)
    return day <= days[month - 1]


def _is_short_date(text: str) -> bool:
    m = _SHORT_DATE_RE.match(text)
    if not m:
        return False
    a, b = int(m.group(1)), int(m.group(2))
    return 1 <= a <= 31 and 1 <= b <= 31 and min(a, b) <= 12


def _utc_epoch_seconds(year: int, month: int, day: int, hour: int, minute: int, second: float, offset_sec: int) -> float:
    base = dt.datetime(year, month, day, tzinfo=dt.timezone.utc)
    return (base - _EPOCH).total_seconds() + hour * 3600.0 + minute * 60.0 + second - float(offset_sec)


def interpret_time_values(values: list[Any], dtype: pl.DataType | None = None) -> dict[str, Any]:
    """Strict Time column interpreter matching Classic R `.tsInterpretTime`."""
    n = len(values)
    if n == 0:
        return {"t": [], "status": "invalid", "affected_rows": [], "reason": "unsupported", "date_conventions": []}

    def _fallback(status: str, rows: list[int], reason: str = "unsupported") -> dict[str, Any]:
        return {
            "t": [float(i + 1) for i in range(n)],
            "status": status,
            "affected_rows": rows,
            "reason": reason,
            "date_conventions": [],
        }

    # Native Date / Datetime columns
    if dtype is not None and (dtype == pl.Date or isinstance(dtype, pl.Datetime)):
        epochs: list[float] = []
        bad: list[int] = []
        for idx, v in enumerate(values):
            if v is None:
                bad.append(idx)
                epochs.append(math.nan)
            elif isinstance(v, dt.datetime):
                v_utc = v.astimezone(dt.timezone.utc) if v.tzinfo else v.replace(tzinfo=dt.timezone.utc)
                epochs.append((v_utc - _EPOCH).total_seconds())
            elif isinstance(v, dt.date):
                v_utc = dt.datetime(v.year, v.month, v.day, tzinfo=dt.timezone.utc)
                epochs.append((v_utc - _EPOCH).total_seconds())
            else:
                bad.append(idx)
                epochs.append(math.nan)
        if bad:
            return _fallback("invalid", bad, "missing")
        return {"t": epochs, "status": "date", "affected_rows": [], "reason": None, "date_conventions": []}

    # Native numeric columns (including Decimal128)
    if dtype is not None and (dtype.is_float() or dtype.is_integer() or isinstance(dtype, pl.Decimal)):
        nums: list[float] = []
        bad = []
        for idx, v in enumerate(values):
            if v is None:
                bad.append(idx)
                nums.append(math.nan)
            else:
                f = float(v)
                if not math.isfinite(f):
                    bad.append(idx)
                nums.append(f)
        if bad:
            return _fallback("invalid", bad, "missing")
        return {"t": nums, "status": "numeric", "affected_rows": [], "reason": None, "date_conventions": []}

    # Text / Categorical / Enum values
    texts: list[str | None] = [None if v is None else str(v).strip() for v in values]
    bad_missing: list[int] = []
    for idx, t in enumerate(texts):
        if t is None or t == "" or t in _NONFINITE_STRS:
            bad_missing.append(idx)
    if bad_missing:
        return _fallback("invalid", bad_missing, "missing")

    non_null_texts = [t for t in texts if t is not None]
    if all(_NUMBER_RE.match(t) is not None for t in non_null_texts):
        nums_s: list[float] = []
        bad_nf: list[int] = []
        for idx, t in enumerate(non_null_texts):
            try:
                f = float(t)
            except ValueError:
                f = math.nan
            if not math.isfinite(f):
                bad_nf.append(idx)
            nums_s.append(f)
        if bad_nf:
            return _fallback("invalid", bad_nf, "missing")

        # Year.month ambiguity guard (e.g. "2001.1", "2001.10" where decimal order conflicts with calendar order)
        if all(_YEAR_MONTH_RE.match(t) is not None for t in non_null_texts):
            years_ym = [int(t.split(".")[0]) for t in non_null_texts]
            months_ym = [int(t.split(".")[1]) for t in non_null_texts]
            if all(y >= 1 and 1 <= m <= 12 for y, m in zip(years_ym, months_ym)):
                order_idx = sorted(range(n), key=lambda k: (nums_s[k], k))
                periods = [years_ym[k] * 12 + months_ym[k] for k in order_idx]
                ordered_vals = [nums_s[k] for k in order_idx]
                conflicts: set[int] = set()
                for j in range(n - 1):
                    pdiff = periods[j + 1] - periods[j]
                    vdiff = ordered_vals[j + 1] - ordered_vals[j]
                    if pdiff < 0 or (vdiff == 0.0 and pdiff != 0):
                        conflicts.add(order_idx[j])
                        conflicts.add(order_idx[j + 1])
                if conflicts:
                    return _fallback("ambiguous", sorted(conflicts), "yearMonth")
        return {"t": nums_s, "status": "numeric", "affected_rows": [], "reason": None, "date_conventions": []}

    # Strict date / datetime parsing
    kinds = ["invalid"] * n
    years = [0] * n
    months = [0] * n
    days = [0] * n
    hours = [0] * n
    minutes = [0] * n
    seconds = [0.0] * n
    offsets = [0] * n
    has_zone = [False] * n
    dmy_ok = [False] * n
    mdy_ok = [False] * n
    local_first = [0] * n
    local_second = [0] * n

    for idx, t in enumerate(non_null_texts):
        m = _DATE_RE.match(t)
        if not m:
            if _is_short_date(t):
                kinds[idx] = "ambiguous"
            continue
        date_txt = m.group(1)
        seps = re.sub(r"[0-9]", "", date_txt)
        if len(seps) != 2 or seps[0] != seps[1]:
            continue
        parts = re.split(r"[-/.]", date_txt)
        hr = int(m.group(2)) if m.group(2) else 0
        mn = int(m.group(3)) if m.group(3) else 0
        sec = float((m.group(4) or "0") + (m.group(5) or "")) if m.group(4) else 0.0
        if hr > 23 or mn > 59 or (not math.isfinite(sec)) or sec >= 60.0:
            continue
        zone = m.group(6) or ""
        off_s = 0
        if zone:
            has_zone[idx] = True
            if zone != "Z":
                z_clean = zone.replace(":", "")
                zh = int(z_clean[1:3])
                zm = int(z_clean[3:5])
                if zh > 23 or zm > 59:
                    continue
                off_s = (zh * 3600 + zm * 60) * (-1 if z_clean[0] == "-" else 1)
        hours[idx], minutes[idx], seconds[idx], offsets[idx] = hr, mn, sec, off_s

        if len(parts[0]) == 4:
            yr, mo, dy = int(parts[0]), int(parts[1]), int(parts[2])
            if _valid_gregorian_date(yr, mo, dy):
                years[idx], months[idx], days[idx] = yr, mo, dy
                kinds[idx] = "ymd"
        else:
            yr, p1, p2 = int(parts[2]), int(parts[0]), int(parts[1])
            years[idx] = yr
            local_first[idx], local_second[idx] = p1, p2
            dmy_ok[idx] = _valid_gregorian_date(yr, p2, p1)
            mdy_ok[idx] = _valid_gregorian_date(yr, p1, p2)
            if dmy_ok[idx] or mdy_ok[idx]:
                kinds[idx] = "local"

    inconsistent: list[int] = []
    local_indices = [i for i, k in enumerate(kinds) if k == "local"]
    all_dmy = False
    if local_indices:
        all_dmy = all(dmy_ok[i] for i in local_indices)
        all_mdy = all(mdy_ok[i] for i in local_indices)
        if all_dmy ^ all_mdy:
            for i in local_indices:
                if all_dmy:
                    days[i], months[i] = local_first[i], local_second[i]
                else:
                    months[i], days[i] = local_first[i], local_second[i]
        else:
            for i in local_indices:
                kinds[i] = "ambiguous" if (all_dmy and all_mdy) else "invalid"
            if not all_dmy and not all_mdy:
                inconsistent = list(local_indices)

    date_rows = [i for i, k in enumerate(kinds) if k in ("ymd", "local")]
    if date_rows and any(has_zone[i] for i in date_rows) and not all(has_zone[i] for i in date_rows):
        for i in date_rows:
            kinds[i] = "ambiguous"

    if inconsistent:
        return _fallback("invalid", inconsistent, "inconsistent")
    if any(k == "invalid" for k in kinds):
        return _fallback("invalid", [i for i, k in enumerate(kinds) if k == "invalid"])
    if any(k == "ambiguous" for k in kinds):
        return _fallback("ambiguous", [i for i, k in enumerate(kinds) if k == "ambiguous"])

    epochs_out: list[float] = []
    bad_range: list[int] = []
    for i in range(n):
        ep = _utc_epoch_seconds(years[i], months[i], days[i], hours[i], minutes[i], seconds[i], offsets[i])
        if (not math.isfinite(ep)) or ep < _LOWER_EPOCH or ep >= _UPPER_EPOCH:
            bad_range.append(i)
        epochs_out.append(ep)
    if bad_range:
        return _fallback("invalid", bad_range)

    conventions: list[str] = []
    if any(k == "ymd" for k in kinds):
        conventions.append("ymd")
    if local_indices:
        conventions.append("dmy" if all_dmy else "mdy")

    return {
        "t": epochs_out,
        "status": "date",
        "affected_rows": [],
        "reason": None,
        "date_conventions": conventions,
    }


def _epoch_to_iso_utc(epoch_sec: float) -> str:
    d = _EPOCH + dt.timedelta(seconds=epoch_sec)
    if d.microsecond:
        return d.strftime("%Y-%m-%dT%H:%M:%S.") + f"{d.microsecond:06d}".rstrip("0") + "Z"
    return d.strftime("%Y-%m-%dT%H:%M:%SZ")


def _epoch_to_display_utc(epoch_sec: float) -> str:
    d = _EPOCH + dt.timedelta(seconds=epoch_sec)
    return d.strftime("%Y-%m-%d %H:%M:%S")


# ── Complete Series Policy & Exact ACF / PACF / Bartlett Formulas ────────────


def complete_series(
    y: np.ndarray,
    missing_values: Literal["listwise", "longest"] = "listwise",
) -> dict[str, Any]:
    """Select complete calculation input matching Classic R `.tsCompleteSeries`."""
    arr = np.asarray(y, dtype=np.float64)
    n_total = len(arr)
    if bool(np.any(np.isinf(arr))):
        return {
            "y": np.array([], dtype=np.float64),
            "indices": [],
            "error": "The series contains infinite values. Resolve these values before calculating this output.",
            "note": None,
        }
    obs_mask = ~np.isnan(arr)
    obs_idx = np.flatnonzero(obs_mask)
    if len(obs_idx) == 0:
        return {
            "y": np.array([], dtype=np.float64),
            "indices": [],
            "error": "The selected series contains no observed values.",
            "note": None,
        }

    if len(obs_idx) == n_total:
        indices = list(range(n_total))
    elif missing_values == "listwise":
        indices = obs_idx.tolist()
    else:
        # Longest consecutive run of non-NA values (earliest on tie)
        best_start, best_len = 0, 0
        cur_start, cur_len = 0, 0
        for i, ok in enumerate(obs_mask.tolist()):
            if ok:
                if cur_len == 0:
                    cur_start = i
                cur_len += 1
                if cur_len > best_len:
                    best_start, best_len = cur_start, cur_len
            else:
                cur_len = 0
        indices = list(range(best_start, best_start + best_len))

    if len(indices) < 2:
        return {
            "y": np.array([], dtype=np.float64),
            "indices": [],
            "error": "The selected observations contain fewer than two values. Select a range with more observed values.",
            "note": None,
        }
    vals = arr[indices]
    if bool(np.all(vals == vals[0])) or float(np.ptp(vals)) == 0.0:
        return {
            "y": np.array([], dtype=np.float64),
            "indices": [],
            "error": "The selected observations contain no variation. This calculation requires varying observations.",
            "note": None,
        }

    note: str | None = None
    if len(indices) != n_total:
        if missing_values == "listwise":
            note = (
                f"Missing observations were omitted for this calculation ({len(indices)} of {n_total} "
                "observations retained), so the remaining observations are treated as consecutive time steps "
                "and any internal gaps are ignored."
            )
        else:
            note = (
                f"This calculation uses {len(indices)} of {n_total} observation steps: "
                f"steps {indices[0] + 1} to {indices[-1] + 1} in analysis order. "
                "The data and saved values are unchanged."
            )
    return {"y": vals, "indices": indices, "error": None, "note": note}


def compute_sample_acf(y: np.ndarray, max_lag: int) -> tuple[np.ndarray, np.ndarray]:
    """Exact sample autocorrelation matching R `stats::acf(y, plot=FALSE, lag.max=max_lag)`.

    Returns `(lags, r)` where `lags = [0, 1, ..., L]` and `r[0] == 1.0`.
    """
    arr = np.asarray(y, dtype=np.float64)
    n = len(arr)
    eff_lag = min(max(1, int(max_lag)), n - 1)
    d = arr - safe_mean(arr)
    scale = float(np.max(np.abs(d)))
    if scale == 0.0 or not math.isfinite(scale):
        return (np.arange(eff_lag + 1, dtype=np.int64), np.full(eff_lag + 1, np.nan))
    ds = d / scale
    c0 = float(np.dot(ds, ds))
    if c0 <= 0.0 or not math.isfinite(c0):
        return (np.arange(eff_lag + 1, dtype=np.int64), np.full(eff_lag + 1, np.nan))
    r = np.empty(eff_lag + 1, dtype=np.float64)
    r[0] = 1.0
    for k in range(1, eff_lag + 1):
        r[k] = float(np.dot(ds[: n - k], ds[k:])) / c0
    return (np.arange(eff_lag + 1, dtype=np.int64), r)


def compute_sample_pacf(y: np.ndarray, max_lag: int) -> tuple[np.ndarray, np.ndarray]:
    """Exact Yule-Walker / Durbin-Levinson PACF matching R `stats::pacf(y, plot=FALSE, lag.max=max_lag)`.

    Returns `(lags, pacf_vals)` where `lags = [1, 2, ..., L]`.
    """
    _, r_all = compute_sample_acf(y, max_lag)
    eff_lag = len(r_all) - 1
    if eff_lag < 1 or not bool(np.all(np.isfinite(r_all))):
        return (np.arange(1, eff_lag + 1, dtype=np.int64), np.full(max(0, eff_lag), np.nan))

    r = r_all[1:]  # r[0] is lag 1
    pacf = np.empty(eff_lag, dtype=np.float64)
    phi_prev = np.zeros(eff_lag, dtype=np.float64)

    for k in range(eff_lag):
        if k == 0:
            pacf[0] = r[0]
            phi_prev[0] = r[0]
        else:
            # r[k] corresponds to lag k+1
            num = r[k] - float(np.dot(phi_prev[:k], r[k - 1 :: -1]))
            den = 1.0 - float(np.dot(phi_prev[:k], r[:k]))
            if abs(den) < 1e-15:
                pacf[k:] = np.nan
                break
            phi_kk = num / den
            pacf[k] = phi_kk
            phi_new = phi_prev[:k] - phi_kk * phi_prev[k - 1 :: -1]
            phi_prev[:k] = phi_new
            phi_prev[k] = phi_kk
    return (np.arange(1, eff_lag + 1, dtype=np.int64), pacf)


def compute_acf_bartlett_bounds(r_pos: np.ndarray, n: int, ci_level: float = 0.95) -> np.ndarray:
    """Exact Bartlett MA(k-1) half-widths matching Classic `.tsAcfBartlett` & R `plot.acf(ci.type='ma')`."""
    r_arr = np.asarray(r_pos, dtype=np.float64)
    if len(r_arr) == 0:
        return np.array([], dtype=np.float64)
    z = float(sp_stats.norm.ppf(0.5 + 0.5 * ci_level))
    prec_sq = np.concatenate([[0.0], np.cumsum(r_arr[:-1] ** 2)])
    return z * np.sqrt((1.0 + 2.0 * prec_sq) / float(n))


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
            r_start_u = unwrap_component_scalar(row_start_raw)
            r_end_u = unwrap_component_scalar(row_end_raw)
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
                ts_u = unwrap_component_scalar(time_start_raw)
                te_u = unwrap_component_scalar(time_end_raw)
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
                    f"The selected Time variable ranges from {_epoch_to_display_utc(min(f_vals))} to "
                    f"{_epoch_to_display_utc(max(f_vals))} (UTC). "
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
    finite_mask = np.isfinite(y_arr)
    if int(np.sum(finite_mask)) < 1:
        return {"error": f"No finite observations to plot for '{y_label}'."}

    rows: list[dict[str, Any]] = []
    for idx, (tv, yv, rid) in enumerate(zip(t_list, y_list, base_rids)):
        if not math.isfinite(yv):
            continue
        rows.append(
            {
                "_row_id": int(rid),
                "step": idx,
                "t": _epoch_to_iso_utc(tv) if is_date else float(tv),
                "y": float(yv),
            }
        )
    df = pl.DataFrame(rows)
    y_fin = y_arr[finite_mask]
    y_lo, y_hi = float(np.min(y_fin)), float(np.max(y_fin))
    y_pad = 0.05 * (y_hi - y_lo) if y_hi > y_lo else 1.0
    y_domain = [y_lo - y_pad, y_hi + y_pad]
    y_scale = alt.Scale(domain=y_domain, zero=False)

    is_native_temporal = bool(
        is_date and time_meta and jg.vl_type_for_column(time_meta) == "temporal"
    )
    if is_native_temporal:
        x_enc = jg.temporal_x_encoding("t", title=x_label, meta=time_meta)
        x_tt = jg.temporal_tooltip("t", title=x_label, meta=time_meta)
    elif is_date:
        x_enc = alt.X("t:T", title=x_label)
        x_tt = alt.Tooltip("t:T", title=x_label)
    else:
        x_enc = alt.X("t:Q", title=x_label, scale=alt.Scale(zero=False))
        x_tt = alt.Tooltip("t:Q", format=".3f", title=x_label)

    y_ax_kw, y_eff_title = _semantic_axis_kwargs(dep_meta, y_label)
    y_tt_fmt = _tooltip_format_for_meta(dep_meta)
    y_enc = (
        alt.Y("y:Q", title=y_eff_title, scale=y_scale, axis=alt.Axis(**y_ax_kw))
        if y_ax_kw
        else alt.Y("y:Q", title=y_eff_title, scale=y_scale)
    )

    main_layers: list[alt.Chart] = []
    if plot_type in ("line", "both"):
        main_layers.append(
            alt.Chart(df)
            .mark_line(strokeWidth=1.8, clip=True)
            .encode(x=x_enc, y=y_enc, order=alt.Order("step:Q"))
        )
    if plot_type in ("points", "both"):
        sel = alt.selection_point(name="jasp_select", fields=["_row_id"], toggle=True)
        tt = [
            alt.Tooltip("_row_id:Q", title="Row"),
            x_tt,
            alt.Tooltip("y:Q", format=y_tt_fmt, title=y_eff_title),
        ]
        main_layers.append(
            alt.Chart(df)
            .mark_circle(size=42, clip=True)
            .encode(
                x=x_enc,
                y=y_enc,
                opacity=alt.when(sel).then(alt.value(0.9)).otherwise(alt.value(0.25)),
                tooltip=tt,
            )
            .add_params(sel)
        )

    main_w = width - 110 if distribution != "none" else width
    main_chart = (
        alt.layer(*main_layers).properties(width=main_w, height=height)
        if len(main_layers) > 1
        else main_layers[0].properties(width=main_w, height=height)
    )

    if distribution == "none" or len(y_fin) < 2:
        return {"chart": main_chart, "width": width, "height": height}

    # Right marginal distribution (shared y-domain)
    right_w = 96
    if distribution == "density" and float(np.ptp(y_fin)) > 0.0:
        yg, dg, _ = fft_gaussian_kde(y_fin, n_grid=128)
        dens_df = pl.DataFrame({"y": yg.tolist(), "d": dg.tolist()})
        # VL6 Rule #5: NO order / line=True on horizontal area -> split area + line cleanly
        area = (
            alt.Chart(dens_df)
            .mark_area(orient="horizontal", opacity=0.35, clip=True)
            .encode(
                x=alt.X("d:Q", title=None, axis=alt.Axis(labels=False, ticks=False, grid=False)),
                y=alt.Y("y:Q", title=None, axis=alt.Axis(labels=False, ticks=False, grid=False), scale=y_scale),
            )
        )
        outline = (
            alt.Chart(dens_df)
            .mark_line(strokeWidth=1.5, clip=True)
            .encode(
                x=alt.X("d:Q", title=None, axis=alt.Axis(labels=False, ticks=False, grid=False)),
                y=alt.Y("y:Q", title=None, axis=alt.Axis(labels=False, ticks=False, grid=False), scale=y_scale),
                order=alt.Order("y:Q"),
            )
        )
        right_panel = alt.layer(area, outline).properties(width=right_w, height=height)
    else:
        edges, _ = jg.histogram_bin_edges(y_fin, bin_width_type="sturges")
        cnts, _ = np.histogram(y_fin, bins=edges)
        hist_df = pl.DataFrame(
            {
                "b0": edges[:-1].tolist(),
                "b1": edges[1:].tolist(),
                "count": [int(c) for c in cnts.tolist()],
            }
        )
        right_panel = (
            alt.Chart(hist_df)
            .mark_bar(opacity=0.65, clip=True)
            .encode(
                x=alt.X("count:Q", title=None, axis=alt.Axis(labels=False, ticks=False, grid=False)),
                y=alt.Y(
                    "b0:Q",
                    bin=alt.Bin(binned=True),
                    title=None,
                    axis=alt.Axis(labels=False, ticks=False, grid=False),
                    scale=y_scale,
                ),
                y2="b1:Q",
            )
            .properties(width=right_w, height=height)
        )

    combined = alt.hconcat(main_chart, right_panel, spacing=6).resolve_scale(y="shared")
    return {"chart": combined, "width": width, "height": height}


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
    rows: list[dict[str, Any]] = []
    for i in range(lag, n):
        yt = y_list[i]
        ylag = y_list[i - lag]
        if math.isfinite(yt) and math.isfinite(ylag):
            rows.append({"_row_id": int(base_rids[i]), "x": float(ylag), "y": float(yt)})
    if len(rows) < 2:
        return {"error": f"Fewer than 2 complete lagged pairs available at lag {lag}."}

    df = pl.DataFrame(rows)
    x_arr = df.get_column("x").to_numpy()
    y_arr = df.get_column("y").to_numpy()
    lo = float(min(np.min(x_arr), np.min(y_arr)))
    hi = float(max(np.max(x_arr), np.max(y_arr)))
    pad = 0.05 * (hi - lo) if hi > lo else 1.0
    dom = [lo - pad, hi + pad]

    ax_kw, base_y_title = _semantic_axis_kwargs(dep_meta, y_label)
    tt_fmt = _tooltip_format_for_meta(dep_meta)
    x_title = f"{base_y_title} (t - {lag})"
    y_title = f"{base_y_title} (t)"
    x_scale = alt.Scale(domain=dom, zero=False)
    y_scale = alt.Scale(domain=dom, zero=False)
    x_enc_lag = (
        alt.X("x:Q", title=x_title, scale=x_scale, axis=alt.Axis(**ax_kw))
        if ax_kw
        else alt.X("x:Q", title=x_title, scale=x_scale)
    )
    y_enc_lag = (
        alt.Y("y:Q", title=y_title, scale=y_scale, axis=alt.Axis(**ax_kw))
        if ax_kw
        else alt.Y("y:Q", title=y_title, scale=y_scale)
    )

    sel = alt.selection_point(name="jasp_select", fields=["_row_id"], toggle=True)
    pts = (
        alt.Chart(df)
        .mark_circle(size=48, clip=True)
        .encode(
            x=x_enc_lag,
            y=y_enc_lag,
            opacity=alt.when(sel).then(alt.value(0.85)).otherwise(alt.value(0.25)),
            tooltip=[
                alt.Tooltip("_row_id:Q", title="Row"),
                alt.Tooltip("x:Q", format=tt_fmt, title=x_title),
                alt.Tooltip("y:Q", format=tt_fmt, title=y_title),
            ],
        )
        .add_params(sel)
    )

    layers: list[alt.Chart] = [pts]
    if add_regression:
        fit = fit_smoother_1d(
            x_arr,
            y_arr,
            method="lm" if regression_type == "linear" else "loess",
            ci_level=ci_level,
        )
        if fit is not None:
            xg, yh, clo, chi = fit
            fit_df = pl.DataFrame({"x": xg.tolist(), "y": yh.tolist(), "lo": clo.tolist(), "hi": chi.tolist()})
            if add_ci:
                y_lo_enc = (
                    alt.Y("lo:Q", title=y_title, scale=y_scale, axis=alt.Axis(**ax_kw))
                    if ax_kw
                    else alt.Y("lo:Q", title=y_title, scale=y_scale)
                )
                ribbon = (
                    alt.Chart(fit_df)
                    .mark_area(opacity=0.2, clip=True)
                    .encode(
                        x=x_enc_lag,
                        y=y_lo_enc,
                        y2="hi:Q",
                    )
                )
                layers.insert(0, ribbon)
            line = (
                alt.Chart(fit_df)
                .mark_line(strokeWidth=2.0, clip=True)
                .encode(
                    x=x_enc_lag,
                    y=y_enc_lag,
                )
            )
            layers.append(line)

    chart = alt.layer(*layers).properties(width=width, height=height)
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

    # Confidence bounds (PACF always uses white-noise bounds)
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
            # Bartlett MA(k-1) bounds on positive lags only
            se_pos = compute_acf_bartlett_bounds(pos_vals, n_used, ci_level)
            band_lags = [float(lg) for lg in pos_lags.tolist()]
            band_upper = se_pos.tolist()
            band_lower = (-se_pos).tolist()

    stem_df = pl.DataFrame(
        {
            "lag": [int(lg) for lg in lags.tolist()],
            "val": [float(v) for v in vals.tolist()],
            "zero": [0.0] * len(lags),
        }
    )

    x_min = float(min(lags)) - 0.4
    x_max = float(max(lags)) + 0.4
    all_y = list(vals.tolist()) + band_upper + band_lower + [0.0]
    y_lo = min(-0.1, float(min(all_y)) - 0.05)
    y_hi = max(0.1, float(max(all_y)) + 0.05)

    int_ticks = [int(lg) for lg in lags.tolist()]
    if len(int_ticks) > 15:
        step = max(1, int(math.ceil(len(int_ticks) / 10.0)))
        int_ticks = int_ticks[::step]

    x_axis = alt.Axis(values=int_ticks, format="d", title="Lag")
    x_scale = alt.Scale(domain=[x_min, x_max], zero=False)
    y_scale = alt.Scale(domain=[y_lo, y_hi], zero=False)

    layers: list[alt.Chart] = []
    if show_ci and band_lags:
        if len(band_lags) == 1:
            # 1-lag ribbon needs width to render visibly
            b_df = pl.DataFrame(
                {
                    "lag": [band_lags[0] - 0.35, band_lags[0] + 0.35],
                    "lower": [band_lower[0], band_lower[0]],
                    "upper": [band_upper[0], band_upper[0]],
                }
            )
        else:
            b_df = pl.DataFrame({"lag": band_lags, "lower": band_lower, "upper": band_upper})
        layers.append(
            alt.Chart(b_df)
            .mark_area(opacity=0.18, clip=True)
            .encode(
                x=alt.X("lag:Q", axis=x_axis, scale=x_scale, title="Lag"),
                y=alt.Y("lower:Q", scale=y_scale, title=kind),
                y2="upper:Q",
            )
        )
        layers.append(
            alt.Chart(b_df)
            .mark_line(strokeDash=[4, 3], strokeWidth=1.0, opacity=0.65, clip=True)
            .encode(
                x=alt.X("lag:Q", axis=x_axis, scale=x_scale, title="Lag"),
                y=alt.Y("upper:Q", scale=y_scale, title=kind),
            )
        )
        layers.append(
            alt.Chart(b_df)
            .mark_line(strokeDash=[4, 3], strokeWidth=1.0, opacity=0.65, clip=True)
            .encode(
                x=alt.X("lag:Q", axis=x_axis, scale=x_scale, title="Lag"),
                y=alt.Y("lower:Q", scale=y_scale, title=kind),
            )
        )

    zero_df = pl.DataFrame({"y0": [0.0]})
    layers.append(
        alt.Chart(zero_df)
        .mark_rule(opacity=0.5, strokeWidth=1.0, clip=True)
        .encode(y=alt.Y("y0:Q", scale=y_scale, title=kind))
    )

    layers.append(
        alt.Chart(stem_df)
        .mark_rule(strokeWidth=2.0, clip=True)
        .encode(
            x=alt.X("lag:Q", axis=x_axis, scale=x_scale, title="Lag"),
            y=alt.Y("zero:Q", scale=y_scale, title=kind),
            y2="val:Q",
            tooltip=[
                alt.Tooltip("lag:Q", format="d", title="Lag"),
                alt.Tooltip("val:Q", format=".4f", title=kind),
            ],
        )
    )
    layers.append(
        alt.Chart(stem_df)
        .mark_circle(size=36, clip=True)
        .encode(
            x=alt.X("lag:Q", axis=x_axis, scale=x_scale, title="Lag"),
            y=alt.Y("val:Q", scale=y_scale, title=kind),
            tooltip=[
                alt.Tooltip("lag:Q", format="d", title="Lag"),
                alt.Tooltip("val:Q", format=".4f", title=kind),
            ],
        )
    )

    chart = alt.layer(*layers).properties(width=width, height=height)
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
