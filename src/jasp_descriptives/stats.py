"""Exact statistical computations for NEO JASP Descriptives (matching Official R / SPSS formulas)."""

from __future__ import annotations

import hashlib
import math
from typing import Any, Literal, Sequence

import numpy as np
from jasp_graphs import histogram_bin_edges
from jasp_stats import (
    QuantileType,
    bw_nrd0,
    ordinal_quantile,
    ordinal_quantile_type,
    r_quantile,
    r_quantile_scalar,
    shapiro_wilk,
)
from scipy import stats as sp_stats

AssociationUse = Literal["everything", "complete.obs", "pairwise.complete.obs"]
MeanCiMethod = Literal["oneSampleTTest", "normalModel", "bootstrap"]
SpreadCiMethod = Literal["chiSquaredModel", "bootstrap"]

_ORDINAL_SUPPORTED_QTYPES = frozenset({1, 3})


def safe_mean(values: np.ndarray) -> float:
    """Overflow-safe arithmetic mean for finite arrays."""
    arr = np.asarray(values, dtype=np.float64)
    n = len(arr)
    if n == 0:
        return math.nan
    with np.errstate(over="ignore", invalid="ignore"):
        mu = float(np.mean(arr))
    if math.isfinite(mu):
        return mu
    scale = float(np.max(np.abs(arr)))
    if scale == 0.0 or not math.isfinite(scale):
        return math.nan
    return float(np.mean(arr / scale)) * scale


def safe_std(values: np.ndarray, *, ddof: int = 1) -> float:
    """Scale-invariant standard deviation that avoids overflow/underflow on extreme scales."""
    arr = np.asarray(values, dtype=np.float64)
    n = len(arr)
    if n <= ddof or not bool(np.all(np.isfinite(arr))):
        return math.nan
    if bool(np.all(arr == arr[0])):
        return 0.0
    mu = safe_mean(arr)
    if not math.isfinite(mu):
        return math.nan
    d = arr - mu
    scale = float(np.max(np.abs(d)))
    if scale == 0.0:
        return 0.0
    if not math.isfinite(scale):
        return math.nan
    ds = d / scale
    return float(scale * math.sqrt(float(np.dot(ds, ds)) / (n - ddof)))


def safe_var(values: np.ndarray, *, ddof: int = 1) -> float:
    """Scale-safe sample variance (returns Inf without warning only when sd^2 genuinely overflows float64)."""
    sd = safe_std(values, ddof=ddof)
    if not math.isfinite(sd):
        return math.nan
    with np.errstate(over="ignore"):
        return float(sd * sd)


def safe_bw_nrd0(values: np.ndarray) -> float:
    """Scale-invariant Silverman rule-of-thumb bandwidth matching R `stats::bw.nrd0`."""
    arr = np.asarray(values, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    n = len(arr)
    if n < 2:
        return 1.0
    if bool(np.all(arr == arr[0])):
        lo = abs(float(arr[0])) if abs(float(arr[0])) > 0.0 else 1.0
        return 0.9 * lo * (n ** (-0.2))
    mu = safe_mean(arr)
    d = arr - mu
    scale = float(np.max(np.abs(d)))
    if scale == 0.0 or not math.isfinite(scale):
        return 1.0
    return float(bw_nrd0(d / scale)) * scale


def safe_corrcoef_pair(xi: np.ndarray, xj: np.ndarray) -> float:
    """Scale-invariant Pearson correlation between two equal-length finite arrays."""
    n = len(xi)
    if n < 2:
        return math.nan
    di = xi - safe_mean(xi)
    dj = xj - safe_mean(xj)
    si = float(np.max(np.abs(di)))
    sj = float(np.max(np.abs(dj)))
    if si == 0.0 or sj == 0.0 or not (math.isfinite(si) and math.isfinite(sj)):
        return math.nan
    ui = di / si
    uj = dj / sj
    denom = math.sqrt(float(np.dot(ui, ui)) * float(np.dot(uj, uj)))
    if denom == 0.0 or not math.isfinite(denom):
        return math.nan
    r = float(np.dot(ui, uj)) / denom
    return float(max(-1.0, min(1.0, r)))


def safe_cov_pair(xi: np.ndarray, xj: np.ndarray, *, ddof: int = 1) -> float:
    """Scale-safe sample covariance between two equal-length finite arrays."""
    n = len(xi)
    if n <= ddof:
        return math.nan
    di = xi - safe_mean(xi)
    dj = xj - safe_mean(xj)
    si = float(np.max(np.abs(di)))
    sj = float(np.max(np.abs(dj)))
    if si == 0.0 or sj == 0.0:
        return 0.0
    if not (math.isfinite(si) and math.isfinite(sj)):
        return math.nan
    ui = di / si
    uj = dj / sj
    scaled_cov = float(np.dot(ui, uj)) / (n - ddof)
    with np.errstate(over="ignore"):
        return float((scaled_cov * si) * sj)


def fft_gaussian_kde(
    values: np.ndarray,
    *,
    n_grid: int = 512,
    bw: float | None = None,
    cut: float = 3.0,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Fast O(N + M log M) binned FFT Gaussian KDE matching R `stats::density.default`.

    Returns `(x_grid, y_density, bandwidth)`.
    """
    arr = np.asarray(values, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    n = len(arr)
    if n < 2:
        raise ValueError("KDE requires at least 2 finite values")
    bandwidth = bw if (bw is not None and bw > 0.0) else safe_bw_nrd0(arr)
    if bandwidth <= 0.0 or not math.isfinite(bandwidth):
        raise ValueError("KDE bandwidth must be positive and finite")

    # Standardize to O(1) coordinates so FFT frequency / step arithmetic never overflows or underflows.
    mu = safe_mean(arr)
    d = arr - mu
    scale = max(float(np.max(np.abs(d))), bandwidth)
    if scale <= 0.0 or not math.isfinite(scale):
        scale = 1.0
    u = d / scale
    bw_u = bandwidth / scale

    lo = float(u.min()) - cut * bw_u
    hi = float(u.max()) + cut * bw_u
    if hi <= lo:
        hi = lo + 1.0
    # R pads the FFT grid by `2 * n_grid` with linear binning (`massdist`).
    m = 1
    while m < n_grid:
        m <<= 1
    step = (hi - lo) / (m - 1)
    # Linearly bin observations onto grid indices [0, m-1]
    pos = (u - lo) / step
    idx_lo = np.floor(pos).astype(np.int64)
    frac = pos - idx_lo
    weights = np.zeros(2 * m, dtype=np.float64)
    valid_lo = (idx_lo >= 0) & (idx_lo < m)
    valid_hi = (idx_lo + 1 >= 0) & (idx_lo + 1 < m)
    np.add.at(weights, idx_lo[valid_lo], (1.0 - frac[valid_lo]) / n)
    np.add.at(weights, idx_lo[valid_hi] + 1, frac[valid_hi] / n)

    # Exact Gaussian kernel in frequency domain (mirrors R `density.default` kords)
    kords = np.fft.fftfreq(2 * m, d=step)
    kernel_ft = np.exp(-2.0 * (math.pi * bw_u * kords) ** 2)
    y_full = np.fft.ifft(np.fft.fft(weights) * kernel_ft).real / step
    with np.errstate(over="ignore", under="ignore"):
        y_grid = np.maximum(0.0, y_full[:m]) / scale
    x_grid = mu + np.linspace(lo, hi, m) * scale
    return x_grid, y_grid, bandwidth


def compute_mode_continuous(values: np.ndarray) -> tuple[float, int]:
    """Highest-density mode & mode count over `n=2^15` FFT Gaussian KDE.

    Uses exact `argmax(y_grid)` and a `1e-4 * max_y` peak prominence threshold, avoiding two
    defects in upstream R's `.descriptivesComputeModeContinuous`: (1) `posic <- re[diff(re) > 1]`
    shifts interior peaks left by 1 grid step and misses boundary peaks at grid index 0 (e.g.
    `contExpon`), and (2) unthresholded `diff(y)` counts numerical ~1e-16 ripples as modes.
    """
    arr = np.asarray(values, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    n = len(arr)
    if n == 0:
        return (math.nan, 0)
    if n == 1:
        return (float(arr[0]), 1)
    if bool(np.all(arr == arr[0])) or float(np.ptp(arr)) == 0.0:
        return (float(arr[0]), 1)

    x_grid, y_grid, _ = fft_gaussian_kde(arr, n_grid=32768)
    peak_idx = int(np.argmax(y_grid))
    mode_val = float(x_grid[peak_idx])

    # Count distinct interior local maxima (ignoring negligible numerical ripples)
    max_y = float(y_grid[peak_idx])
    if max_y <= 0.0:
        return (mode_val, 1)
    left = y_grid[1:-1] >= y_grid[:-2]
    right = y_grid[1:-1] > y_grid[2:]
    prominent = y_grid[1:-1] > (max_y * 1e-4)
    num_modes = int(np.sum(left & right & prominent))
    return (mode_val, max(1, num_modes))


def compute_mode_discrete(values: Sequence[str], level_order: Sequence[str] | None = None) -> tuple[str | None, int]:
    """Most frequent observed value (and count of tied modes), preserving level order on ties."""
    if not values:
        return (None, 0)
    counts: dict[str, int] = {}
    order: list[str] = []
    if level_order:
        for lv in level_order:
            counts[str(lv)] = 0
            order.append(str(lv))
    for v in values:
        s = str(v)
        if s not in counts:
            counts[s] = 0
            order.append(s)
        counts[s] += 1
    max_c = max(counts.values())
    if max_c == 0:
        return (None, 0)
    modes = [lv for lv in order if counts[lv] == max_c]
    return (modes[0], len(modes))


def skewness_spss(values: np.ndarray) -> float:
    """SPSS adjusted Fisher-Pearson skewness G1 (matches Official `.descriptivesSkewness`)."""
    arr = np.asarray(values, dtype=np.float64)
    n = len(arr)
    if n < 3 or not bool(np.all(np.isfinite(arr))):
        return math.nan
    if bool(np.all(arr == arr[0])) or float(np.ptp(arr)) == 0.0:
        return math.nan
    d = arr - safe_mean(arr)
    scale = float(np.max(np.abs(d)))
    if scale == 0.0 or not math.isfinite(scale):
        return math.nan
    ds = d / scale
    sd_s = math.sqrt(float(np.dot(ds, ds)) / (n - 1.0))
    if sd_s == 0.0 or not math.isfinite(sd_s):
        return math.nan
    z = ds / sd_s
    return float((n / ((n - 1.0) * (n - 2.0))) * np.sum(z**3))


def ses_spss(n: int) -> float:
    """Standard error of SPSS skewness (matches Official `.descriptivesSES`)."""
    if n < 3:
        return math.nan
    return math.sqrt((6.0 * n * (n - 1.0)) / ((n - 2.0) * (n + 1.0) * (n + 3.0)))


def kurtosis_spss(values: np.ndarray) -> float:
    """SPSS excess kurtosis G2 (matches Official `.descriptivesKurtosis`)."""
    arr = np.asarray(values, dtype=np.float64)
    n = len(arr)
    if n < 4 or not bool(np.all(np.isfinite(arr))):
        return math.nan
    if bool(np.all(arr == arr[0])) or float(np.ptp(arr)) == 0.0:
        return math.nan
    d = arr - safe_mean(arr)
    scale = float(np.max(np.abs(d)))
    if scale == 0.0 or not math.isfinite(scale):
        return math.nan
    ds = d / scale
    sd_s = math.sqrt(float(np.dot(ds, ds)) / (n - 1.0))
    if sd_s == 0.0 or not math.isfinite(sd_s):
        return math.nan
    z = ds / sd_s
    z4_sum = float(np.sum(z**4))
    term1 = (n * (n + 1.0)) / ((n - 1.0) * (n - 2.0) * (n - 3.0)) * z4_sum
    term2 = (3.0 * (n - 1.0) ** 2) / ((n - 2.0) * (n - 3.0))
    return float(term1 - term2)


def sek_spss(n: int) -> float:
    """Standard error of SPSS kurtosis (matches Official `.descriptivesSEK`)."""
    if n < 4:
        return math.nan
    ses = ses_spss(n)
    return 2.0 * ses * math.sqrt((n * n - 1.0) / ((n - 3.0) * (n + 5.0)))


def geometric_mean(values: np.ndarray) -> float:
    arr = np.asarray(values, dtype=np.float64)
    arr = arr[~np.isnan(arr)]
    if len(arr) == 0 or bool(np.any(arr <= 0.0)):
        return math.nan
    if bool(np.any(np.isposinf(arr))):
        return math.inf
    return float(np.exp(np.mean(np.log(arr))))


def harmonic_mean(values: np.ndarray) -> float:
    arr = np.asarray(values, dtype=np.float64)
    arr = arr[~np.isnan(arr)]
    if len(arr) == 0 or bool(np.any(arr <= 0.0)):
        return math.nan
    if bool(np.all(np.isposinf(arr))):
        return math.inf
    with np.errstate(divide="ignore"):
        mean_inv = float(np.mean(1.0 / arr))
    if mean_inv == 0.0:
        return math.inf
    return float(1.0 / mean_inv)


def mad_stats(values: np.ndarray) -> tuple[float, float]:
    """Return `(MAD, MAD_robust)` matching R `mad(x, constant=1)` and `mad(x, constant=1.4826)`."""
    arr = np.asarray(values, dtype=np.float64)
    arr = arr[~np.isnan(arr)]
    if len(arr) == 0:
        return (math.nan, math.nan)
    if bool(np.all(arr == arr[0])) and bool(np.all(np.isfinite(arr))):
        return (0.0, 0.0)
    med = r_quantile_scalar(arr, 0.5, qtype=7)
    if not math.isfinite(med):
        return (math.nan, math.nan)
    with np.errstate(invalid="ignore"):
        diffs = np.abs(arr - med)
    raw_mad = r_quantile_scalar(diffs, 0.5, qtype=7)
    if math.isnan(raw_mad):
        return (math.nan, math.nan)
    return (raw_mad, 1.4826 * raw_mad)


def _bootstrap_seed(tag: str) -> int:
    digest = hashlib.blake2b(tag.encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(digest, "little")


def _bootstrap_stat_ci(
    values: np.ndarray,
    stat_kind: Literal["mean", "sd", "var"],
    ci_level: float,
    n_boot: int,
    seed_tag: str,
) -> tuple[float, float]:
    """Memory-bounded deterministic percentile bootstrap CI."""
    n = len(values)
    if n < 2 or n_boot < 1 or not bool(np.all(np.isfinite(values))):
        return (math.nan, math.nan)
    if bool(np.all(values == values[0])) or float(np.ptp(values)) == 0.0:
        c = float(values[0]) if stat_kind == "mean" else 0.0
        return (c, c)
    rng = np.random.default_rng(_bootstrap_seed(seed_tag))
    draws = np.empty(n_boot, dtype=np.float64)
    # Chunk to cap peak memory at ~8 MiB regardless of n * n_boot
    mu0 = safe_mean(values)
    d0 = values - mu0
    scale = float(np.max(np.abs(d0)))
    scaled = d0 / scale if (scale > 0.0 and math.isfinite(scale)) else d0
    max_elems = 1_000_000
    chunk = max(1, min(n_boot, max_elems // max(1, n)))
    pos = 0
    while pos < n_boot:
        b = min(chunk, n_boot - pos)
        idx = rng.integers(0, n, size=(b, n))
        sample = scaled[idx]
        if stat_kind == "mean":
            draws[pos : pos + b] = mu0 + np.mean(sample, axis=1) * scale
        elif stat_kind == "sd":
            draws[pos : pos + b] = np.std(sample, axis=1, ddof=1) * scale
        else:
            with np.errstate(over="ignore"):
                draws[pos : pos + b] = np.var(sample, axis=1, ddof=1) * (scale * scale)
        pos += b
    alpha = 1.0 - ci_level
    lo, hi = r_quantile(draws, [alpha / 2.0, 1.0 - alpha / 2.0], qtype=7).tolist()
    return (float(lo), float(hi))


def mean_ci(
    values: np.ndarray,
    *,
    ci_level: float = 0.95,
    method: MeanCiMethod = "oneSampleTTest",
    n_boot: int = 1000,
    seed_tag: str = "mean",
) -> tuple[float, float]:
    n = len(values)
    if n < 2 or not bool(np.all(np.isfinite(values))):
        return (math.nan, math.nan)
    if method == "oneSampleTTest":
        if len(np.unique(values)) <= 2:
            return (math.nan, math.nan)
        mu = safe_mean(values)
        se = safe_std(values, ddof=1) / math.sqrt(n)
        alpha = 1.0 - ci_level
        crit = float(sp_stats.t.ppf(1.0 - alpha / 2.0, df=n - 1))
        return (mu - crit * se, mu + crit * se)
    if method == "normalModel":
        mu = safe_mean(values)
        if bool(np.all(values == values[0])) or float(np.ptp(values)) == 0.0:
            return (mu, mu)
        se = safe_std(values, ddof=1) / math.sqrt(n)
        alpha = 1.0 - ci_level
        crit = float(sp_stats.norm.ppf(1.0 - alpha / 2.0))
        return (mu - crit * se, mu + crit * se)
    return _bootstrap_stat_ci(values, "mean", ci_level, n_boot, seed_tag)


def variance_ci(
    values: np.ndarray,
    *,
    ci_level: float = 0.95,
    method: SpreadCiMethod = "chiSquaredModel",
    n_boot: int = 1000,
    seed_tag: str = "var",
) -> tuple[float, float]:
    n = len(values)
    if n < 2 or not bool(np.all(np.isfinite(values))):
        return (math.nan, math.nan)
    if method == "chiSquaredModel":
        if bool(np.all(values == values[0])) or float(np.ptp(values)) == 0.0:
            return (0.0, 0.0)
        sd = safe_std(values, ddof=1)
        if not math.isfinite(sd):
            return (math.nan, math.nan)
        df = n - 1
        alpha = 1.0 - ci_level
        chi_hi = float(sp_stats.chi2.ppf(1.0 - alpha / 2.0, df=df))
        chi_lo = float(sp_stats.chi2.ppf(alpha / 2.0, df=df))
        with np.errstate(over="ignore"):
            v_lo = float(np.float64(sd * math.sqrt(df / chi_hi)) ** 2)
            v_hi = float(np.float64(sd * math.sqrt(df / chi_lo)) ** 2)
        return (v_lo, v_hi)
    return _bootstrap_stat_ci(values, "var", ci_level, n_boot, seed_tag)


def sd_ci(
    values: np.ndarray,
    *,
    ci_level: float = 0.95,
    method: SpreadCiMethod = "chiSquaredModel",
    n_boot: int = 1000,
    seed_tag: str = "sd",
) -> tuple[float, float]:
    if method == "chiSquaredModel":
        n = len(values)
        if n < 2 or not bool(np.all(np.isfinite(values))):
            return (math.nan, math.nan)
        if bool(np.all(values == values[0])) or float(np.ptp(values)) == 0.0:
            return (0.0, 0.0)
        sd = safe_std(values, ddof=1)
        if not math.isfinite(sd):
            return (math.nan, math.nan)
        df = n - 1
        alpha = 1.0 - ci_level
        chi_hi = float(sp_stats.chi2.ppf(1.0 - alpha / 2.0, df=df))
        chi_lo = float(sp_stats.chi2.ppf(alpha / 2.0, df=df))
        return (float(sd * math.sqrt(df / chi_hi)), float(sd * math.sqrt(df / chi_lo)))
    return _bootstrap_stat_ci(values, "sd", ci_level, n_boot, seed_tag)


def _pair_cov_or_cor(
    xi: np.ndarray,
    xj: np.ndarray,
    *,
    kind: Literal["covariance", "correlation"],
    same_col: bool,
) -> float:
    const_i = bool(np.all(xi == xi[0])) or float(np.ptp(xi)) == 0.0
    const_j = bool(np.all(xj == xj[0])) or float(np.ptp(xj)) == 0.0
    if kind == "covariance":
        if const_i or const_j:
            return 0.0
        return safe_cov_pair(xi, xj, ddof=1)
    if const_i or const_j:
        return math.nan
    if same_col:
        return 1.0
    return safe_corrcoef_pair(xi, xj)


def association_matrix(
    columns: list[np.ndarray],
    *,
    kind: Literal["covariance", "correlation"],
    use: AssociationUse = "everything",
) -> np.ndarray:
    """Compute covariance or Pearson correlation matrix matching R `cov`/`cor` `use` modes."""
    p = len(columns)
    mat = np.full((p, p), np.nan, dtype=np.float64)
    if p == 0:
        return mat
    data = np.column_stack([np.asarray(c, dtype=np.float64) for c in columns])
    n = data.shape[0]
    if n == 0:
        return mat

    if use == "everything":
        for i in range(p):
            for j in range(i, p):
                xi, xj = data[:, i], data[:, j]
                if kind == "correlation" and i == j:
                    # R `cor(x, use="everything")` always puts 1 on the diagonal (when n >= 1)
                    val = 1.0
                elif n < 2 or np.any(~np.isfinite(xi)) or np.any(~np.isfinite(xj)):
                    val = math.nan
                else:
                    val = _pair_cov_or_cor(xi, xj, kind=kind, same_col=(i == j))
                mat[i, j] = mat[j, i] = val
        return mat

    if use == "complete.obs":
        complete_mask = np.all(np.isfinite(data), axis=1)
        clean = data[complete_mask]
        if clean.shape[0] < 2:
            return mat
        for i in range(p):
            for j in range(i, p):
                if kind == "correlation" and i == j:
                    # R `cor(x, use="complete.obs")` with >=2 complete rows sets diag to 1.0
                    val = 1.0
                else:
                    val = _pair_cov_or_cor(clean[:, i], clean[:, j], kind=kind, same_col=(i == j))
                mat[i, j] = mat[j, i] = val
        return mat

    # pairwise.complete.obs
    for i in range(p):
        for j in range(i, p):
            mask = np.isfinite(data[:, i]) & np.isfinite(data[:, j])
            xi, xj = data[mask, i], data[mask, j]
            if len(xi) < 2:
                val = math.nan
            else:
                val = _pair_cov_or_cor(xi, xj, kind=kind, same_col=(i == j))
            mat[i, j] = mat[j, i] = val
    return mat


def stem_and_leaf(
    values: np.ndarray,
    *,
    scale: float = 1.0,
    width: int = 120,
    atom: float = 1e-8,
) -> tuple[list[tuple[str, str]], str]:
    """Port of R `graphics::stem` (Becker, Chambers & Wilks 1988).

    Returns `(rows, footnote)` where each row is `(stem_str, leaf_str)`.
    """
    arr = np.asarray(values, dtype=np.float64)
    arr = np.sort(arr[np.isfinite(arr)])
    n = len(arr)
    if n < 2:
        raise ValueError("A stem and leaf table could not be made because there are fewer than 2 non-missing observations")

    scale = max(float(scale), 1e-4)
    if arr[-1] > arr[0]:
        r = atom + (arr[-1] - arr[0]) / scale
        c_val = 10.0 ** (1.0 - math.floor(math.log10(r)))
        mm = min(2, max(0, int(r * c_val / 25.0)))
        k = 3 * mm + 2 - 150 // (n + 50)
        if (k - 1) * (k - 2) * (k - 5) == 0:
            c_val *= 10.0
        # Choose multiplier mu in {20, 10, 5}
        if k * (k - 4) * (k - 8) == 0:
            mu = 5
        elif (k - 1) * (k - 5) * (k - 6) == 0:
            mu = 20
        else:
            mu = 10
    else:
        r = atom + abs(arr[0]) / scale
        c_val = 10.0 ** (1.0 - math.floor(math.log10(r))) if r > 0.0 else 1.0
        mu = 10

    # Determine power-of-10 scaling `pdigits` (matches R stem.c)
    pdigits = 1 - int(math.floor(math.log10(c_val) + 0.5))

    # Group leaves into integer stem slots of step `mu`
    lo_scaled = arr[0] * c_val
    hi_scaled = arr[-1] * c_val
    lo_int = int(math.ceil(lo_scaled - 0.5)) if lo_scaled < 0 else int(math.floor(lo_scaled + 0.5))
    hi_int = int(math.ceil(hi_scaled - 0.5)) if hi_scaled < 0 else int(math.floor(hi_scaled + 0.5))

    lo_bin = int(math.floor(lo_int / mu)) * mu
    hi_bin = int(math.floor(hi_int / mu)) * mu
    # Guard against extreme outlier ranges producing > 2000 stem rows
    if (hi_bin - lo_bin) // mu > 2000:
        c_val /= 10.0
        pdigits += 1
        lo_scaled = arr[0] * c_val
        hi_scaled = arr[-1] * c_val
        lo_int = int(math.ceil(lo_scaled - 0.5)) if lo_scaled < 0 else int(math.floor(lo_scaled + 0.5))
        hi_int = int(math.ceil(hi_scaled - 0.5)) if hi_scaled < 0 else int(math.floor(hi_scaled + 0.5))
        lo_bin = int(math.floor(lo_int / mu)) * mu
        hi_bin = int(math.floor(hi_int / mu)) * mu

    buckets: dict[tuple[bool, int], list[int]] = {}
    # Build ordered stem keys matching R stem.c (distinguishing -0 from +0)
    keys: list[tuple[bool, int]] = []
    if arr[0] < 0.0:
        neg_start = -((-min(lo_int, 0)) // mu) * mu
        neg_end = 0 if arr[-1] >= 0.0 else -((-min(hi_int, 0)) // mu) * mu
        b = neg_start
        while b <= neg_end:
            keys.append((True, b))
            b += mu
    if arr[-1] >= 0.0:
        pos_start = 0 if arr[0] < 0.0 else (max(lo_int, 0) // mu) * mu
        pos_end = (max(hi_int, 0) // mu) * mu
        b = pos_start
        while b <= pos_end:
            keys.append((False, b))
            b += mu

    for k_slot in keys:
        buckets[k_slot] = []

    for v in arr.tolist():
        scaled = v * c_val
        if scaled < 0:
            s_int = int(math.ceil(scaled - 0.5))
            if s_int == 0 and v < 0:
                key = (True, 0)
                leaf = 0
            else:
                stem_base = -((-s_int) // mu) * mu
                leaf = (-s_int) % 10
                key = (True, stem_base)
        else:
            s_int = int(math.floor(scaled + 0.5))
            stem_base = (s_int // mu) * mu
            leaf = s_int % 10
            key = (False, stem_base)
        buckets.setdefault(key, []).append(leaf)

    max_leaves = max(10, width - 10)
    rows: list[tuple[str, str]] = []
    for is_neg, stem_base in keys:
        # `arr` is sorted ascending, so arrival order matches R `stem.c`:
        # ascending within each decade for positive stems and descending for negative stems,
        # while preserving two-decade ordering (`0..9` then `10..19`) when `mu == 20`.
        leaves = buckets.get((is_neg, stem_base), [])
        if is_neg and stem_base == 0:
            stem_label = "-0"
        else:
            # Display in units of 10 (when mu=10, stem_base/10; when mu=5 or 20, stem_base//10)
            stem_num = stem_base // 10 if stem_base >= 0 else -((-stem_base) // 10)
            stem_label = f"-{abs(stem_num)}" if is_neg else str(stem_num)
        if len(leaves) > max_leaves:
            leaf_str = "".join(str(d % 10) for d in leaves[:max_leaves]) + f"+{len(leaves) - max_leaves}"
        else:
            leaf_str = "".join(str(d % 10) for d in leaves)
        rows.append((stem_label, leaf_str))

    if pdigits == 0:
        footnote = "The decimal point is at the |"
    elif pdigits > 0:
        unit = "digit" if pdigits == 1 else "digits"
        footnote = f"The decimal point is {pdigits} {unit} to the right of the |"
    else:
        d = abs(pdigits)
        unit = "digit" if d == 1 else "digits"
        footnote = f"The decimal point is {d} {unit} to the left of the |"

    return (rows, footnote)
