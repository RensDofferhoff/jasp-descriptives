"""Exact statistical computations for NEO JASP Descriptives (matching Official R / SPSS formulas)."""

from __future__ import annotations

import hashlib
import math
from typing import Any, Literal, Sequence

import numpy as np
from scipy import stats as sp_stats

QuantileType = Literal[1, 2, 3, 4, 5, 6, 7, 8, 9]
AssociationUse = Literal["everything", "complete.obs", "pairwise.complete.obs"]
MeanCiMethod = Literal["oneSampleTTest", "normalModel", "bootstrap"]
SpreadCiMethod = Literal["chiSquaredModel", "bootstrap"]

_ORDINAL_SUPPORTED_QTYPES = frozenset({1, 3})


def ordinal_quantile_type(qtype: int) -> int:
    """Official `.ordinalQuantileType`: ordinal variables support only types 1 and 3 (else fallback to 3)."""
    return 1 if int(qtype) == 1 else 3


def r_quantile(
    values: np.ndarray | Sequence[float],
    probs: float | Sequence[float],
    *,
    qtype: int = 7,
) -> np.ndarray:
    """Compute sample quantiles matching R `stats::quantile(..., type=qtype)` for Hyndman & Fan types 1-9.

    Drops NaN (keeping Inf/-Inf just like R `na.omit`) and always returns a 1-D `float64`
    NumPy array of length `len(probs)` (or length 1 for scalar `probs`).
    """
    p_arr = np.atleast_1d(np.asarray(probs, dtype=np.float64))
    arr = np.asarray(values, dtype=np.float64)
    arr = arr[~np.isnan(arr)]
    n = len(arr)
    if n == 0:
        return np.full(p_arr.shape, np.nan, dtype=np.float64)
    if n == 1:
        return np.full(p_arr.shape, float(arr[0]), dtype=np.float64)

    x = np.sort(arr)
    if float(x[0]) == float(x[-1]):
        return np.full(p_arr.shape, float(x[0]), dtype=np.float64)
    qt = int(qtype)
    if qt < 1 or qt > 9:
        raise ValueError(f"quantilesType must be in 1..9 (got {qtype})")

    out = np.empty(len(p_arr), dtype=np.float64)
    for idx, p in enumerate(p_arr.tolist()):
        if not math.isfinite(p) or p < 0.0 or p > 1.0:
            out[idx] = math.nan
            continue
        if p == 0.0:
            out[idx] = float(x[0])
            continue
        if p == 1.0:
            out[idx] = float(x[-1])
            continue

        if qt == 1:
            # Inverse empirical CDF (m = 0): smallest k in 1..n with k/n >= p
            nppm = n * p
            j = int(math.floor(nppm))
            # Match R fuzz = 4 * .Machine$double.eps
            if abs(nppm - j) <= 4.0 * np.finfo(np.float64).eps * max(1.0, abs(nppm)):
                k = max(1, min(n, j))
            else:
                k = max(1, min(n, j + 1))
            out[idx] = float(x[k - 1])
        elif qt == 2:
            # Averaging at discontinuities (SAS)
            nppm = n * p
            j = int(math.floor(nppm))
            eps = 4.0 * np.finfo(np.float64).eps * max(1.0, abs(nppm))
            if abs(nppm - j) <= eps:
                lo = max(1, min(n, j))
                hi = max(1, min(n, j + 1))
                x_lo, x_hi = float(x[lo - 1]), float(x[hi - 1])
                if x_lo == x_hi:
                    out[idx] = x_lo
                else:
                    with np.errstate(invalid="ignore"):
                        out[idx] = 0.5 * (x_lo + x_hi)
            else:
                k = max(1, min(n, j + 1))
                out[idx] = float(x[k - 1])
        elif qt == 3:
            # Nearest even order statistic (R type 3)
            nppm = n * p - 0.5
            j = int(math.floor(nppm))
            eps = 4.0 * np.finfo(np.float64).eps * max(1.0, abs(nppm))
            exact_tie = abs(nppm - j) <= eps
            if exact_tie and (j % 2 == 0):
                k = max(1, min(n, j))
            else:
                k = max(1, min(n, j + 1))
            out[idx] = float(x[k - 1])
        else:
            # Continuous types 4-9: h = a + p * (n + 1 - a - b)
            ab = {
                4: (0.0, 1.0),
                5: (0.5, 0.5),
                6: (0.0, 0.0),
                7: (1.0, 1.0),
                8: (1.0 / 3.0, 1.0 / 3.0),
                9: (3.0 / 8.0, 3.0 / 8.0),
            }
            a, b = ab[qt]
            h = a + p * (n + 1.0 - a - b)
            if h <= 1.0:
                out[idx] = float(x[0])
            elif h >= n:
                out[idx] = float(x[-1])
            else:
                j = int(math.floor(h))
                g = h - j
                x_lo, x_hi = float(x[j - 1]), float(x[j])
                if g == 0.0 or x_lo == x_hi:
                    out[idx] = x_lo
                elif g == 1.0:
                    out[idx] = x_hi
                else:
                    with np.errstate(invalid="ignore"):
                        out[idx] = (1.0 - g) * x_lo + g * x_hi
    return out


def r_quantile_scalar(values: np.ndarray | Sequence[float], p: float, *, qtype: int = 7) -> float:
    return float(r_quantile(values, [p], qtype=qtype)[0])


def ordinal_quantile(
    ranks: np.ndarray,
    levels: Sequence[str],
    probs: Sequence[float],
    *,
    qtype: int = 7,
) -> list[str | None]:
    """Compute ordinal quantiles using type 1 or 3 (falling back to 3), mapping back to `levels`."""
    if len(ranks) == 0 or len(levels) == 0:
        return [None for _ in probs]
    eff_type = ordinal_quantile_type(qtype)
    qs = r_quantile(ranks.astype(np.float64), probs, qtype=eff_type)
    out: list[str | None] = []
    for q in qs.tolist():
        if not math.isfinite(q):
            out.append(None)
        else:
            idx = max(0, min(len(levels) - 1, int(round(q)) - 1))
            out.append(str(levels[idx]))
    return out


def bw_nrd0(values: np.ndarray) -> float:
    """R `stats::bw.nrd0` Silverman rule-of-thumb Gaussian KDE bandwidth."""
    arr = np.asarray(values, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    n = len(arr)
    if n < 2:
        return 1.0
    if bool(np.all(arr == arr[0])) or float(np.ptp(arr)) == 0.0:
        hi = 0.0
        iqr_scale = 0.0
    else:
        hi = float(np.std(arr, ddof=1))
        q75, q25 = r_quantile(arr, [0.75, 0.25], qtype=7).tolist()
        iqr_scale = (q75 - q25) / 1.34
    lo = min(hi, iqr_scale) if iqr_scale > 0.0 else hi
    if lo <= 0.0:
        if hi > 0.0:
            lo = hi
        elif abs(float(arr[0])) > 0.0:
            lo = abs(float(arr[0]))
        else:
            lo = 1.0
    return 0.9 * lo * (n ** (-0.2))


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
    bandwidth = bw if (bw is not None and bw > 0.0) else bw_nrd0(arr)
    if bandwidth <= 0.0 or not math.isfinite(bandwidth):
        raise ValueError("KDE bandwidth must be positive and finite")

    lo = float(arr.min()) - cut * bandwidth
    hi = float(arr.max()) + cut * bandwidth
    if hi <= lo:
        hi = lo + 1.0
    # R pads the FFT grid by `2 * n_grid` with linear binning (`massdist`).
    m = 1
    while m < n_grid:
        m <<= 1
    step = (hi - lo) / (m - 1)
    # Linearly bin observations onto grid indices [0, m-1]
    pos = (arr - lo) / step
    idx_lo = np.floor(pos).astype(np.int64)
    frac = pos - idx_lo
    weights = np.zeros(2 * m, dtype=np.float64)
    valid_lo = (idx_lo >= 0) & (idx_lo < m)
    valid_hi = (idx_lo + 1 >= 0) & (idx_lo + 1 < m)
    np.add.at(weights, idx_lo[valid_lo], (1.0 - frac[valid_lo]) / n)
    np.add.at(weights, idx_lo[valid_hi] + 1, frac[valid_hi] / n)

    # Exact Gaussian kernel in frequency domain (mirrors R `density.default` kords)
    kords = np.fft.fftfreq(2 * m, d=step)
    kernel_ft = np.exp(-2.0 * (math.pi * bandwidth * kords) ** 2)
    y_full = np.fft.ifft(np.fft.fft(weights) * kernel_ft).real / step
    y_grid = np.maximum(0.0, y_full[:m])
    x_grid = np.linspace(lo, hi, m)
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
    sd = float(np.std(arr, ddof=1))
    if sd == 0.0 or not math.isfinite(sd):
        return math.nan
    z = (arr - float(np.mean(arr))) / sd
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
    var = float(np.var(arr, ddof=1))
    if var == 0.0 or not math.isfinite(var):
        return math.nan
    m4 = float(np.sum((arr - float(np.mean(arr))) ** 4))
    term1 = (n * (n + 1.0)) / ((n - 1.0) * (n - 2.0) * (n - 3.0)) * (m4 / (var * var))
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


def shapiro_wilk(values: np.ndarray) -> tuple[float, float]:
    """Shapiro-Wilk normality test matching R `stats::shapiro.test` domain (3 <= n <= 5000, non-constant)."""
    arr = np.asarray(values, dtype=np.float64)
    n = len(arr)
    if n < 3 or n > 5000 or not bool(np.all(np.isfinite(arr))):
        return (math.nan, math.nan)
    if bool(np.all(arr == arr[0])) or float(np.ptp(arr)) == 0.0:
        return (math.nan, math.nan)
    res = sp_stats.shapiro(arr)
    return (float(res.statistic), float(res.pvalue))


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
    max_elems = 1_000_000
    chunk = max(1, min(n_boot, max_elems // max(1, n)))
    pos = 0
    while pos < n_boot:
        b = min(chunk, n_boot - pos)
        idx = rng.integers(0, n, size=(b, n))
        sample = values[idx]
        if stat_kind == "mean":
            draws[pos : pos + b] = np.mean(sample, axis=1)
        elif stat_kind == "sd":
            draws[pos : pos + b] = np.std(sample, axis=1, ddof=1)
        else:
            draws[pos : pos + b] = np.var(sample, axis=1, ddof=1)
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
        mu = float(np.mean(values))
        se = float(np.std(values, ddof=1)) / math.sqrt(n)
        alpha = 1.0 - ci_level
        crit = float(sp_stats.t.ppf(1.0 - alpha / 2.0, df=n - 1))
        return (mu - crit * se, mu + crit * se)
    if method == "normalModel":
        mu = float(np.mean(values))
        if bool(np.all(values == values[0])) or float(np.ptp(values)) == 0.0:
            return (mu, mu)
        se = float(np.std(values, ddof=1)) / math.sqrt(n)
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
        var = float(np.var(values, ddof=1))
        df = n - 1
        alpha = 1.0 - ci_level
        chi_hi = float(sp_stats.chi2.ppf(1.0 - alpha / 2.0, df=df))
        chi_lo = float(sp_stats.chi2.ppf(alpha / 2.0, df=df))
        return ((df * var) / chi_hi, (df * var) / chi_lo)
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
        v_lo, v_hi = variance_ci(values, ci_level=ci_level, method="chiSquaredModel")
        if not (math.isfinite(v_lo) and math.isfinite(v_hi)):
            return (math.nan, math.nan)
        return (math.sqrt(max(0.0, v_lo)), math.sqrt(max(0.0, v_hi)))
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
        return float(np.cov(xi, xj, ddof=1)[0, 1])
    if const_i or const_j:
        return math.nan
    if same_col:
        return 1.0
    return float(np.corrcoef(xi, xj)[0, 1])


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


def histogram_bin_edges(
    values: np.ndarray,
    *,
    bin_width_type: str = "sturges",
    manual_bins: int = 30,
) -> tuple[np.ndarray, bool]:
    """Compute histogram bin edges matching Official `.plotMarginal` (`sturges`, `scott`, `doane`, `fd`, `manual`).

    Returns `(edges, capped_fd_footnote)`.
    """
    arr = np.asarray(values, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    n = len(arr)
    if n == 0:
        return (np.array([0.0, 1.0], dtype=np.float64), False)
    lo, hi = float(arr.min()), float(arr.max())
    if lo == hi:
        pad = abs(lo) * 0.1 if lo != 0.0 else 0.5
        return (np.array([lo - pad, hi + pad], dtype=np.float64), False)

    capped = False
    kind = str(bin_width_type).lower()
    if kind == "manual":
        k = max(3, min(10_000, int(round(manual_bins))))
        edges = np.linspace(lo, hi, k + 1)
        return (edges, False)
    if kind == "sturges":
        k = max(1, int(math.ceil(math.log2(n) + 1.0)))
    elif kind == "scott":
        sd = float(np.std(arr, ddof=1)) if n > 1 else 0.0
        h = 3.5 * sd * (n ** (-1.0 / 3.0)) if sd > 0.0 else 0.0
        k = max(1, int(math.ceil((hi - lo) / h))) if h > 0.0 else 1
    elif kind == "fd":
        q75, q25 = r_quantile(arr, [0.75, 0.25], qtype=7).tolist()
        iqr = q75 - q25
        h = 2.0 * iqr * (n ** (-1.0 / 3.0)) if iqr > 0.0 else 0.0
        if h <= 0.0:
            sd = float(np.std(arr, ddof=1)) if n > 1 else 0.0
            h = 3.5 * sd * (n ** (-1.0 / 3.0)) if sd > 0.0 else 0.0
        k = max(1, int(math.ceil((hi - lo) / h))) if h > 0.0 else 1
        if k > 10_000:
            k = 10_000
            capped = True
    elif kind == "doane":
        if n <= 2:
            k = 1
        else:
            sigma_g1 = math.sqrt((6.0 * (n - 2.0)) / ((n + 1.0) * (n + 3.0)))
            sd = float(np.std(arr, ddof=1))
            if sd > 0.0:
                g1 = abs(float(np.mean(((arr - float(np.mean(arr))) / sd) ** 3)))
            else:
                g1 = 0.0
            k = max(1, int(math.ceil(1.0 + math.log2(n) + math.log2(1.0 + g1 / sigma_g1))))
    else:
        k = max(1, int(math.ceil(math.log2(n) + 1.0)))

    k = max(1, min(10_000, k))
    edges = np.linspace(lo, hi, k + 1)
    return (edges, capped)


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
