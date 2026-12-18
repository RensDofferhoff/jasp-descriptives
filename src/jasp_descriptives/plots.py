"""Interactive, theme-free Altair / Vega-Lite plot builders for `jaspDescriptivesNeo`."""

from __future__ import annotations

import json
import math
from typing import Any, Sequence

import altair as alt
import numpy as np
import polars as pl
from scipy import stats as sp_stats

import jasp_graphs as jg

from .stats import (
    fft_gaussian_kde,
    histogram_bin_edges,
    r_quantile,
)


def _decode(label: str) -> str:
    return jg.decode_label(label)


_PALETTE_DISCRETE: dict[str, list[str]] = {
    "colorblind2": ["#E69F00", "#56B4E9", "#009E73", "#F0E442", "#0072B2", "#D55E00", "#CC79A7", "#999999"],
    "ggplot2": ["#F8766D", "#A3A500", "#00BF7D", "#00B0F6", "#E76BF3", "#FF61CC", "#00BA38", "#619CFF"],
    "gray": ["#4D4D4D", "#7F7F7F", "#AEAEAE", "#D3D3D3", "#262626", "#999999"],
}


def _color_scale_for_palette(color_palette: str, *, discrete: bool = True) -> Any:
    """Return an Altair Scale for explicitly selected non-default JASP palettes, else alt.Undefined."""
    p = str(color_palette or "colorblind").lower()
    if p == "colorblind":
        return alt.Undefined
    if p == "viridis":
        return alt.Scale(scheme="viridis")
    if discrete:
        rng = _PALETTE_DISCRETE.get(p)
        return alt.Scale(range=rng) if rng else alt.Undefined
    if p == "gray":
        return alt.Scale(scheme="greys")
    if p == "colorblind2":
        return alt.Scale(scheme="cividis")
    if p == "ggplot2":
        return alt.Scale(range=["#132B43", "#56B1F7"])
    return alt.Undefined


def _order_unique(observed: Sequence[str], preferred_order: Sequence[str] | None = None) -> list[str]:
    present = {str(x) for x in observed}
    if preferred_order:
        out = [str(lv) for lv in preferred_order if str(lv) in present]
        seen = set(out)
        for x in sorted(present):
            if x not in seen:
                seen.add(x)
                out.append(x)
        return out
    return sorted(present)


def _loess_eval_weights(
    x: np.ndarray,
    x0: float,
    q: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute neighbor indices and smoother weight row `l(x0)` for Cleveland LOESS (degree=2 fallback 1)."""
    n = len(x)
    dist = np.abs(x - x0)
    idx = np.argsort(dist, kind="mergesort")[:q]
    d_max = float(dist[idx[-1]])
    if d_max <= 0.0:
        row = np.zeros(n, dtype=np.float64)
        row[idx] = 1.0 / len(idx)
        return idx, row

    u = dist[idx] / d_max
    w = np.where(u < 1.0, (1.0 - u**3) ** 3, 0.0)
    # Guard boundary ties where fewer than 3 points receive positive weight
    if int(np.sum(w > 0.0)) < min(3, q):
        u = dist[idx] / (d_max * 1.0001)
        w = (1.0 - u**3) ** 3

    x_sub = x[idx]
    xw = (x_sub - x0) / d_max
    n_uniq = int(np.unique(x_sub[w > 0.0]).size)
    deg = 2 if (n_uniq >= 3 and q >= 4) else (1 if n_uniq >= 2 else 0)

    while deg >= 1:
        cols = [np.ones(len(idx), dtype=np.float64), xw]
        if deg == 2:
            cols.append(xw * xw)
        X = np.column_stack(cols)
        XtW = X.T * w
        XtWX = XtW @ X
        e0 = np.zeros(deg + 1, dtype=np.float64)
        e0[0] = 1.0
        try:
            cond = float(np.linalg.cond(XtWX))
            if math.isfinite(cond) and cond < 1e10:
                c = np.linalg.solve(XtWX, e0)
                row = np.zeros(n, dtype=np.float64)
                row[idx] = c @ XtW
                return idx, row
        except np.linalg.LinAlgError:
            pass
        deg -= 1

    w_sum = float(np.sum(w))
    row = np.zeros(n, dtype=np.float64)
    row[idx] = w / w_sum if w_sum > 0.0 else (1.0 / len(idx))
    return idx, row


def _loess_1d(
    x: np.ndarray,
    y: np.ndarray,
    x_eval: np.ndarray,
    *,
    span: float = 0.75,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Cleveland degree=2 local polynomial regression (LOESS) with exact t-SE & effective df."""
    n = len(x)
    if n < 3:
        if n == 2 and float(np.ptp(x)) > 0.0:
            slope, intercept = np.polyfit(x, y, 1)
            y_hat = intercept + slope * x_eval
        else:
            y_hat = np.full(len(x_eval), float(np.mean(y)), dtype=np.float64)
        return y_hat, np.zeros_like(y_hat), 1.0

    q = max(3, min(n, int(math.floor(span * n))))
    y_hat = np.empty(len(x_eval), dtype=np.float64)
    se_hat = np.empty(len(x_eval), dtype=np.float64)

    if n <= 1000:
        # Exact Cleveland & Devlin (1988) smoother matrix L: delta1 = tr((I-L)'(I-L)), df = delta1^2 / delta2
        L = np.vstack([_loess_eval_weights(x, float(xi), q)[1] for xi in x])
        r = y - (L @ y)
        I_L = np.eye(n, dtype=np.float64) - L
        M = I_L.T @ I_L
        delta1 = max(1.0, float(np.trace(M)))
        delta2 = max(1.0, float(np.sum(M * M)))
        df_eff = max(1.0, (delta1 * delta1) / delta2)
        s = math.sqrt(max(0.0, float(np.sum(r * r)) / delta1))
        for idx, x0 in enumerate(x_eval.tolist()):
            _, l0 = _loess_eval_weights(x, float(x0), q)
            y_hat[idx] = float(l0 @ y)
            se_hat[idx] = s * math.sqrt(max(0.0, float(np.sum(l0 * l0))))
        return y_hat, se_hat, df_eff

    # Large-n O(N) WLS sandwich fallback: (X^T W X)^{-1} (X^T W^2 X) (X^T W X)^{-1}
    df_eff = float(max(1, n - 4))
    for idx, x0 in enumerate(x_eval.tolist()):
        dist = np.abs(x - float(x0))
        order = np.argpartition(dist, q - 1)[:q]
        d_max = float(np.max(dist[order]))
        if d_max <= 0.0:
            y_hat[idx] = float(np.mean(y[order]))
            se_hat[idx] = float(np.std(y[order], ddof=1) / math.sqrt(q)) if q > 1 else 0.0
            continue
        u = dist[order] / (d_max * 1.0001)
        w = (1.0 - u**3) ** 3
        x_sub = x[order]
        xw = (x_sub - float(x0)) / d_max
        yw = y[order]
        n_uniq = int(np.unique(x_sub).size)
        deg = 2 if (n_uniq >= 3 and q >= 4) else (1 if n_uniq >= 2 else 0)
        if deg == 0:
            y_hat[idx] = float(np.average(yw, weights=w))
            se_hat[idx] = 0.0
            continue
        cols = [np.ones(q, dtype=np.float64), xw] + ([xw * xw] if deg == 2 else [])
        X = np.column_stack(cols)
        xtwx = (X.T * w) @ X
        xtw2x = (X.T * (w * w)) @ X
        xtwy = (X.T * w) @ yw
        try:
            reg = xtwx + 1e-12 * np.eye(deg + 1)
            beta = np.linalg.solve(reg, xtwy)
            resid = yw - (X @ beta)
            eff_df = max(1.0, float(np.sum(w)) - (deg + 1))
            s2 = float(np.sum(w * resid * resid)) / eff_df
            inv_xtwx = np.linalg.inv(reg)
            cov = inv_xtwx @ xtw2x @ inv_xtwx
            y_hat[idx] = float(beta[0])
            se_hat[idx] = math.sqrt(max(0.0, s2 * float(cov[0, 0])))
        except np.linalg.LinAlgError:
            y_hat[idx] = float(np.average(yw, weights=w))
            se_hat[idx] = 0.0
    return y_hat, se_hat, df_eff


def distribution_histogram(
    values: np.ndarray,
    variable_name: str,
    *,
    display_density: bool = False,
    rugs: bool = False,
    bin_width_type: str = "sturges",
    manual_bins: int = 30,
    width: int = 440,
    height: int = 300,
) -> tuple[alt.LayerChart | alt.Chart, bool]:
    """Histogram with optional KDE density curve and rug marks. Returns `(chart, capped_fd)`."""
    arr = np.asarray(values, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if len(arr) == 0:
        raise ValueError("No finite observations available")

    x_title = _decode(variable_name)
    edges, capped_fd = histogram_bin_edges(
        arr, bin_width_type=bin_width_type, manual_bins=manual_bins
    )
    counts, _ = np.histogram(arr, bins=edges)
    widths = np.diff(edges)
    total = float(len(arr))
    densities = counts / np.maximum(total * widths, 1e-12)

    hist_df = pl.DataFrame(
        {
            "bin_start": edges[:-1].tolist(),
            "bin_end": edges[1:].tolist(),
            "count": counts.astype(int).tolist(),
            "density": densities.tolist(),
        }
    )

    y_field = "density:Q" if display_density else "count:Q"
    y_title = "Density" if display_density else "Counts"

    bars = (
        alt.Chart(hist_df)
        .mark_bar(opacity=0.82)
        .encode(
            x=alt.X("bin_start:Q", title=x_title, bin=alt.Bin(binned=True)),
            x2="bin_end:Q",
            y=alt.Y(y_field, title=y_title),
            tooltip=[
                alt.Tooltip("bin_start:Q", format=".3f", title="Bin start"),
                alt.Tooltip("bin_end:Q", format=".3f", title="Bin end"),
                alt.Tooltip("count:Q", title="Count"),
                alt.Tooltip("density:Q", format=".4f", title="Density"),
            ],
        )
    )

    layers: list[alt.Chart] = [bars]

    if display_density and len(arr) >= 2:
        xg, yg, _ = fft_gaussian_kde(arr, n_grid=256)
        dens_df = pl.DataFrame({"x": xg.tolist(), "y": yg.tolist()})
        layers.append(
            alt.Chart(dens_df)
            .mark_line(strokeWidth=2.0)
            .encode(
                x=alt.X("x:Q", title=x_title),
                y=alt.Y("y:Q", title=y_title),
                tooltip=[
                    alt.Tooltip("x:Q", format=".3f", title=x_title),
                    alt.Tooltip("y:Q", format=".4f", title="Density"),
                ],
            )
        )

    if rugs:
        rug_vals = arr
        if len(rug_vals) > 2000:
            rng = np.random.default_rng(42)
            rug_vals = rng.choice(rug_vals, size=2000, replace=False)
        rug_df = pl.DataFrame({"x": rug_vals.tolist(), "y": [0.0] * len(rug_vals)})
        layers.append(
            alt.Chart(rug_df)
            .mark_tick(orient="vertical", thickness=1.0, size=8, opacity=0.55)
            .encode(x="x:Q", y="y:Q")
        )

    chart: alt.Chart | alt.LayerChart = (
        alt.layer(*layers) if len(layers) > 1 else bars
    )
    return chart.properties(width=width, height=height), capped_fd


def distribution_barplot(
    values: Sequence[str],
    variable_name: str,
    *,
    level_order: Sequence[str] | None = None,
    width: int = 440,
    height: int = 300,
) -> alt.Chart:
    """Categorical frequency bar plot preserving level order."""
    if not values:
        raise ValueError("No non-missing observations available")

    counts: dict[str, int] = {}
    order: list[str] = []
    if level_order:
        for lv in level_order:
            s = str(lv)
            counts[s] = 0
            order.append(s)
    for v in values:
        s = str(v)
        if s not in counts:
            counts[s] = 0
            order.append(s)
        counts[s] += 1

    total = max(1, len(values))
    rows = [
        {"category": lv, "count": counts[lv], "percent": 100.0 * counts[lv] / total}
        for lv in order
        if counts[lv] > 0 or level_order is not None
    ]
    df = pl.DataFrame(rows)
    x_title = _decode(variable_name)
    return (
        alt.Chart(df)
        .mark_bar(opacity=0.85)
        .encode(
            x=alt.X("category:N", title=x_title, sort=[r["category"] for r in rows]),
            y=alt.Y("count:Q", title="Counts"),
            tooltip=[
                alt.Tooltip("category:N", title=x_title),
                alt.Tooltip("count:Q", title="Count"),
                alt.Tooltip("percent:Q", format=".2f", title="Percent (%)"),
            ],
        )
        .properties(width=width, height=height)
    )


def correlation_matrix_plot(
    columns_by_var: dict[str, np.ndarray],
    var_names: Sequence[str],
    *,
    display_density: bool = False,
    rugs: bool = False,
    bin_width_type: str = "sturges",
    manual_bins: int = 30,
) -> alt.VConcatChart:
    """Upper-triangle correlation matrix plot (diagonal histograms/KDE + off-diagonal scatter + OLS line)."""
    p = len(var_names)
    if p < 2:
        raise ValueError("Correlation plot requires at least two scale variables")
    cell = max(120, min(210, int(680 // max(1, p))))

    vrows: list[alt.HConcatChart] = []
    rng = np.random.default_rng(42)

    for r_idx, r_var in enumerate(var_names):
        r_disp = _decode(r_var)
        hcells: list[alt.Chart | alt.LayerChart] = []
        for c_idx, c_var in enumerate(var_names):
            c_disp = _decode(c_var)
            if r_idx == c_idx:
                vals = columns_by_var[r_var]
                has_inf = bool(np.any(np.isinf(vals)))
                fin = vals[np.isfinite(vals)]
                if has_inf or len(fin) < 3:
                    msg = "Contains Inf" if has_inf else "n < 3"
                    hcells.append(
                        alt.Chart(pl.DataFrame({"t": [msg]}))
                        .mark_text(size=11)
                        .encode(text="t:N")
                        .properties(width=cell, height=cell, title=c_disp if r_idx == 0 else "")
                    )
                else:
                    diag, _ = distribution_histogram(
                        fin,
                        c_disp if r_idx == p - 1 else "",
                        display_density=display_density,
                        rugs=rugs,
                        bin_width_type=bin_width_type,
                        manual_bins=manual_bins,
                        width=cell,
                        height=cell,
                    )
                    if r_idx == 0:
                        diag = diag.properties(title=c_disp)
                    hcells.append(diag)
            elif c_idx > r_idx:
                xv = columns_by_var[c_var]
                yv = columns_by_var[r_var]
                has_inf_pair = bool(np.any(np.isinf(xv)) or np.any(np.isinf(yv)))
                mask = np.isfinite(xv) & np.isfinite(yv)
                xc, yc = xv[mask], yv[mask]
                if has_inf_pair or len(xc) < 3:
                    msg = "Contains Inf" if has_inf_pair else ("No complete obs" if len(xc) == 0 else "n < 3")
                    hcells.append(
                        alt.Chart(pl.DataFrame({"t": [msg]}))
                        .mark_text(size=11)
                        .encode(text="t:N")
                        .properties(width=cell, height=cell, title=c_disp if r_idx == 0 else "")
                    )
                else:
                    # Downsample scatter points if huge while keeping exact OLS fit on full data
                    sx = float(np.std(xc, ddof=1))
                    if len(xc) > 1500:
                        idx = rng.choice(len(xc), size=1500, replace=False)
                        xp, yp = xc[idx], yc[idx]
                    else:
                        xp, yp = xc, yc
                    pt_df = pl.DataFrame({"x": xp.tolist(), "y": yp.tolist()})
                    pts = (
                        alt.Chart(pt_df)
                        .mark_circle(size=22, opacity=0.65)
                        .encode(
                            x=alt.X("x:Q", title="", scale=alt.Scale(zero=False)),
                            y=alt.Y("y:Q", title=r_disp if c_idx == 0 else "", scale=alt.Scale(zero=False)),
                            tooltip=[
                                alt.Tooltip("x:Q", format=".3f", title=c_disp),
                                alt.Tooltip("y:Q", format=".3f", title=r_disp),
                            ],
                        )
                    )
                    sub_layers: list[alt.Chart] = [pts]
                    if sx > 0.0 and float(np.ptp(xc)) > 0.0:
                        slope, intercept = np.polyfit(xc, yc, 1)
                        x_lo, x_hi = float(xc.min()), float(xc.max())
                        line_df = pl.DataFrame(
                            {
                                "x": [x_lo, x_hi],
                                "y": [float(intercept + slope * x_lo), float(intercept + slope * x_hi)],
                            }
                        )
                        sub_layers.append(
                            alt.Chart(line_df)
                            .mark_line(strokeWidth=1.6)
                            .encode(
                                x=alt.X("x:Q", scale=alt.Scale(zero=False)),
                                y=alt.Y("y:Q", scale=alt.Scale(zero=False)),
                            )
                        )
                    panel = alt.layer(*sub_layers).properties(
                        width=cell,
                        height=cell,
                        title=c_disp if r_idx == 0 else "",
                    )
                    hcells.append(panel)
            else:
                # Lower triangle: empty spacer matching R `correlationMatrix.R` (`row <= col`)
                cell_df = pl.DataFrame({"x": [0.5], "y": [0.5], "label": [""]})
                blank = (
                    alt.Chart(cell_df)
                    .mark_text(opacity=0.0)
                    .encode(
                        x=alt.X("x:Q", axis=None, scale=alt.Scale(domain=[0, 1])),
                        y=alt.Y(
                            "y:Q",
                            title=r_disp if c_idx == 0 else None,
                            axis=alt.Axis(labels=False, ticks=False, domain=False, grid=False)
                            if c_idx == 0
                            else None,
                            scale=alt.Scale(domain=[0, 1]),
                        ),
                        text="label:N",
                    )
                    .properties(width=cell, height=cell)
                )
                hcells.append(blank)
        vrows.append(alt.hconcat(*hcells))
    return alt.vconcat(*vrows).resolve_scale(x="independent", y="independent")


def boxplot_chart(
    groups: Sequence[str],
    values: np.ndarray,
    *,
    row_ids: Sequence[int] | None = None,
    group_order: Sequence[str] | None = None,
    group_label: str = "Total",
    value_label: str = "Value",
    show_box: bool = True,
    show_violin: bool = False,
    show_jitter: bool = False,
    label_outliers: bool = False,
    use_color_palette: bool = False,
    color_palette: str = "colorblind",
    qtype: int = 7,
    width: int = 480,
    height: int = 320,
) -> alt.LayerChart:
    """Customizable JASP boxplot / violin / jitter plot honoring `quantilesType` and `_row_id` selection."""
    if not (show_box or show_violin or show_jitter):
        raise ValueError("Plotting is not possible: No plot type selected!")

    val_arr = np.asarray(values, dtype=np.float64)
    grp_arr = np.asarray([str(g) for g in groups], dtype=object)
    rid_arr = (
        np.asarray(row_ids, dtype=np.int64)
        if row_ids is not None
        else np.arange(len(val_arr), dtype=np.int64)
    )

    mask = np.isfinite(val_arr)
    val_arr = val_arr[mask]
    grp_arr = grp_arr[mask]
    rid_arr = rid_arr[mask]
    if len(val_arr) == 0:
        raise ValueError("No finite observations available")

    unique_groups = _order_unique(grp_arr.tolist(), group_order)

    group_label = _decode(group_label)
    value_label = _decode(value_label)

    rng = np.random.default_rng(42)
    violin_rows: list[dict[str, Any]] = []
    box_rows: list[dict[str, Any]] = []
    outlier_rows: list[dict[str, Any]] = []
    outlier_label_rows: list[dict[str, Any]] = []
    jitter_rows: list[dict[str, Any]] = []

    max_outlier_dots = 2_000
    max_outlier_labels = 100

    box_half_w = 0.16 if len(unique_groups) > 1 else 0.12
    vio_half_w = 0.34 if len(unique_groups) > 1 else 0.24

    for g_idx, g_name in enumerate(unique_groups):
        gmask = grp_arr == g_name
        gv = val_arr[gmask]
        gr = rid_arr[gmask]
        if len(gv) == 0:
            continue

        q1, med, q3 = r_quantile(gv, [0.25, 0.5, 0.75], qtype=qtype).tolist()
        iqr = q3 - q1
        lo_fence = q1 - 1.5 * iqr
        hi_fence = q3 + 1.5 * iqr
        is_out = (gv < lo_fence) | (gv > hi_fence)
        inliers = gv[~is_out]
        w_lo = float(inliers.min()) if len(inliers) else float(gv.min())
        w_hi = float(inliers.max()) if len(inliers) else float(gv.max())

        if show_violin and len(gv) >= 2 and float(np.ptp(gv)) > 0.0:
            xg, yg, _ = fft_gaussian_kde(gv, n_grid=80)
            peak = float(yg.max()) if float(yg.max()) > 0.0 else 1.0
            scaled = (yg / peak) * vio_half_w
            for xv, dv in zip(xg.tolist(), scaled.tolist()):
                violin_rows.append(
                    {
                        "group": g_name,
                        "value": xv,
                        "x_lo": float(g_idx) - dv,
                        "x_hi": float(g_idx) + dv,
                    }
                )

        if show_box:
            box_rows.append(
                {
                    "group": g_name,
                    "x": float(g_idx),
                    "x_lo": float(g_idx) - box_half_w,
                    "x_hi": float(g_idx) + box_half_w,
                    "cap_lo": float(g_idx) - box_half_w * 0.5,
                    "cap_hi": float(g_idx) + box_half_w * 0.5,
                    "w_lo": w_lo,
                    "q1": q1,
                    "median": med,
                    "q3": q3,
                    "w_hi": w_hi,
                }
            )

        out_idx = np.flatnonzero(is_out)
        if len(out_idx) > 0:
            out_v = gv[out_idx]
            out_r = gr[out_idx]
            if len(out_idx) > max_outlier_dots:
                # Keep the most extreme outliers so heavy-tailed large N stays responsive
                ext_order = np.argpartition(np.abs(out_v - med), -max_outlier_dots)[-max_outlier_dots:]
                out_v = out_v[ext_order]
                out_r = out_r[ext_order]
            for v_val, rid_val in zip(out_v.tolist(), out_r.tolist()):
                outlier_rows.append(
                    {
                        "_row_id": int(rid_val),
                        "group": g_name,
                        "x": float(g_idx),
                        "value": v_val,
                        "label": str(int(rid_val) + 1),
                    }
                )
            if label_outliers:
                if len(out_v) > max_outlier_labels:
                    lbl_order = np.argpartition(np.abs(out_v - med), -max_outlier_labels)[-max_outlier_labels:]
                    lbl_v, lbl_r = out_v[lbl_order], out_r[lbl_order]
                else:
                    lbl_v, lbl_r = out_v, out_r
                for v_val, rid_val in zip(lbl_v.tolist(), lbl_r.tolist()):
                    outlier_label_rows.append(
                        {
                            "x": float(g_idx),
                            "value": v_val,
                            "label": str(int(rid_val) + 1),
                        }
                    )

        if show_jitter:
            j = rng.uniform(-0.10, 0.10, size=len(gv))
            for v_val, rid_val, jv in zip(gv.tolist(), gr.tolist(), j.tolist()):
                jitter_rows.append(
                    {
                        "_row_id": int(rid_val),
                        "group": g_name,
                        "x": float(g_idx) + float(jv),
                        "value": v_val,
                    }
                )

    tick_values = list(range(len(unique_groups)))
    label_expr = " || ".join(
        f"(datum.value == {i} ? {json.dumps(g)} : '')" for i, g in enumerate(unique_groups)
    )
    x_axis = alt.Axis(values=tick_values, labelExpr=label_expr, grid=False, title=group_label)
    x_scale = alt.Scale(domain=[-0.5, len(unique_groups) - 0.5])
    y_scale = alt.Scale(zero=False)

    layers: list[alt.Chart] = []
    axis_done = False

    def _x(field: str) -> Any:
        nonlocal axis_done
        if not axis_done:
            axis_done = True
            return alt.X(field, axis=x_axis, scale=x_scale)
        return alt.X(field, scale=x_scale)

    def _y(field: str) -> Any:
        return alt.Y(field, title=value_label, scale=y_scale)

    color_scale = _color_scale_for_palette(color_palette, discrete=True)
    color_enc = (
        alt.Color("group:N", sort=unique_groups, scale=color_scale, legend=None)
        if use_color_palette
        else alt.value("#94a3b8")
    )

    if violin_rows:
        vdf = pl.DataFrame(violin_rows)
        layers.append(
            alt.Chart(vdf)
            .mark_area(orient="horizontal", opacity=0.38)
            .encode(
                x=_x("x_lo:Q"),
                x2="x_hi:Q",
                y=_y("value:Q"),
                color=color_enc,
                detail="group:N",
            )
        )

    if box_rows:
        bdf = pl.DataFrame(box_rows)
        # Whisker stems & caps
        layers.append(
            alt.Chart(bdf)
            .mark_rule(strokeWidth=1.5)
            .encode(x=_x("x:Q"), y=_y("w_lo:Q"), y2="w_hi:Q")
        )
        layers.append(
            alt.Chart(bdf)
            .mark_rule(strokeWidth=1.5)
            .encode(x="cap_lo:Q", x2="cap_hi:Q", y="w_lo:Q")
        )
        layers.append(
            alt.Chart(bdf)
            .mark_rule(strokeWidth=1.5)
            .encode(x="cap_lo:Q", x2="cap_hi:Q", y="w_hi:Q")
        )
        # IQR box
        layers.append(
            alt.Chart(bdf)
            .mark_rect(opacity=0.78, strokeWidth=1.1)
            .encode(
                x="x_lo:Q",
                x2="x_hi:Q",
                y="q1:Q",
                y2="q3:Q",
                color=color_enc,
                tooltip=[
                    alt.Tooltip("group:N", title=group_label),
                    alt.Tooltip("w_lo:Q", format=".3f", title="Lower whisker"),
                    alt.Tooltip("q1:Q", format=".3f", title="Q1"),
                    alt.Tooltip("median:Q", format=".3f", title="Median"),
                    alt.Tooltip("q3:Q", format=".3f", title="Q3"),
                    alt.Tooltip("w_hi:Q", format=".3f", title="Upper whisker"),
                ],
            )
        )
        # Median line
        layers.append(
            alt.Chart(bdf)
            .mark_rule(strokeWidth=2.2)
            .encode(x="x_lo:Q", x2="x_hi:Q", y="median:Q")
        )

    # Interactive selection points: jitter points if enabled, else outlier dots
    if jitter_rows:
        jdf = pl.DataFrame(jitter_rows)
        sel = alt.selection_point(name="jasp_select", fields=["_row_id"], toggle=True)
        layers.append(
            alt.Chart(jdf)
            .mark_circle()
            .encode(
                x=_x("x:Q"),
                y=_y("value:Q"),
                color=color_enc,
                opacity=alt.when(sel).then(alt.value(0.88)).otherwise(alt.value(0.25)),
                size=alt.when(sel).then(alt.value(58)).otherwise(alt.value(30)),
                tooltip=[
                    alt.Tooltip("_row_id:Q", title="Row"),
                    alt.Tooltip("group:N", title=group_label),
                    alt.Tooltip("value:Q", format=".3f", title=value_label),
                ],
            )
            .add_params(sel)
        )
    elif show_box and outlier_rows:
        odf = pl.DataFrame(outlier_rows)
        sel = alt.selection_point(name="jasp_select", fields=["_row_id"], toggle=True)
        layers.append(
            alt.Chart(odf)
            .mark_circle()
            .encode(
                x=_x("x:Q"),
                y=_y("value:Q"),
                color=color_enc,
                opacity=alt.when(sel).then(alt.value(0.95)).otherwise(alt.value(0.35)),
                size=alt.when(sel).then(alt.value(68)).otherwise(alt.value(42)),
                tooltip=[
                    alt.Tooltip("_row_id:Q", title="Row"),
                    alt.Tooltip("group:N", title=group_label),
                    alt.Tooltip("value:Q", format=".3f", title=value_label),
                ],
            )
            .add_params(sel)
        )

    if label_outliers and outlier_label_rows:
        ldf_out = pl.DataFrame(outlier_label_rows)
        layers.append(
            alt.Chart(ldf_out)
            .mark_text(align="left", dx=7, fontSize=10)
            .encode(x="x:Q", y="value:Q", text="label:N")
        )

    return alt.layer(*layers).properties(width=width, height=height)


def interval_plot_chart(
    groups: Sequence[str],
    values: np.ndarray,
    *,
    group_order: Sequence[str] | None = None,
    group_label: str = "Total",
    value_label: str = "Value",
    width: int = 440,
    height: int = 320,
) -> alt.LayerChart:
    """Mean +/- 95% normal confidence interval plot matching Official `.descriptivesIntervalPlot`."""
    val_arr = np.asarray(values, dtype=np.float64)
    grp_list = [str(g) for g in groups]
    mask = np.isfinite(val_arr)
    val_arr = val_arr[mask]
    grp_list = [g for g, ok in zip(grp_list, mask.tolist()) if ok]
    if len(val_arr) == 0:
        raise ValueError("No finite observations available")

    unique_groups = _order_unique(grp_list, group_order)

    z_crit = float(sp_stats.norm.ppf(0.975))
    g_names: list[str] = []
    means: list[float] = []
    los: list[float] = []
    his: list[float] = []
    for g in unique_groups:
        gv = np.array([v for gr, v in zip(grp_list, val_arr.tolist()) if gr == g], dtype=np.float64)
        if len(gv) == 0:
            continue
        mu = float(np.mean(gv))
        err = z_crit * float(np.std(gv, ddof=1)) / math.sqrt(len(gv)) if len(gv) > 1 else 0.0
        g_names.append(g)
        means.append(mu)
        los.append(mu - err)
        his.append(mu + err)

    return jg.descriptives_interval(
        g_names,
        means,
        los,
        his,
        group_label=_decode(group_label),
        value_label=_decode(value_label),
        interval_label="95% CI",
        connect_groups=False,
        width=width,
        height=height,
    )


def pie_chart(
    values: Sequence[str],
    variable_name: str,
    *,
    level_order: Sequence[str] | None = None,
    color_palette: str = "colorblind",
    width: int = 480,
    height: int = 320,
) -> alt.Chart:
    """Vega-Lite pie chart for nominal/ordinal variables."""
    if not values:
        raise ValueError("No non-missing observations available")
    counts: dict[str, int] = {}
    order: list[str] = []
    if level_order:
        for lv in level_order:
            s = str(lv)
            counts[s] = 0
            order.append(s)
    for v in values:
        s = str(v)
        if s not in counts:
            counts[s] = 0
            order.append(s)
        counts[s] += 1

    total = max(1, len(values))
    rows = [
        {"category": lv, "count": counts[lv], "percent": 100.0 * counts[lv] / total}
        for lv in order
        if counts[lv] > 0
    ]
    df = pl.DataFrame(rows)
    title = _decode(variable_name)
    color_scale = _color_scale_for_palette(color_palette, discrete=True)
    return (
        alt.Chart(df)
        .mark_arc()
        .encode(
            theta=alt.Theta("count:Q", stack=True),
            color=alt.Color(
                "category:N",
                title=title,
                sort=[r["category"] for r in rows],
                scale=color_scale,
            ),
            tooltip=[
                alt.Tooltip("category:N", title=title),
                alt.Tooltip("count:Q", title="Count"),
                alt.Tooltip("percent:Q", format=".2f", title="Percent (%)"),
            ],
        )
        .properties(width=width, height=height)
    )


def dot_plot(
    values: Sequence[Any],
    variable_name: str,
    *,
    is_scale: bool = True,
    row_ids: Sequence[int] | None = None,
    level_order: Sequence[str] | None = None,
    width: int = 460,
    height: int = 300,
) -> alt.Chart:
    """Stacked dot plot (binned for scale variables, stacked per level for categorical)."""
    if len(values) == 0:
        raise ValueError("No non-missing values!")
    rids = [int(r) for r in row_ids] if row_ids is not None else list(range(len(values)))
    x_title = _decode(variable_name)

    if is_scale:
        arr = np.asarray(values, dtype=np.float64)
        mask = np.isfinite(arr)
        arr = arr[mask]
        rids = [r for r, ok in zip(rids, mask.tolist()) if ok]
        if len(arr) == 0:
            raise ValueError("No non-missing values!")
        lo, hi = float(arr.min()), float(arr.max())
        n_bins = min(30, max(5, int(round(math.sqrt(len(arr))))))
        if lo == hi:
            bin_centers = np.full(len(arr), lo)
        else:
            edges = np.linspace(lo, hi, n_bins + 1)
            idx = np.clip(np.digitize(arr, edges) - 1, 0, n_bins - 1)
            mids = 0.5 * (edges[:-1] + edges[1:])
            bin_centers = mids[idx]
        stack_counts: dict[float, int] = {}
        rows = []
        for xv, bc, rid in zip(arr.tolist(), bin_centers.tolist(), rids):
            c = stack_counts.get(bc, 0) + 1
            stack_counts[bc] = c
            rows.append({"_row_id": rid, "x": bc, "value": xv, "stack": c})
        df = pl.DataFrame(rows)
        sel = alt.selection_point(name="jasp_select", fields=["_row_id"], toggle=True)
        return (
            alt.Chart(df)
            .mark_circle()
            .encode(
                x=alt.X("x:Q", title=x_title, scale=alt.Scale(zero=False)),
                y=alt.Y("stack:Q", title=None, axis=alt.Axis(labels=False, ticks=False, grid=False)),
                opacity=alt.when(sel).then(alt.value(0.9)).otherwise(alt.value(0.25)),
                size=alt.when(sel).then(alt.value(70)).otherwise(alt.value(44)),
                tooltip=[
                    alt.Tooltip("_row_id:Q", title="Row"),
                    alt.Tooltip("value:Q", format=".3f", title=x_title),
                ],
            )
            .add_params(sel)
            .properties(width=width, height=height)
        )

    # Categorical stacked dot plot
    order = [str(lv) for lv in level_order] if level_order else []
    stack_counts_cat: dict[str, int] = {}
    rows_cat = []
    for raw_v, rid in zip(values, rids):
        cat = str(raw_v)
        if cat not in order:
            order.append(cat)
        c = stack_counts_cat.get(cat, 0) + 1
        stack_counts_cat[cat] = c
        rows_cat.append({"_row_id": rid, "category": cat, "stack": c})
    df_cat = pl.DataFrame(rows_cat)
    sel = alt.selection_point(name="jasp_select", fields=["_row_id"], toggle=True)
    return (
        alt.Chart(df_cat)
        .mark_circle()
        .encode(
            x=alt.X("category:N", title=x_title, sort=order),
            y=alt.Y("stack:Q", title=None, axis=alt.Axis(labels=False, ticks=False, grid=False)),
            opacity=alt.when(sel).then(alt.value(0.9)).otherwise(alt.value(0.25)),
            size=alt.when(sel).then(alt.value(70)).otherwise(alt.value(44)),
            tooltip=[
                alt.Tooltip("_row_id:Q", title="Row"),
                alt.Tooltip("category:N", title=x_title),
            ],
        )
        .add_params(sel)
        .properties(width=width, height=height)
    )


def scatter_plot_chart(
    x: np.ndarray,
    y: np.ndarray,
    *,
    row_ids: Sequence[int] | None = None,
    groups: Sequence[str] | None = None,
    group_order: Sequence[str] | None = None,
    x_label: str = "X",
    y_label: str = "Y",
    group_label: str | None = None,
    show_legend: bool = True,
    add_regression: bool = True,
    regression_type: str = "linear",
    add_ci: bool = True,
    ci_level: float = 0.95,
    plot_above: str = "density",
    plot_right: str = "density",
    color_palette: str = "colorblind",
    width: int = 400,
    height: int = 300,
) -> alt.Chart | alt.LayerChart | alt.VConcatChart | alt.HConcatChart:
    """Pairwise scatter plot with optional linear/smooth regression + CI band + marginal density/histogram."""
    x_arr = np.asarray(x, dtype=np.float64)
    y_arr = np.asarray(y, dtype=np.float64)
    rids = [int(r) for r in row_ids] if row_ids is not None else list(range(len(x_arr)))
    grp_vals = [str(g) for g in groups] if groups is not None else None

    mask = np.isfinite(x_arr) & np.isfinite(y_arr)
    xc = x_arr[mask]
    yc = y_arr[mask]
    rids_c = [r for r, ok in zip(rids, mask.tolist()) if ok]
    grps_c = [g for g, ok in zip(grp_vals, mask.tolist()) if ok] if grp_vals is not None else None
    if len(xc) < 2:
        raise ValueError("Scatter plot requires at least 2 complete observations")

    x_title = _decode(x_label)
    y_title = _decode(y_label)
    g_title = _decode(group_label) if group_label else "Group"

    x_pad = max((float(xc.max()) - float(xc.min())) * 0.05, 1e-6)
    y_pad = max((float(yc.max()) - float(yc.min())) * 0.05, 1e-6)
    x_dom = [float(xc.min()) - x_pad, float(xc.max()) + x_pad]
    y_dom = [float(yc.min()) - y_pad, float(yc.max()) + y_pad]
    x_scale = alt.Scale(domain=x_dom, zero=False)
    y_scale = alt.Scale(domain=y_dom, zero=False)

    unique_groups: list[str] = _order_unique(grps_c, group_order) if grps_c is not None else []
    color_scale = _color_scale_for_palette(color_palette, discrete=True)

    pt_data: dict[str, list[Any]] = {"_row_id": rids_c, "x": xc.tolist(), "y": yc.tolist()}
    tooltips = [
        alt.Tooltip("_row_id:Q", title="Row"),
        alt.Tooltip("x:Q", format=".3f", title=x_title),
        alt.Tooltip("y:Q", format=".3f", title=y_title),
    ]
    enc: dict[str, Any] = {
        "x": alt.X("x:Q", title=x_title, scale=x_scale),
        "y": alt.Y("y:Q", title=y_title, scale=y_scale),
        "tooltip": tooltips,
    }
    if grps_c is not None:
        pt_data["group"] = grps_c
        enc["color"] = alt.Color(
            "group:N",
            title=g_title,
            sort=unique_groups,
            scale=color_scale,
            legend=alt.Legend(title=g_title) if show_legend else None,
        )
        tooltips.insert(1, alt.Tooltip("group:N", title=g_title))

    sel = alt.selection_point(name="jasp_select", fields=["_row_id"], toggle=True)
    enc["opacity"] = alt.when(sel).then(alt.value(0.85)).otherwise(alt.value(0.22))
    enc["size"] = alt.when(sel).then(alt.value(64)).otherwise(alt.value(34))

    pts = (
        alt.Chart(pl.DataFrame(pt_data))
        .mark_circle()
        .encode(**enc)
        .add_params(sel)
    )

    # Draw points first so regression lines and CI bands remain legible above dense clouds
    main_layers: list[alt.Chart] = [pts]

    if add_regression and len(xc) >= 3 and float(np.ptp(xc)) > 0.0:
        line_rows: list[dict[str, Any]] = []
        loop_groups: list[str | None] = list(unique_groups) if grps_c is not None else [None]
        for g in loop_groups:
            if g is None:
                gx, gy = xc, yc
            else:
                gmask = np.array([gv == g for gv in grps_c], dtype=bool)
                gx, gy = xc[gmask], yc[gmask]
            if len(gx) < 3 or float(np.ptp(gx)) == 0.0:
                continue
            x_grid = np.linspace(float(gx.min()), float(gx.max()), 80)
            if regression_type == "smooth":
                y_hat, se_hat, df_eff = _loess_1d(gx, gy, x_grid)
                crit = float(sp_stats.t.ppf(0.5 + 0.5 * ci_level, df=max(1.0, df_eff)))
            else:
                slope, intercept = np.polyfit(gx, gy, 1)
                y_hat = intercept + slope * x_grid
                resid = gy - (intercept + slope * gx)
                s2 = float(np.sum(resid * resid)) / max(1, len(gx) - 2)
                sxx = float(np.sum((gx - float(np.mean(gx))) ** 2))
                se_hat = np.sqrt(
                    np.maximum(0.0, s2 * (1.0 / len(gx) + ((x_grid - float(np.mean(gx))) ** 2) / max(sxx, 1e-12)))
                )
                crit = float(sp_stats.t.ppf(0.5 + 0.5 * ci_level, df=max(1, len(gx) - 2)))
            for xv, yv, sev in zip(x_grid.tolist(), y_hat.tolist(), se_hat.tolist()):
                row: dict[str, Any] = {
                    "x": xv,
                    "y": yv,
                    "lo": yv - crit * sev,
                    "hi": yv + crit * sev,
                }
                if g is not None:
                    row["group"] = g
                line_rows.append(row)

        if line_rows:
            ldf = pl.DataFrame(line_rows)
            if add_ci:
                ci_enc: dict[str, Any] = {
                    "x": alt.X("x:Q", scale=x_scale),
                    "y": alt.Y("lo:Q", scale=y_scale),
                    "y2": "hi:Q",
                }
                if grps_c is not None:
                    ci_enc["color"] = alt.Color(
                        "group:N",
                        title=g_title,
                        sort=unique_groups,
                        scale=color_scale,
                        legend=alt.Legend(title=g_title) if show_legend else None,
                    )
                main_layers.append(alt.Chart(ldf).mark_area(opacity=0.22, clip=True).encode(**ci_enc))
            reg_enc: dict[str, Any] = {
                "x": alt.X("x:Q", scale=x_scale),
                "y": alt.Y("y:Q", scale=y_scale),
            }
            if grps_c is not None:
                reg_enc["color"] = alt.Color(
                    "group:N",
                    title=g_title,
                    sort=unique_groups,
                    scale=color_scale,
                    legend=alt.Legend(title=g_title) if show_legend else None,
                )
            main_layers.append(alt.Chart(ldf).mark_line(strokeWidth=2.2, clip=True).encode(**reg_enc))

    main = alt.layer(*main_layers).properties(width=width, height=height)
    if grps_c is not None:
        main = main.resolve_scale(color="shared").resolve_legend(color="shared")

    def _marginal_panel(
        arr: np.ndarray,
        kind: str,
        *,
        vertical: bool,
        dom: list[float],
    ) -> alt.Chart | None:
        if kind == "none":
            return None
        m_size = 76
        loop_g: list[str | None] = list(unique_groups) if grps_c is not None else [None]
        if kind == "density" and len(arr) >= 2 and float(np.ptp(arr)) > 0.0:
            rows_m: list[dict[str, Any]] = []
            for g in loop_g:
                ga = arr if g is None else arr[np.array([gv == g for gv in grps_c], dtype=bool)]
                if len(ga) < 2 or float(np.ptp(ga)) == 0.0:
                    continue
                xg, yg, _ = fft_gaussian_kde(ga, n_grid=128)
                for xv, yv in zip(xg.tolist(), yg.tolist()):
                    r_m: dict[str, Any] = {"v": xv, "d": yv}
                    if g is not None:
                        r_m["group"] = g
                    rows_m.append(r_m)
            if not rows_m:
                return None
            mdf = pl.DataFrame(rows_m)
            if vertical:
                m_enc: dict[str, Any] = {
                    "y": alt.Y("v:Q", axis=None, scale=alt.Scale(domain=dom, zero=False)),
                    "x": alt.X("d:Q", axis=None, stack=None),
                }
                if grps_c is not None:
                    m_enc["color"] = alt.Color(
                        "group:N",
                        title=g_title,
                        sort=unique_groups,
                        scale=color_scale,
                        legend=alt.Legend(title=g_title) if show_legend else None,
                    )
                area_r = (
                    alt.Chart(mdf)
                    .mark_area(orient="horizontal", opacity=0.35, clip=True)
                    .encode(**m_enc)
                )
                # Explicit line layer with order=v avoids Vega-Lite's auto-line sorting horizontal areas by x (density)
                line_enc = {**m_enc, "x": alt.X("d:Q", axis=None), "order": alt.Order("v:Q")}
                line_r = alt.Chart(mdf).mark_line(strokeWidth=1.6, clip=True).encode(**line_enc)
                return alt.layer(area_r, line_r).properties(width=m_size, height=height)
            m_enc = {
                "x": alt.X("v:Q", axis=None, scale=alt.Scale(domain=dom, zero=False)),
                "y": alt.Y("d:Q", axis=None, stack=None),
            }
            if grps_c is not None:
                m_enc["color"] = alt.Color(
                    "group:N",
                    title=g_title,
                    sort=unique_groups,
                    scale=color_scale,
                    legend=alt.Legend(title=g_title) if show_legend else None,
                )
            return (
                alt.Chart(mdf)
                .mark_area(opacity=0.35, clip=True, line={"strokeWidth": 1.6})
                .encode(**m_enc)
                .properties(width=width, height=m_size)
            )
        if kind == "histogram":
            edges, _ = histogram_bin_edges(arr, bin_width_type="sturges")
            h_rows: list[dict[str, Any]] = []
            for g in loop_g:
                ga = arr if g is None else arr[np.array([gv == g for gv in grps_c], dtype=bool)]
                if len(ga) == 0:
                    continue
                counts, _ = np.histogram(ga, bins=edges)
                for b0, b1, cnt in zip(edges[:-1].tolist(), edges[1:].tolist(), counts.astype(int).tolist()):
                    hr: dict[str, Any] = {"b0": b0, "b1": b1, "c": cnt}
                    if g is not None:
                        hr["group"] = g
                    h_rows.append(hr)
            if not h_rows:
                return None
            hdf = pl.DataFrame(h_rows)
            h_opacity = 0.45 if grps_c is not None else 0.75
            if vertical:
                h_enc: dict[str, Any] = {
                    "y": alt.Y("b0:Q", bin=alt.Bin(binned=True), axis=None, scale=alt.Scale(domain=dom)),
                    "y2": "b1:Q",
                    "x": alt.X("c:Q", axis=None, stack=None),
                }
                if grps_c is not None:
                    h_enc["color"] = alt.Color(
                        "group:N",
                        title=g_title,
                        sort=unique_groups,
                        scale=color_scale,
                        legend=alt.Legend(title=g_title) if show_legend else None,
                    )
                return (
                    alt.Chart(hdf)
                    .mark_bar(opacity=h_opacity, clip=True)
                    .encode(**h_enc)
                    .properties(width=m_size, height=height)
                )
            h_enc = {
                "x": alt.X("b0:Q", bin=alt.Bin(binned=True), axis=None, scale=alt.Scale(domain=dom)),
                "x2": "b1:Q",
                "y": alt.Y("c:Q", axis=None, stack=None),
            }
            if grps_c is not None:
                h_enc["color"] = alt.Color(
                    "group:N",
                    title=g_title,
                    sort=unique_groups,
                    scale=color_scale,
                    legend=alt.Legend(title=g_title) if show_legend else None,
                )
            return (
                alt.Chart(hdf)
                .mark_bar(opacity=h_opacity, clip=True)
                .encode(**h_enc)
                .properties(width=width, height=m_size)
            )
        return None

    top_chart = _marginal_panel(xc, plot_above, vertical=False, dom=x_dom)
    right_chart = _marginal_panel(yc, plot_right, vertical=True, dom=y_dom)

    out: alt.Chart | alt.LayerChart | alt.VConcatChart | alt.HConcatChart
    if top_chart is None and right_chart is None:
        out = main
    elif top_chart is not None and right_chart is None:
        out = alt.vconcat(top_chart, main, spacing=4)
    elif top_chart is None and right_chart is not None:
        out = alt.hconcat(main, right_chart, spacing=4)
    else:
        bottom_row = alt.hconcat(main, right_chart, spacing=4)
        out = alt.vconcat(top_chart, bottom_row, spacing=4)

    if grps_c is not None and not isinstance(out, alt.LayerChart):
        out = out.resolve_scale(color="shared").resolve_legend(color="shared")
    return out


def pareto_plot_chart(
    categories: Sequence[str],
    counts: Sequence[float],
    *,
    variable_name: str = "Category",
    show_rule: bool = False,
    rule_ci: float = 0.80,
    shift_line: bool = False,
    tilt_labels: bool = False,
    width: int = 480,
    height: int = 340,
) -> alt.LayerChart:
    """Pareto chart with descending count bars, cumulative % line on right axis, and optional rule guides."""
    pairs = sorted(
        [(str(c), float(v)) for c, v in zip(categories, counts) if math.isfinite(float(v)) and float(v) >= 0],
        key=lambda t: t[1],
        reverse=True,
    )
    if not pairs:
        raise ValueError("No non-missing values for Pareto plot")

    tot = sum(v for _, v in pairs)
    if tot <= 0.0:
        raise ValueError("Total count must be positive for Pareto plot")

    ordered_cats = [c for c, _ in pairs]
    cum_c = 0.0
    rows = []
    cum_pcts: list[float] = []
    for idx, (cat, freq) in enumerate(pairs):
        cum_c += freq
        pct = 100.0 * cum_c / tot
        cum_pcts.append(pct)
        rows.append(
            {
                "idx": float(idx),
                "line_idx": float(idx) + (0.45 if shift_line else 0.0),
                "category": cat,
                "count": freq,
                "cum_count": cum_c,
                "cum_pct": pct,
            }
        )

    df = pl.DataFrame(rows)
    x_title = _decode(variable_name)
    tick_vals = list(range(len(ordered_cats)))
    label_expr = " || ".join(
        f"(datum.value == {i} ? {json.dumps(c)} : '')" for i, c in enumerate(ordered_cats)
    )
    x_axis = alt.Axis(
        values=tick_vals,
        labelExpr=label_expr,
        labelAngle=-45 if tilt_labels else 0,
        title=x_title,
        grid=False,
    )
    x_scale = alt.Scale(domain=[-0.5, len(ordered_cats) - 0.5])

    bars = (
        alt.Chart(df)
        .mark_bar(width=max(10, int(width * 0.72 / max(1, len(ordered_cats)))), opacity=0.78)
        .encode(
            x=alt.X("idx:Q", axis=x_axis, scale=x_scale),
            y=alt.Y(
                "count:Q",
                title="Counts",
                scale=alt.Scale(domain=[0, tot] if shift_line else [0, max(v for _, v in pairs) * 1.05]),
            ),
            tooltip=[
                alt.Tooltip("category:N", title=x_title),
                alt.Tooltip("count:Q", title="Count"),
                alt.Tooltip("cum_pct:Q", format=".1f", title="Cumulative (%)"),
            ],
        )
    )

    cum_line = (
        alt.Chart(df)
        .mark_line(strokeWidth=2.0)
        .encode(
            x=alt.X("line_idx:Q", scale=x_scale),
            y=alt.Y(
                "cum_pct:Q",
                title="Percentage (%)",
                axis=alt.Axis(orient="right"),
                scale=alt.Scale(domain=[0, 100]),
            ),
        )
    )
    cum_pts = (
        alt.Chart(df)
        .mark_circle(size=55, color="#2563eb")
        .encode(
            x=alt.X("line_idx:Q", scale=x_scale),
            y=alt.Y("cum_pct:Q", scale=alt.Scale(domain=[0, 100])),
            tooltip=[
                alt.Tooltip("category:N", title=x_title),
                alt.Tooltip("cum_pct:Q", format=".1f", title="Cumulative (%)"),
            ],
        )
    )

    pct_layers: list[alt.Chart] = [cum_line, cum_pts]

    if show_rule:
        target = float(rule_ci) * 100.0
        k = next((i for i, p in enumerate(cum_pcts) if p >= target), len(cum_pcts) - 1)
        if k == 0:
            x_pos = 0.45 if shift_line else 0.0
        else:
            p0, p1 = cum_pcts[k - 1], cum_pcts[k]
            frac = (target - p0) / max(p1 - p0, 1e-12)
            base_x = (k - 1) + frac
            x_pos = base_x + (0.45 if shift_line else 0.0)
        v_guide = pl.DataFrame({"x": [x_pos, x_pos], "y": [0.0, target]})
        h_guide = pl.DataFrame({"x": [x_pos, len(ordered_cats) - 0.5], "y": [target, target]})
        pct_layers.append(
            alt.Chart(v_guide)
            .mark_line(strokeDash=[5, 4], strokeWidth=1.8, color="#ea580c")
            .encode(x=alt.X("x:Q", scale=x_scale), y=alt.Y("y:Q", scale=alt.Scale(domain=[0, 100])))
        )
        pct_layers.append(
            alt.Chart(h_guide)
            .mark_line(strokeDash=[5, 4], strokeWidth=1.8, color="#ea580c")
            .encode(x=alt.X("x:Q", scale=x_scale), y=alt.Y("y:Q", scale=alt.Scale(domain=[0, 100])))
        )

    right_group = alt.layer(*pct_layers)
    return alt.layer(bars, right_group).resolve_scale(y="independent").properties(width=width, height=height)


def _likert_palette(n_levels: int) -> list[str]:
    """Interpolate Official JASP Likert diverging brown-grey-teal palette."""
    stops = [
        (216, 179, 101),
        (225, 197, 139),
        (235, 217, 178),
        (245, 236, 216),
        (213, 236, 234),
        (172, 217, 213),
        (131, 198, 192),
        (90, 180, 172),
    ]
    if n_levels <= 1:
        return ["#94a3b8"]
    out: list[str] = []
    for i in range(n_levels):
        t = i / (n_levels - 1)
        pos = t * (len(stops) - 1)
        lo = int(math.floor(pos))
        hi = min(len(stops) - 1, lo + 1)
        f = pos - lo
        r = round(stops[lo][0] * (1 - f) + stops[hi][0] * f)
        g = round(stops[lo][1] * (1 - f) + stops[hi][1] * f)
        b = round(stops[lo][2] * (1 - f) + stops[hi][2] * f)
        out.append(f"#{r:02x}{g:02x}{b:02x}")
    if n_levels % 2 == 1:
        out[n_levels // 2] = "#e5e5e5"
    return out


def likert_plot_chart(
    item_pcts: dict[str, list[float]],
    levels: Sequence[str],
    *,
    font_size: str = "normal",
    width: int = 560,
    height: int | None = None,
) -> alt.LayerChart:
    """Diverging centered horizontal stacked Likert percentage bar chart."""
    n_levels = len(levels)
    if n_levels < 2:
        raise ValueError("Items must have 2 or more levels!")
    if not item_pcts:
        raise ValueError("No items available for Likert plot")

    has_mid = n_levels % 2 == 1
    mid_idx = n_levels // 2
    items_ordered = [_decode(k) for k in item_pcts.keys()]
    eff_height = height if height is not None else max(180, min(700, 60 + 48 * len(items_ordered)))
    axis_font = {"small": 11, "normal": 12, "medium": 14, "large": 16}.get(font_size, 12)

    seg_rows: list[dict[str, Any]] = []
    label_rows: list[dict[str, Any]] = []

    for raw_name, pcts in item_pcts.items():
        item = _decode(raw_name)
        mid_half = pcts[mid_idx] / 2.0 if has_mid else 0.0
        low_total = sum(pcts[:mid_idx])
        high_total = sum(pcts[mid_idx + 1 :] if has_mid else pcts[mid_idx:])
        mid_total = pcts[mid_idx] if has_mid else 0.0

        # Negative side: walk outward from 0 to -100
        cursor = 0.0
        if has_mid and mid_half > 0.0:
            seg_rows.append(
                {
                    "item": item,
                    "level": str(levels[mid_idx]),
                    "x0": -mid_half,
                    "x1": 0.0,
                    "pct": pcts[mid_idx],
                }
            )
            cursor = -mid_half
        for li in range(mid_idx - 1, -1, -1):
            p = pcts[li]
            if p > 0.0:
                seg_rows.append(
                    {
                        "item": item,
                        "level": str(levels[li]),
                        "x0": cursor - p,
                        "x1": cursor,
                        "pct": p,
                    }
                )
                cursor -= p

        # Positive side: walk outward from 0 to +100
        cursor = 0.0
        if has_mid and mid_half > 0.0:
            seg_rows.append(
                {
                    "item": item,
                    "level": str(levels[mid_idx]),
                    "x0": 0.0,
                    "x1": mid_half,
                    "pct": pcts[mid_idx],
                }
            )
            cursor = mid_half
        start_hi = mid_idx + 1 if has_mid else mid_idx
        for li in range(start_hi, n_levels):
            p = pcts[li]
            if p > 0.0:
                seg_rows.append(
                    {
                        "item": item,
                        "level": str(levels[li]),
                        "x0": cursor,
                        "x1": cursor + p,
                        "pct": p,
                    }
                )
                cursor += p

        label_rows.append(
            {
                "item": item,
                "low_lbl": f"{round(low_total)}%",
                "mid_lbl": f"{round(mid_total)}%" if has_mid else "",
                "high_lbl": f"{round(high_total)}%",
                "x_low": -102.0,
                "x_mid": 0.0,
                "x_high": 102.0,
            }
        )

    palette = _likert_palette(n_levels)
    level_strs = [str(lv) for lv in levels]
    seg_df = pl.DataFrame(seg_rows)
    lbl_df = pl.DataFrame(label_rows)

    x_scale = alt.Scale(domain=[-112, 112])
    x_axis = alt.Axis(
        title="Percentage",
        values=[-100, -50, 0, 50, 100],
        labelExpr="abs(datum.value) + '%'",
    )
    y_enc = alt.Y("item:N", title="", sort=items_ordered, axis=alt.Axis(labelFontSize=axis_font))

    zero_rule = alt.Chart(pl.DataFrame({"x": [0.0]})).mark_rule(strokeWidth=1.2, opacity=0.45).encode(x="x:Q")
    bars = (
        alt.Chart(seg_df)
        .mark_bar(height=24)
        .encode(
            y=y_enc,
            x=alt.X("x0:Q", axis=x_axis, scale=x_scale),
            x2="x1:Q",
            color=alt.Color(
                "level:N",
                title="Response",
                scale=alt.Scale(domain=level_strs, range=palette),
                legend=alt.Legend(orient="bottom"),
            ),
            tooltip=[
                alt.Tooltip("item:N", title="Item"),
                alt.Tooltip("level:N", title="Response"),
                alt.Tooltip("pct:Q", format=".1f", title="Percent (%)"),
            ],
        )
    )
    txt_low = (
        alt.Chart(lbl_df)
        .mark_text(align="right", fontSize=11)
        .encode(y=alt.Y("item:N", sort=items_ordered), x="x_low:Q", text="low_lbl:N")
    )
    txt_high = (
        alt.Chart(lbl_df)
        .mark_text(align="left", fontSize=11)
        .encode(y=alt.Y("item:N", sort=items_ordered), x="x_high:Q", text="high_lbl:N")
    )
    layers: list[alt.Chart] = [zero_rule, bars, txt_low, txt_high]
    if has_mid:
        layers.append(
            alt.Chart(lbl_df)
            .mark_text(align="center", fontSize=11)
            .encode(y=alt.Y("item:N", sort=items_ordered), x="x_mid:Q", text="mid_lbl:N")
        )
    return alt.layer(*layers).properties(width=width, height=eff_height)


def custom_frequency_plot(
    values: Sequence[Any],
    variable_name: str,
    *,
    is_scale: bool = True,
    separator: Sequence[str] | None = None,
    separator_name: str = "",
    sep_order: Sequence[str] | None = None,
    scale_type: str = "density",
    hist_position: str = "stack",
    cat_type: str = "count",
    transparency: float = 20.0,
    level_order: Sequence[str] | None = None,
    color_palette: str = "colorblind",
    width: int = 480,
    height: int = 320,
) -> alt.Chart | alt.LayerChart:
    """Customizable Frequency plots (density / stack-identity-dodge histogram / categorical count-prop-condProp)."""
    x_title = _decode(variable_name)
    sep_title = _decode(separator_name) if separator_name else "Group"
    alpha = max(0.05, min(1.0, 1.0 - float(transparency) / 100.0))
    color_scale = _color_scale_for_palette(color_palette, discrete=True)

    if not is_scale:
        if len(values) < 2:
            raise ValueError("Plotting not possible: fewer than 2 observations")
        order = [str(lv) for lv in level_order] if level_order else []
        for v in sorted(set(str(x) for x in values)):
            if v not in order:
                order.append(v)
        if separator is not None:
            sep_levels = _order_unique([str(s) for s in separator], sep_order)
            # Check >= 2 obs per separator level
            sep_counts: dict[str, int] = {}
            for s in separator:
                sep_counts[str(s)] = sep_counts.get(str(s), 0) + 1
            if any(c == 1 for c in sep_counts.values()):
                raise ValueError("Levels within variable require at least two or more data points!")
            pair_counts: dict[tuple[str, str], int] = {}
            row_totals: dict[str, int] = {}
            for v, s in zip(values, separator):
                vs, ss = str(v), str(s)
                pair_counts[(vs, ss)] = pair_counts.get((vs, ss), 0) + 1
                row_totals[vs] = row_totals.get(vs, 0) + 1
            grand = max(1, len(values))
            y_title = (
                "Conditional proportion"
                if cat_type == "condProp"
                else ("Counts" if cat_type == "count" else "Proportion")
            )
            rows = []
            for lv in order:
                for sl in sep_levels:
                    c = pair_counts.get((lv, sl), 0)
                    if cat_type == "condProp":
                        y_val = c / max(1, row_totals.get(lv, 0))
                    elif cat_type == "count":
                        y_val = float(c)
                    else:
                        y_val = c / grand
                    rows.append({"category": lv, "sep": sl, "y": y_val})
            df = pl.DataFrame(rows)
            return (
                alt.Chart(df)
                .mark_bar()
                .encode(
                    x=alt.X("category:N", title=x_title, sort=order),
                    xOffset=alt.XOffset("sep:N", sort=sep_levels),
                    y=alt.Y("y:Q", title=y_title),
                    color=alt.Color("sep:N", title=sep_title, sort=sep_levels, scale=color_scale),
                    tooltip=[
                        alt.Tooltip("category:N", title=x_title),
                        alt.Tooltip("sep:N", title=sep_title),
                        alt.Tooltip("y:Q", format=".3f" if cat_type != "count" else ".0f", title=y_title),
                    ],
                )
                .properties(width=width, height=height)
            )
        # Unseparated categorical
        counts: dict[str, int] = {}
        for v in values:
            s = str(v)
            counts[s] = counts.get(s, 0) + 1
        grand = max(1, len(values))
        y_title = "Counts" if cat_type == "count" else "Proportion"
        rows = [
            {
                "category": lv,
                "y": float(counts.get(lv, 0)) if cat_type == "count" else counts.get(lv, 0) / grand,
            }
            for lv in order
            if counts.get(lv, 0) > 0
        ]
        df = pl.DataFrame(rows)
        return (
            alt.Chart(df)
            .mark_bar(opacity=0.85)
            .encode(
                x=alt.X("category:N", title=x_title, sort=[r["category"] for r in rows]),
                y=alt.Y("y:Q", title=y_title),
                tooltip=[
                    alt.Tooltip("category:N", title=x_title),
                    alt.Tooltip("y:Q", format=".3f" if cat_type != "count" else ".0f", title=y_title),
                ],
            )
            .properties(width=width, height=height)
        )

    # Scale variable
    arr = np.asarray(values, dtype=np.float64)
    mask = np.isfinite(arr)
    arr = arr[mask]
    sep_c = [str(s) for s, ok in zip(separator, mask.tolist()) if ok] if separator is not None else None
    if len(arr) < 2:
        raise ValueError("Plotting not possible: fewer than 2 finite observations")

    if sep_c is not None:
        sep_levels = _order_unique(sep_c, sep_order)
        for sl in sep_levels:
            if sum(1 for s in sep_c if s == sl) < 2:
                raise ValueError("Levels within variable require at least two or more data points!")
    else:
        sep_levels = []

    if scale_type == "density":
        dens_rows: list[dict[str, Any]] = []
        loop_seps: list[str | None] = list(sep_levels) if sep_c is not None else [None]
        for sl in loop_seps:
            ga = arr if sl is None else arr[np.array([s == sl for s in sep_c], dtype=bool)]
            if len(ga) < 2:
                continue
            xg, yg, _ = fft_gaussian_kde(ga, n_grid=200)
            for xv, yv in zip(xg.tolist(), yg.tolist()):
                row_d: dict[str, Any] = {"x": xv, "density": yv}
                if sl is not None:
                    row_d["sep"] = sl
                dens_rows.append(row_d)
        if not dens_rows:
            raise ValueError("Density cannot be estimated (too few observations)")
        ddf = pl.DataFrame(dens_rows)
        enc_d: dict[str, Any] = {
            "x": alt.X("x:Q", title=x_title, scale=alt.Scale(zero=False)),
            "y": alt.Y("density:Q", title="Density", stack=None),
            "tooltip": [
                alt.Tooltip("x:Q", format=".3f", title=x_title),
                alt.Tooltip("density:Q", format=".4f", title="Density"),
            ],
        }
        if sep_c is not None:
            enc_d["color"] = alt.Color("sep:N", title=sep_title, sort=sep_levels, scale=color_scale)
            enc_d["tooltip"].insert(0, alt.Tooltip("sep:N", title=sep_title))
        return (
            alt.Chart(ddf)
            .mark_area(opacity=alpha, line={"strokeWidth": 1.8})
            .encode(**enc_d)
            .properties(width=width, height=height)
        )

    # Scale histogram (Sturges bins, matching Official)
    edges, _ = histogram_bin_edges(arr, bin_width_type="sturges")
    if sep_c is None:
        counts, _ = np.histogram(arr, bins=edges)
        hdf = pl.DataFrame(
            {"b0": edges[:-1].tolist(), "b1": edges[1:].tolist(), "count": counts.astype(int).tolist()}
        )
        return (
            alt.Chart(hdf)
            .mark_bar(opacity=0.82)
            .encode(
                x=alt.X("b0:Q", bin=alt.Bin(binned=True), title=x_title),
                x2="b1:Q",
                y=alt.Y("count:Q", title="Counts"),
                tooltip=[
                    alt.Tooltip("b0:Q", format=".3f", title="Bin start"),
                    alt.Tooltip("b1:Q", format=".3f", title="Bin end"),
                    alt.Tooltip("count:Q", title="Count"),
                ],
            )
            .properties(width=width, height=height)
        )

    n_sep = len(sep_levels)
    rows_h: list[dict[str, Any]] = []
    for s_idx, sl in enumerate(sep_levels):
        ga = arr[np.array([s == sl for s in sep_c], dtype=bool)]
        c_arr, _ = np.histogram(ga, bins=edges)
        for bi in range(len(edges) - 1):
            b0, b1 = float(edges[bi]), float(edges[bi + 1])
            if hist_position == "dodge":
                bw = (b1 - b0) / max(1, n_sep)
                x0 = b0 + s_idx * bw
                x1 = x0 + bw
            else:
                x0, x1 = b0, b1
            rows_h.append({"b0": x0, "b1": x1, "sep": sl, "count": int(c_arr[bi])})

    hdf = pl.DataFrame(rows_h)
    y_stack: Any = "zero" if hist_position == "stack" else None
    bar_opacity = alpha if hist_position == "identity" else 0.85
    return (
        alt.Chart(hdf)
        .mark_bar(opacity=bar_opacity)
        .encode(
            x=alt.X("b0:Q", bin=alt.Bin(binned=True), title=x_title),
            x2="b1:Q",
            y=alt.Y("count:Q", title="Counts", stack=y_stack),
            color=alt.Color("sep:N", title=sep_title, sort=sep_levels, scale=color_scale),
            tooltip=[
                alt.Tooltip("sep:N", title=sep_title),
                alt.Tooltip("b0:Q", format=".3f", title="Bin start"),
                alt.Tooltip("b1:Q", format=".3f", title="Bin end"),
                alt.Tooltip("count:Q", title="Count"),
            ],
        )
        .properties(width=width, height=height)
    )


def tile_heatmap_chart(
    horiz: Sequence[str],
    vert: Sequence[str],
    values: Sequence[Any],
    *,
    x_order: Sequence[str] | None = None,
    y_order: Sequence[str] | None = None,
    value_order: Sequence[str] | None = None,
    x_label: str = "X",
    y_label: str = "Y",
    value_label: str = "Value",
    is_scale: bool = True,
    stat: str = "mean",
    display_value: bool = False,
    text_rel_size: float = 1.0,
    aspect_ratio: float = 1.0,
    show_legend: bool = False,
    color_palette: str = "colorblind",
) -> alt.Chart | alt.LayerChart:
    """2D Tile Heatmap matching Official `.descriptivesCreateSingleHeatmap`."""
    if not (len(horiz) == len(vert) == len(values)) or len(values) == 0:
        raise ValueError("No valid data for heatmap")

    x_levels = _order_unique([str(h) for h in horiz], x_order)
    y_levels = _order_unique([str(v) for v in vert], y_order)

    grouped: dict[tuple[str, str], list[Any]] = {}
    for h, v, val in zip(horiz, vert, values):
        grouped.setdefault((str(h), str(v)), []).append(val)

    if stat == "identity" and any(len(vs) > 1 for vs in grouped.values()):
        raise ValueError(
            "There must be a unique value per combination of levels of horizontal and vertical axis!"
        )

    is_discrete_val = False
    rows: list[dict[str, Any]] = []
    for (hk, vk), vs in grouped.items():
        if stat == "length":
            agg: Any = int(len(vs))
            lbl = str(agg)
        elif is_scale:
            nums = np.array([float(x) for x in vs if x is not None and math.isfinite(float(x))], dtype=np.float64)
            if len(nums) == 0:
                continue
            if stat == "median":
                agg = float(np.median(nums))
            elif stat == "identity":
                agg = float(nums[0])
            else:
                agg = float(np.mean(nums))
            lbl = f"{agg:.2f}"
        else:
            clean = [str(x) for x in vs if x is not None]
            if not clean:
                continue
            is_discrete_val = True
            if stat == "identity":
                agg = clean[0]
            else:
                # Mode breaking ties by canonical factor level order (`names(which.max(table(x)))`)
                cnts: dict[str, int] = {}
                for c in clean:
                    cnts[c] = cnts.get(c, 0) + 1
                max_c = max(cnts.values())
                tie_order = _order_unique(list(cnts.keys()), value_order)
                agg = next(lv for lv in tie_order if cnts[lv] == max_c)
            lbl = str(agg)
        rows.append({"horizontal": hk, "vertical": vk, "value": agg, "label": lbl})

    if not rows:
        raise ValueError("No non-missing values for heatmap")

    df = pl.DataFrame(rows)
    ratio = max(0.1, float(aspect_ratio))
    base_w = min(640, int((180 + len(x_levels) * 32) * ratio))
    base_h = min(640, 180 + len(y_levels) * 32)
    x_title = _decode(x_label)
    y_title = _decode(y_label)
    v_title = _decode(value_label)

    color_scale = _color_scale_for_palette(color_palette, discrete=is_discrete_val)
    if is_discrete_val:
        val_sort = _order_unique([str(r["value"]) for r in rows], value_order)
        val_enc = alt.Color(
            "value:N",
            title=v_title,
            sort=val_sort,
            scale=color_scale,
            legend=alt.Legend(title=v_title) if show_legend else None,
        )
    else:
        val_enc = alt.Color(
            "value:Q",
            title=v_title,
            scale=color_scale,
            legend=alt.Legend(title=v_title) if show_legend else None,
        )
    tiles = (
        alt.Chart(df)
        .mark_rect(strokeWidth=0.6)
        .encode(
            x=alt.X("horizontal:N", title=x_title, sort=x_levels),
            y=alt.Y("vertical:N", title=y_title, sort=y_levels),
            color=val_enc,
            tooltip=[
                alt.Tooltip("horizontal:N", title=x_title),
                alt.Tooltip("vertical:N", title=y_title),
                alt.Tooltip("label:N", title=v_title),
            ],
        )
    )
    if display_value:
        font_px = max(7.0, min(32.0, 12.0 * float(text_rel_size)))
        txt = (
            alt.Chart(df)
            .mark_text(fontSize=font_px)
            .encode(
                x=alt.X("horizontal:N", sort=x_levels),
                y=alt.Y("vertical:N", sort=y_levels),
                text="label:N",
            )
        )
        return alt.layer(tiles, txt).properties(width=base_w, height=base_h)
    return tiles.properties(width=base_w, height=base_h)
