"""Interactive, theme-free Altair / Vega-Lite plot builders for `jaspDescriptivesNeo`.

Delegates all standard chart families onto canonical `jasp_graphs` builders for 1:1
Vega-Lite v6 parity with R `jaspDescriptivesNg` (`jaspGraphsNg`).
"""

from __future__ import annotations

import math
from typing import Any, Sequence

import altair as alt
import numpy as np
import polars as pl
from scipy import stats as sp_stats

import jasp_graphs as jg
from jasp_stats.timeseries import loess_1d as _loess_1d, loess_eval_weights as _loess_eval_weights

from .stats import (
    fft_gaussian_kde,
    histogram_bin_edges,
    safe_mean,
    safe_std,
)


def _decode(label: str) -> str:
    return jg.decode_label(label)


def _normalize_palette(color_palette: str | None) -> str | None:
    """Normalize JASP colorPalette option names onto canonical `jasp_graphs` keys."""
    if not color_palette:
        return None
    p = str(color_palette).strip().lower()
    if not p:
        return None
    if p == "colorblind2":
        return "colorblindalt"
    return p


def _discrete_palette_scale(color_palette: str | None, domain: Sequence[str]) -> Any:
    """Return an Altair Scale with explicit domain + cycled JASP palette range, or alt.Undefined."""
    pal = jg.resolve_palette(_normalize_palette(color_palette))
    if not pal:
        return alt.Undefined
    dom = [str(x) for x in domain]
    n = max(1, len(dom))
    rng = [pal[i % len(pal)] for i in range(n)]
    return alt.Scale(domain=dom, range=rng)


def _heatmap_color_scheme(color_palette: str | None) -> str:
    """Map JASP colorPalette option to sequential Vega-Lite scheme for numeric heatmaps."""
    p = _normalize_palette(color_palette) or "colorblind"
    if p == "viridis":
        return "viridis"
    if p in ("gray", "grey"):
        return "greys"
    return "blues"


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
    """Histogram with optional KDE density curve and rug marks via `jg.histogram`. Returns `(chart, capped_fd)`."""
    arr = np.asarray(values, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if len(arr) == 0:
        raise ValueError("No finite observations available")

    x_title = _decode(variable_name)
    edges, capped_fd = histogram_bin_edges(
        arr, bin_width_type=bin_width_type, manual_bins=manual_bins
    )
    chart = jg.histogram(
        arr,
        bin_edges=edges,
        density=display_density,
        show_density_curve=display_density,
        show_rug=rugs,
        x_label=x_title,
        width=width,
        height=height,
    )
    return chart, capped_fd


def distribution_barplot(
    values: Sequence[str],
    variable_name: str,
    *,
    level_order: Sequence[str] | None = None,
    width: int = 460,
    height: int = 320,
) -> alt.Chart:
    """Categorical frequency bar plot preserving level order via `jg.frequency_bar`."""
    if not values:
        raise ValueError("No non-missing observations available")

    str_vals = [str(v) for v in values]
    counts: dict[str, int] = {}
    for s in str_vals:
        counts[s] = counts.get(s, 0) + 1

    order = _order_unique(str_vals, level_order)
    cats = [lv for lv in order if counts.get(lv, 0) > 0]
    cnts = [float(counts[lv]) for lv in cats]
    x_title = _decode(variable_name)

    return jg.frequency_bar(
        cats,
        cnts,
        category_order=cats,
        category_label=x_title,
        y_label="Counts",
        width=width,
        height=height,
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
    """Upper-triangle correlation matrix plot (diagonal `jg.histogram` + upper `jg.scatter` + lower spacer)."""
    p = len(var_names)
    if p < 2:
        raise ValueError("Correlation plot requires at least two scale variables")
    cell = max(120, min(200, int(600 // max(1, p))))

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
                    panel_d: alt.Chart | alt.LayerChart = (
                        alt.Chart(pl.DataFrame({"t": [msg]}))
                        .mark_text(size=11)
                        .encode(text="t:N")
                        .properties(width=cell, height=cell)
                    )
                    if r_idx == 0:
                        panel_d = panel_d.properties(title=c_disp)
                    hcells.append(panel_d)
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
                    panel_u: alt.Chart | alt.LayerChart = (
                        alt.Chart(pl.DataFrame({"t": [msg]}))
                        .mark_text(size=11)
                        .encode(text="t:N")
                        .properties(width=cell, height=cell)
                    )
                    if r_idx == 0:
                        panel_u = panel_u.properties(title=c_disp)
                    hcells.append(panel_u)
                else:
                    if len(xc) > 1500:
                        idx = rng.choice(len(xc), size=1500, replace=False)
                        xp, yp = xc[idx], yc[idx]
                    else:
                        xp, yp = xc, yc
                    panel = jg.scatter(
                        xp,
                        yp,
                        x_label="",
                        y_label="",
                        selectable=False,
                        show_legend=False,
                        add_regression=True,
                        regression_type="linear",
                        show_ci=False,
                        plot_above="none",
                        plot_right="none",
                        width=cell,
                        height=cell,
                    )
                    if r_idx == 0:
                        panel = panel.properties(title=c_disp)
                    hcells.append(panel)
            else:
                # Lower triangle: clean spacer with row label on col 0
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
        vrows.append(alt.hconcat(*hcells, spacing=8))
    return alt.vconcat(*vrows, spacing=8).resolve_scale(x="independent", y="independent")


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
    width: int = 460,
    height: int = 320,
) -> alt.LayerChart:
    """Customizable JASP boxplot / violin / jitter plot via `jg.box_plot`."""
    if not (show_box or show_violin or show_jitter):
        raise ValueError("Plotting is not possible: No plot type selected!")

    val_arr = np.asarray(values, dtype=np.float64)
    grp_arr = [str(g) for g in groups]
    rid_arr = (
        [int(r) for r in row_ids]
        if row_ids is not None
        else list(range(len(val_arr)))
    )

    mask = np.isfinite(val_arr)
    val_arr = val_arr[mask]
    grp_arr = [g for g, ok in zip(grp_arr, mask.tolist()) if ok]
    rid_arr = [r for r, ok in zip(rid_arr, mask.tolist()) if ok]
    if len(val_arr) == 0:
        raise ValueError("No finite observations available")

    unique_groups = _order_unique(grp_arr, group_order)
    chart = jg.box_plot(
        groups=grp_arr,
        values=val_arr,
        row_ids=rid_arr,
        group_order=unique_groups,
        group_label=_decode(group_label) or "Total",
        value_label=_decode(value_label),
        use_color_palette=use_color_palette,
        color_palette=_normalize_palette(color_palette),
        show_box=show_box,
        show_violin=show_violin,
        show_jitter=show_jitter,
        show_outliers=True,
        label_outliers=label_outliers,
        quantiles_type=qtype,
        horizontal=False,
        selectable=True,
        seed=42,
        width=width,
        height=height,
    )
    return chart


def interval_plot_chart(
    groups: Sequence[str],
    values: np.ndarray,
    *,
    group_order: Sequence[str] | None = None,
    group_label: str = "Total",
    value_label: str = "Value",
    width: int = 420,
    height: int = 300,
) -> alt.LayerChart:
    """Mean +/- 95% normal confidence interval plot via `jg.descriptives_interval`."""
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
        mu = safe_mean(gv)
        err = z_crit * safe_std(gv, ddof=1) / math.sqrt(len(gv)) if len(gv) > 1 else 0.0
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
    show_labels: bool = True,
    width: int = 420,
    height: int = 320,
) -> alt.Chart | alt.LayerChart:
    """Vega-Lite pie chart for nominal/ordinal variables via `jg.pie_plot`."""
    if not values:
        raise ValueError("No non-missing observations available")

    str_vals = [str(v) for v in values]
    counts: dict[str, int] = {}
    for s in str_vals:
        counts[s] = counts.get(s, 0) + 1

    order = _order_unique(str_vals, level_order)
    cats = [lv for lv in order if counts.get(lv, 0) > 0]
    cnts = [float(counts[lv]) for lv in cats]
    if not cats:
        raise ValueError("No non-missing observations available")

    return jg.pie_plot(
        cats,
        cnts,
        category_order=cats,
        category_label=_decode(variable_name),
        color_palette=_normalize_palette(color_palette),
        show_labels=show_labels,
        width=width,
        height=height,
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
        max_stack = max(stack_counts.values(), default=1)
        y_top = float(max_stack + max(1.5, math.ceil(max_stack * 0.12)))
        step_px = float(height) / y_top
        max_diam = max(4.0, 0.80 * step_px)
        base_size = min(44, max(12, int(math.pi * (max_diam / 2.0) ** 2)))
        sel_size = min(70, max(base_size + 12, int(base_size * 1.55)))
        df = pl.DataFrame(rows)
        sel = alt.selection_point(name="jasp_select", fields=["_row_id"], toggle=True)
        return (
            alt.Chart(df)
            .mark_circle(clip=True)
            .encode(
                x=alt.X("x:Q", title=x_title, scale=alt.Scale(zero=False)),
                y=alt.Y("stack:Q", title=None, axis=None, scale=alt.Scale(domain=[0.0, y_top])),
                opacity=alt.when(sel).then(alt.value(0.9)).otherwise(alt.value(0.25)),
                size=alt.when(sel).then(alt.value(sel_size)).otherwise(alt.value(base_size)),
                tooltip=[
                    alt.Tooltip("_row_id:Q", title="Row"),
                    alt.Tooltip("value:Q", format=".3f", title=x_title),
                ],
            )
            .add_params(sel)
            .properties(width=width, height=height)
        )

    # Categorical stacked dot plot
    str_vals = [str(v) for v in values]
    order = _order_unique(str_vals, level_order)
    stack_counts_cat: dict[str, int] = {}
    rows_cat = []
    for cat, rid in zip(str_vals, rids):
        c = stack_counts_cat.get(cat, 0) + 1
        stack_counts_cat[cat] = c
        rows_cat.append({"_row_id": rid, "category": cat, "stack": c})
    max_stack_cat = max(stack_counts_cat.values(), default=1)
    y_top_cat = float(max_stack_cat + max(1.5, math.ceil(max_stack_cat * 0.12)))
    step_px_cat = float(height) / y_top_cat
    max_diam_cat = max(4.0, 0.80 * step_px_cat)
    base_size_cat = min(44, max(12, int(math.pi * (max_diam_cat / 2.0) ** 2)))
    sel_size_cat = min(70, max(base_size_cat + 12, int(base_size_cat * 1.55)))
    compact_labels = len(order) <= 8 and max((len(lv) for lv in order), default=0) <= 14
    x_axis_cat = alt.Axis(labelAngle=0) if compact_labels else alt.Undefined
    df_cat = pl.DataFrame(rows_cat)
    sel = alt.selection_point(name="jasp_select", fields=["_row_id"], toggle=True)
    return (
        alt.Chart(df_cat)
        .mark_circle(clip=True)
        .encode(
            x=alt.X("category:N", title=x_title, sort=order, axis=x_axis_cat),
            y=alt.Y("stack:Q", title=None, axis=None, scale=alt.Scale(domain=[0.0, y_top_cat])),
            opacity=alt.when(sel).then(alt.value(0.9)).otherwise(alt.value(0.25)),
            size=alt.when(sel).then(alt.value(sel_size_cat)).otherwise(alt.value(base_size_cat)),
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
    width: int = 460,
    height: int = 340,
) -> alt.Chart | alt.LayerChart | alt.VConcatChart | alt.HConcatChart:
    """Pairwise scatter plot with degree-2 LOESS / OLS regression, Dark-safe CI band,
    padded nice axis domains (preventing points below rangeframe spines), and marginals.
    """
    x_lbl = _decode(x_label)
    y_lbl = _decode(y_label)
    g_lbl = _decode(group_label) if group_label else "Group"
    if regression_type not in ("linear", "smooth"):
        raise ValueError("regression_type must be 'linear' or 'smooth'")
    if plot_above not in ("density", "histogram", "none") or plot_right not in ("density", "histogram", "none"):
        raise ValueError("plot_above and plot_right must be 'density', 'histogram', or 'none'")

    ci_lvl = float(ci_level)
    if math.isfinite(ci_lvl) and 1.0 < ci_lvl < 100.0:
        ci_lvl = ci_lvl / 100.0
    if not math.isfinite(ci_lvl) or ci_lvl <= 0.0 or ci_lvl >= 1.0:
        ci_lvl = 0.95

    x_arr = np.asarray(x, dtype=np.float64)
    y_arr = np.asarray(y, dtype=np.float64)
    if len(x_arr) != len(y_arr) or len(x_arr) == 0:
        raise ValueError("Scatter plot requires non-empty equal-length x and y")
    rids = [int(r) for r in row_ids] if row_ids is not None else list(range(len(x_arr)))
    grp_vals = [str(g) for g in groups] if groups is not None else None

    mask = np.isfinite(x_arr) & np.isfinite(y_arr)
    if int(np.sum(mask)) < 2:
        raise ValueError("Scatter plot requires at least 2 complete observations")

    x_clean = x_arr[mask].tolist()
    y_clean = y_arr[mask].tolist()
    rids_clean = [r for r, ok in zip(rids, mask.tolist()) if ok]

    unique_groups: list[str] | None = None
    color_enc: alt.Color | None = None
    g_clean: list[str] | None = None
    if grp_vals is not None:
        g_clean = [g for g, ok in zip(grp_vals, mask.tolist()) if ok]
        obs_g = set(g_clean)
        unique_groups = []
        if group_order is not None:
            for g in group_order:
                gs = str(g)
                if gs in obs_g and gs not in unique_groups:
                    unique_groups.append(gs)
        for g in g_clean:
            if g not in unique_groups:
                unique_groups.append(g)
        pal = jg.resolve_palette(_normalize_palette(color_palette))
        ckw: dict[str, object] = {
            "title": g_lbl,
            "sort": unique_groups,
            "legend": alt.Legend(title=g_lbl) if show_legend else None,
        }
        if pal:
            ckw["scale"] = alt.Scale(domain=unique_groups, range=pal)
        color_enc = alt.Color("group:N", **ckw)

    # Compute regression / degree-2 LOESS curves first so y-domain encloses points + CI bands
    reg_rows: list[dict[str, object]] = []
    if add_regression and len(x_clean) >= 2:
        subsets: list[tuple[str | None, np.ndarray, np.ndarray]] = []
        xa_all = np.asarray(x_clean, dtype=np.float64)
        ya_all = np.asarray(y_clean, dtype=np.float64)
        if unique_groups is not None and g_clean is not None:
            for gn in unique_groups:
                idx = [i for i, gv in enumerate(g_clean) if gv == gn]
                subsets.append((gn, xa_all[idx], ya_all[idx]))
        else:
            subsets.append((None, xa_all, ya_all))

        z_crit = float(sp_stats.norm.ppf(0.5 + 0.5 * ci_lvl))
        for g_name, xs, ys in subsets:
            if len(xs) < 2:
                continue
            sx = float(np.max(np.abs(xs)))
            sy = float(np.max(np.abs(ys)))
            scale_x = sx if (math.isfinite(sx) and (sx >= 1e100 or (0.0 < sx <= 1e-100))) else 1.0
            scale_y = sy if (math.isfinite(sy) and (sy >= 1e100 or (0.0 < sy <= 1e-100))) else 1.0
            xs_s = xs / scale_x if scale_x != 1.0 else xs
            ys_s = ys / scale_y if scale_y != 1.0 else ys
            x_mean_s = float(np.mean(xs_s))
            sxx_s = float(np.sum((xs_s - x_mean_s) ** 2))
            if not math.isfinite(sxx_s) or sxx_s <= 0.0:
                continue
            grid = np.linspace(float(xs.min()), float(xs.max()), 80)
            grid_s = grid / scale_x if scale_x != 1.0 else grid

            yhat: np.ndarray | None = None
            se_arr: np.ndarray | None = None
            crit = z_crit
            if regression_type == "smooth" and len(xs) >= 5:
                try:
                    yh_lo, se_lo, _ = _loess_1d(xs, ys, grid, span=0.75)
                    keep = np.isfinite(yh_lo)
                    if int(np.sum(keep)) >= 2:
                        grid = grid[keep]
                        yhat = yh_lo[keep]
                        se_arr = np.where(np.isfinite(se_lo[keep]), se_lo[keep], 0.0)
                except Exception:
                    yhat = None

            if yhat is None:
                y_mean_s = float(np.mean(ys_s))
                slope_s = float(np.sum((xs_s - x_mean_s) * (ys_s - y_mean_s)) / sxx_s)
                intercept_s = y_mean_s - slope_s * x_mean_s
                yhat = (intercept_s + slope_s * grid_s) * scale_y
                if add_ci and len(xs) >= 3:
                    resid_s = ys_s - (intercept_s + slope_s * xs_s)
                    s2_s = float(np.sum(resid_s * resid_s)) / float(len(xs) - 2)
                    se_arr = (
                        np.sqrt(np.maximum(s2_s * (1.0 / len(xs) + ((grid_s - x_mean_s) ** 2) / sxx_s), 0.0))
                        * scale_y
                    )
                    crit = float(sp_stats.t.ppf(0.5 + 0.5 * ci_lvl, df=len(xs) - 2))

            for xv, yv, sev in zip(
                grid.tolist(),
                yhat.tolist(),
                (se_arr.tolist() if se_arr is not None else [0.0] * len(grid)),
            ):
                r: dict[str, object] = {"x": xv, "y": yv}
                if g_name is not None:
                    r["group"] = g_name
                if add_ci and se_arr is not None:
                    half = crit * float(sev)
                    r["lo"] = yv - half
                    r["hi"] = yv + half
                reg_rows.append(r)

    x_min, x_max = min(x_clean), max(x_clean)
    y_min_pt, y_max_pt = min(y_clean), max(y_clean)
    y_span_pt = max(y_max_pt - y_min_pt, 1e-6)
    y_lo_all = y_min_pt
    y_hi_all = y_max_pt
    if add_ci and reg_rows:
        clamp_lo = y_min_pt - 0.5 * y_span_pt
        clamp_hi = y_max_pt + 0.5 * y_span_pt
        for r in reg_rows:
            lo_v = r.get("lo")
            hi_v = r.get("hi")
            if isinstance(lo_v, (int, float)) and math.isfinite(lo_v):
                y_lo_all = min(y_lo_all, max(clamp_lo, float(lo_v)))
            if isinstance(hi_v, (int, float)) and math.isfinite(hi_v):
                y_hi_all = max(y_hi_all, min(clamp_hi, float(hi_v)))

    x_pad = (x_max - x_min) * 0.05 if x_max > x_min else 1e-6
    y_pad = (y_hi_all - y_lo_all) * 0.05 if y_hi_all > y_lo_all else 1e-6
    x_dom = [x_min - x_pad, x_max + x_pad]
    y_dom = [y_lo_all - y_pad, y_hi_all + y_pad]
    x_scale = alt.Scale(domain=x_dom, zero=False, nice=True)
    y_scale = alt.Scale(domain=y_dom, zero=False, nice=True)

    data: dict[str, list[object]] = {"_row_id": rids_clean, "x": x_clean, "y": y_clean}
    tooltips: list[alt.Tooltip] = [
        alt.Tooltip("_row_id:Q", title="Row"),
        alt.Tooltip("x:Q", format=".3f", title=x_lbl),
        alt.Tooltip("y:Q", format=".3f", title=y_lbl),
    ]
    if g_clean is not None:
        data["group"] = g_clean
        tooltips.insert(1, alt.Tooltip("group:N", title=g_lbl))

    sel = alt.selection_point(name="jasp_select", fields=["_row_id"], toggle=True)
    enc: dict[str, object] = {
        "x": alt.X("x:Q", title=x_lbl, scale=x_scale),
        "y": alt.Y("y:Q", title=y_lbl, scale=y_scale),
        "tooltip": tooltips,
        "opacity": alt.when(sel).then(alt.value(0.92)).otherwise(alt.value(0.2)),
        "size": alt.when(sel).then(alt.value(65)).otherwise(alt.value(36)),
    }
    if color_enc is not None:
        enc["color"] = color_enc

    pts = alt.Chart(pl.DataFrame(data)).mark_circle(clip=True).encode(**enc).add_params(sel)

    main_layers: list[alt.Chart] = []
    reg_band: alt.Chart | None = None
    reg_line: alt.Chart | None = None
    if reg_rows:
        reg_df = pl.DataFrame(reg_rows)
        if add_ci and "lo" in reg_df.columns:
            band_enc: dict[str, object] = {
                "x": alt.X("x:Q", scale=x_scale),
                "y": alt.Y("lo:Q", scale=y_scale),
                "y2": "hi:Q",
            }
            if color_enc is not None:
                band_enc["color"] = color_enc
            reg_band = alt.Chart(reg_df).mark_area(opacity=0.30, clip=True).encode(**band_enc)
        line_enc: dict[str, object] = {
            "x": alt.X("x:Q", scale=x_scale),
            "y": alt.Y("y:Q", scale=y_scale),
        }
        if color_enc is not None:
            line_enc["color"] = color_enc
        reg_line = alt.Chart(reg_df).mark_line(strokeWidth=2.0, clip=True).encode(**line_enc)

    if reg_band is not None:
        main_layers.append(reg_band)
    main_layers.append(pts)
    if reg_line is not None:
        main_layers.append(reg_line)

    if len(main_layers) == 1:
        main_chart: alt.Chart | alt.LayerChart = main_layers[0].properties(width=width, height=height)
    else:
        mc = alt.layer(*main_layers).properties(width=width, height=height)
        if color_enc is not None:
            mc = mc.resolve_scale(color="shared").resolve_legend(color="shared")
        main_chart = mc

    has_marginals = plot_above != "none" or plot_right != "none"
    if not has_marginals:
        return main_chart

    def _build_marginal(arr_vals: list[float], kind: str, vertical: bool, dom: list[float]) -> alt.Chart | alt.LayerChart | None:
        if kind == "none" or len(arr_vals) < 2:
            return None
        m_size = 76
        arr_np = np.asarray(arr_vals, dtype=np.float64)
        dom_scale = alt.Scale(domain=dom, zero=False, nice=True)
        loop_g: list[str | None] = list(unique_groups) if unique_groups is not None else [None]

        arr_sd = safe_std(arr_np, ddof=1)
        if kind == "density" and math.isfinite(arr_sd) and arr_sd > 0.0:
            m_rows: list[dict[str, object]] = []
            for g in loop_g:
                if g is not None and g_clean is not None:
                    ga = np.asarray([v for v, gv in zip(arr_vals, g_clean) if gv == g], dtype=np.float64)
                else:
                    ga = arr_np
                ga_sd = safe_std(ga, ddof=1)
                if len(ga) < 2 or not math.isfinite(ga_sd) or ga_sd == 0.0:
                    continue
                grid_m = np.linspace(dom[0], dom[1], 128)
                dens = jg.gaussian_kde(ga, grid_m)
                for xv, dv in zip(grid_m.tolist(), dens.tolist()):
                    row: dict[str, object] = {"v": xv, "d": dv}
                    if g is not None:
                        row["group"] = g
                    m_rows.append(row)
            if not m_rows:
                return None
            mdf = pl.DataFrame(m_rows)
            ckw_m: dict[str, object] = {"color": color_enc} if color_enc is not None else {}
            if vertical:
                area_r = alt.Chart(mdf).mark_area(orient="horizontal", opacity=0.35, clip=True).encode(
                    y=alt.Y("v:Q", axis=None, scale=dom_scale),
                    x=alt.X("d:Q", axis=None, stack=None),
                    **ckw_m,
                )
                line_r = alt.Chart(mdf).mark_line(strokeWidth=1.6, clip=True).encode(
                    y=alt.Y("v:Q", axis=None, scale=dom_scale),
                    x=alt.X("d:Q", axis=None),
                    order="v:Q",
                    **ckw_m,
                )
                return alt.layer(area_r, line_r).properties(width=m_size, height=height)
            return (
                alt.Chart(mdf)
                .mark_area(opacity=0.35, clip=True, line={"strokeWidth": 1.6})
                .encode(
                    x=alt.X("v:Q", axis=None, scale=dom_scale),
                    y=alt.Y("d:Q", axis=None, stack=None),
                    **ckw_m,
                )
                .properties(width=width, height=m_size)
            )

        if kind == "histogram":
            nb = max(2, int(math.ceil(math.log2(len(arr_np)) + 1.0)))
            edges = (
                np.linspace(float(arr_np.min()), float(arr_np.max()), nb + 1)
                if (math.isfinite(arr_sd) and arr_sd > 0.0)
                else np.array([float(arr_np[0]) - 0.5, float(arr_np[0]) + 0.5])
            )
            h_rows: list[dict[str, object]] = []
            for g in loop_g:
                if g is not None and g_clean is not None:
                    ga = np.asarray([v for v, gv in zip(arr_vals, g_clean) if gv == g], dtype=np.float64)
                else:
                    ga = arr_np
                if len(ga) == 0:
                    continue
                cnts, _ = np.histogram(ga, bins=edges)
                for b0, b1, c in zip(edges[:-1].tolist(), edges[1:].tolist(), cnts.astype(int).tolist()):
                    row_h: dict[str, object] = {"b0": b0, "b1": b1, "c": c}
                    if g is not None:
                        row_h["group"] = g
                    h_rows.append(row_h)
            if not h_rows:
                return None
            hdf = pl.DataFrame(h_rows)
            h_op = 0.45 if color_enc is not None else 0.75
            ckw_h: dict[str, object] = {"color": color_enc} if color_enc is not None else {}
            if vertical:
                return (
                    alt.Chart(hdf)
                    .mark_bar(opacity=h_op, clip=True, strokeWidth=0.5)
                    .encode(
                        y=alt.Y("b0:Q", bin=alt.Bin(binned=True), axis=None, scale=dom_scale),
                        y2="b1:Q",
                        x=alt.X("c:Q", axis=None, stack=None),
                        **ckw_h,
                    )
                    .properties(width=m_size, height=height)
                )
            return (
                alt.Chart(hdf)
                .mark_bar(opacity=h_op, clip=True, strokeWidth=0.5)
                .encode(
                    x=alt.X("b0:Q", bin=alt.Bin(binned=True), axis=None, scale=dom_scale),
                    x2="b1:Q",
                    y=alt.Y("c:Q", axis=None, stack=None),
                    **ckw_h,
                )
                .properties(width=width, height=m_size)
            )
        return None

    top_chart = _build_marginal(x_clean, plot_above, vertical=False, dom=x_dom)
    right_chart = _build_marginal(y_clean, plot_right, vertical=True, dom=y_dom)

    out: alt.Chart | alt.LayerChart | alt.VConcatChart | alt.HConcatChart
    if top_chart is None and right_chart is None:
        out = main_chart
    elif top_chart is not None and right_chart is None:
        out = alt.vconcat(top_chart, main_chart, spacing=4)
    elif top_chart is None and right_chart is not None:
        out = alt.hconcat(main_chart, right_chart, spacing=4)
    else:
        assert top_chart is not None and right_chart is not None
        out = alt.vconcat(top_chart, alt.hconcat(main_chart, right_chart, spacing=4), spacing=4)

    if color_enc is not None and (top_chart is not None or right_chart is not None):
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
    height: int = 320,
) -> alt.LayerChart:
    """Dual-axis Pareto chart (left Counts bars + right Percentage (%) cumulative line)."""
    pairs = [
        (str(c), float(v))
        for c, v in zip(categories, counts)
        if math.isfinite(float(v)) and float(v) >= 0.0
    ]
    if not pairs:
        raise ValueError("No non-missing values for Pareto plot")
    pairs.sort(key=lambda kv: -kv[1])
    tot = sum(v for _, v in pairs)
    if tot <= 0.0:
        raise ValueError("Total count must be positive for Pareto plot")

    cats = [c for c, _ in pairs]
    cnts = [v for _, v in pairs]
    cum_pcts: list[float] = []
    running = 0.0
    for v in cnts:
        running += v
        cum_pcts.append(100.0 * running / tot)

    x_title = _decode(variable_name)
    df = pl.DataFrame(
        {
            "category": cats,
            "count": cnts,
            "cum_pct": cum_pcts,
            "rank": list(range(len(cats))),
        }
    )

    x_axis = alt.Axis(labelAngle=-45) if tilt_labels else alt.Axis()
    x_enc = alt.X("category:N", title=x_title, sort=cats, axis=x_axis)
    y_cnt_enc = alt.Y(
        "count:Q",
        title="Counts",
        scale=alt.Scale(domain=[0.0, float(tot)], nice=False),
        axis=alt.Axis(orient="left"),
    )
    y_pct_enc = alt.Y(
        "cum_pct:Q",
        title="Percentage (%)",
        scale=alt.Scale(domain=[0.0, 100.0], nice=False),
        axis=alt.Axis(orient="right", grid=False, values=[0, 20, 40, 60, 80, 100]),
    )

    bars = (
        alt.Chart(df)
        .mark_bar(color="#999999", opacity=0.65, strokeWidth=0.8, clip=True)
        .encode(
            x=x_enc,
            y=y_cnt_enc,
            tooltip=[
                alt.Tooltip("category:N", title=x_title),
                alt.Tooltip("count:Q", title="Counts"),
                alt.Tooltip("cum_pct:Q", format=".1f", title="Cumulative %"),
            ],
        )
    )

    right_layers: list[alt.Chart] = [
        alt.Chart(df)
        .mark_line(color="#D55E00", strokeWidth=2.0, clip=True)
        .encode(
            x=x_enc,
            y=y_pct_enc,
            order=alt.Order("rank:Q"),
            tooltip=[
                alt.Tooltip("category:N", title=x_title),
                alt.Tooltip("cum_pct:Q", format=".1f", title="Cumulative %"),
            ],
        ),
        alt.Chart(df)
        .mark_point(filled=True, color="#D55E00", size=55, clip=False)
        .encode(
            x=x_enc,
            y=y_pct_enc,
            tooltip=[
                alt.Tooltip("category:N", title=x_title),
                alt.Tooltip("count:Q", title="Counts"),
                alt.Tooltip("cum_pct:Q", format=".1f", title="Cumulative %"),
            ],
        ),
    ]

    if show_rule:
        rule_pct = max(0.0, min(100.0, float(rule_ci) * 100.0))
        right_layers.insert(
            0,
            alt.Chart(pl.DataFrame({"cum_pct": [rule_pct]}))
            .mark_rule(color="#D55E00", strokeDash=[5, 4], opacity=0.75, strokeWidth=1.4, clip=True)
            .encode(y=y_pct_enc),
        )

    return (
        alt.layer(bars, alt.layer(*right_layers))
        .resolve_scale(y="independent")
        .properties(width=width, height=height)
    )


def likert_plot_chart(
    item_pcts: dict[str, list[float]],
    levels: Sequence[str],
    *,
    font_size: str = "normal",
    color_palette: str | None = None,
    width: int = 520,
    height: int | None = None,
) -> alt.LayerChart:
    """Diverging centered horizontal stacked Likert chart with symmetric positive % ticks."""
    n_levels = len(levels)
    if n_levels < 2:
        raise ValueError("Items must have 2 or more levels!")
    if not item_pcts:
        raise ValueError("No items available for Likert plot")

    items_ordered = [_decode(k) for k in item_pcts.keys()]
    level_strs = [str(lv) for lv in levels]
    has_center = (n_levels % 2) == 1
    mid_idx = n_levels // 2

    bar_rows: list[dict[str, Any]] = []
    left_lbls: list[dict[str, Any]] = []
    center_lbls: list[dict[str, Any]] = []
    right_lbls: list[dict[str, Any]] = []

    for item_lbl, raw_pcts in zip(items_ordered, item_pcts.values()):
        pcts = [float(p) if math.isfinite(float(p)) else 0.0 for p in raw_pcts]
        if len(pcts) < n_levels:
            pcts.extend([0.0] * (n_levels - len(pcts)))
        pcts = pcts[:n_levels]
        tot = sum(pcts)
        if tot > 0.0 and abs(tot - 100.0) > 1e-6:
            pcts = [100.0 * p / tot for p in pcts]

        center_half = 0.5 * pcts[mid_idx] if has_center else 0.0
        neg_sum = sum(pcts[:mid_idx])
        pos_start_idx = mid_idx + 1 if has_center else mid_idx
        pos_sum = sum(pcts[pos_start_idx:])

        cursor = -(neg_sum + center_half)
        for c_idx in range(n_levels):
            w = pcts[c_idx]
            x0 = cursor
            x1 = cursor + w
            cursor = x1
            bar_rows.append(
                {
                    "item": item_lbl,
                    "category": level_strs[c_idx],
                    "order": c_idx,
                    "pct": w,
                    "x0": x0,
                    "x1": x1,
                }
            )

        left_lbls.append({"item": item_lbl, "x": -104.0, "label": f"{round(neg_sum):.0f}%"})
        right_lbls.append({"item": item_lbl, "x": 104.0, "label": f"{round(pos_sum):.0f}%"})
        if has_center:
            center_lbls.append({"item": item_lbl, "x": 0.0, "label": f"{round(pcts[mid_idx]):.0f}%"})

    fsize = {"small": 10, "normal": 11, "large": 13}.get(str(font_size).strip().lower(), 11)
    eff_height = int(height) if height is not None else max(180, 48 * len(items_ordered) + 80)

    x_scale = alt.Scale(domain=[-120.0, 120.0], nice=False)
    x_axis = alt.Axis(values=[-100, -50, 0, 50, 100], labelExpr="abs(datum.value)")
    x_bar_enc = alt.X("x0:Q", title="Percentage", scale=x_scale, axis=x_axis)
    x_pt_enc = alt.X("x:Q", title="Percentage", scale=x_scale, axis=x_axis)
    y_enc = alt.Y("item:N", title="", sort=items_ordered)

    pal_scale = _discrete_palette_scale(color_palette or "ggplot2", level_strs)

    # Layer 0: dashed zero reference line BEHIND opaque bars so it never slices through center % text
    zero_rule = (
        alt.Chart(pl.DataFrame({"x": [0.0]}))
        .mark_rule(strokeDash=[4, 4], opacity=0.65, clip=True)
        .encode(x=x_pt_enc)
    )
    bars = (
        alt.Chart(pl.DataFrame(bar_rows))
        .mark_bar(opacity=1.0, strokeWidth=0.6, clip=True)
        .encode(
            x=x_bar_enc,
            x2="x1:Q",
            y=y_enc,
            color=alt.Color(
                "category:N",
                title=None,
                sort=level_strs,
                scale=pal_scale,
                legend=alt.Legend(orient="bottom"),
            ),
            order=alt.Order("order:Q"),
            tooltip=[
                alt.Tooltip("item:N", title="Item"),
                alt.Tooltip("category:N", title="Response"),
                alt.Tooltip("pct:Q", format=".1f", title="Percentage"),
            ],
        )
    )
    left_txt = (
        alt.Chart(pl.DataFrame(left_lbls))
        .mark_text(align="right", fontSize=fsize, clip=True)
        .encode(x=x_pt_enc, y=y_enc, text="label:N")
    )
    right_txt = (
        alt.Chart(pl.DataFrame(right_lbls))
        .mark_text(align="left", fontSize=fsize, clip=True)
        .encode(x=x_pt_enc, y=y_enc, text="label:N")
    )
    layers: list[alt.Chart] = [zero_rule, bars, left_txt, right_txt]
    if center_lbls:
        layers.append(
            alt.Chart(pl.DataFrame(center_lbls))
            .mark_text(align="center", fontSize=fsize, fontWeight="bold", clip=True)
            .encode(x=x_pt_enc, y=y_enc, text="label:N")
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
    """Customizable Frequency plots (categorical via `jg.frequency_bar`, scale density/histogram)."""
    x_title = _decode(variable_name)
    sep_title = _decode(separator_name) if separator_name else "Group"
    alpha = max(0.05, min(1.0, 1.0 - float(transparency) / 100.0))
    norm_pal = _normalize_palette(color_palette)

    if not is_scale:
        if len(values) < 2:
            raise ValueError("Plotting not possible: fewer than 2 observations")
        str_vals = [str(x) for x in values]
        order = _order_unique(str_vals, level_order)
        y_title = (
            "Conditional proportion"
            if cat_type == "condProp"
            else ("Counts" if cat_type == "count" else "Proportion")
        )
        if separator is not None:
            sep_str = [str(s) for s in separator]
            sep_levels = _order_unique(sep_str, sep_order)
            sep_counts: dict[str, int] = {}
            for s in sep_str:
                sep_counts[s] = sep_counts.get(s, 0) + 1
            if any(c == 1 for c in sep_counts.values()):
                raise ValueError("Levels within variable require at least two or more data points!")
            pair_counts: dict[tuple[str, str], int] = {}
            row_totals: dict[str, int] = {}
            for v, s in zip(str_vals, sep_str):
                pair_counts[(v, s)] = pair_counts.get((v, s), 0) + 1
                row_totals[v] = row_totals.get(v, 0) + 1
            grand = max(1, len(str_vals))
            cats_out: list[str] = []
            grps_out: list[str] = []
            y_out: list[float] = []
            for lv in order:
                for sl in sep_levels:
                    c = pair_counts.get((lv, sl), 0)
                    if cat_type == "condProp":
                        y_val = c / max(1, row_totals.get(lv, 0))
                    elif cat_type == "count":
                        y_val = float(c)
                    else:
                        y_val = c / grand
                    cats_out.append(lv)
                    grps_out.append(sl)
                    y_out.append(y_val)
            return jg.frequency_bar(
                cats_out,
                y_out,
                groups=grps_out,
                category_order=order,
                group_order=sep_levels,
                category_label=x_title,
                y_label=y_title,
                group_label=sep_title,
                position="dodge",
                color_palette=norm_pal,
                width=460,
                height=320,
            )

        # Unseparated categorical
        counts: dict[str, int] = {}
        for s in str_vals:
            counts[s] = counts.get(s, 0) + 1
        grand = max(1, len(str_vals))
        cats_u = [lv for lv in order if counts.get(lv, 0) > 0]
        y_u = [
            float(counts[lv]) if cat_type == "count" else counts[lv] / grand
            for lv in cats_u
        ]
        return jg.frequency_bar(
            cats_u,
            y_u,
            category_order=cats_u,
            category_label=x_title,
            y_label=y_title,
            width=460,
            height=320,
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

    color_scale = _discrete_palette_scale(norm_pal, sep_levels) if sep_c is not None else alt.Undefined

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
            .mark_area(opacity=alpha, clip=True, line={"strokeWidth": 1.8})
            .encode(**enc_d)
            .properties(width=width, height=height)
        )

    # Scale histogram (Sturges bins, matching Official)
    edges, _ = histogram_bin_edges(arr, bin_width_type="sturges")
    if sep_c is None:
        return jg.histogram(
            arr,
            bin_edges=edges,
            x_label=x_title,
            width=width,
            height=height,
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
    """2D Tile Heatmap via canonical `jg.heatmap` (numeric/count) or aligned discrete tile chart."""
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

    ratio = max(0.2, min(5.0, float(aspect_ratio)))
    n_h = max(1, len(x_levels))
    n_v = max(1, len(y_levels))
    base_cell = 70.0
    w_px = max(220, min(640, int(math.floor(n_h * base_cell * ratio + 0.5))))
    h_px = max(180, min(560, int(math.floor(n_v * base_cell + 0.5))))
    fsize = max(7, min(24, int(math.floor(11.0 * float(text_rel_size) + 0.5))))

    x_title = _decode(x_label)
    y_title = _decode(y_label)
    v_title = _decode(value_label)

    is_discrete_val = (not is_scale) and (stat != "length")

    if not is_discrete_val:
        mat = np.full((len(y_levels), len(x_levels)), np.nan, dtype=np.float64)
        has_any = False
        for ri, vk in enumerate(y_levels):
            for ci, hk in enumerate(x_levels):
                vs = grouped.get((hk, vk))
                if not vs:
                    continue
                if stat == "length":
                    mat[ri, ci] = float(len(vs))
                    has_any = True
                else:
                    nums = np.array(
                        [float(x) for x in vs if x is not None and math.isfinite(float(x))],
                        dtype=np.float64,
                    )
                    if len(nums) == 0:
                        continue
                    if stat == "median":
                        mat[ri, ci] = float(np.median(nums))
                    elif stat == "identity":
                        mat[ri, ci] = float(nums[0])
                    else:
                        mat[ri, ci] = float(np.mean(nums))
                    has_any = True
        if not has_any:
            raise ValueError("No non-missing values for heatmap")

        scheme = _heatmap_color_scheme(color_palette)
        chart = jg.heatmap(
            row_labels=y_levels,
            col_labels=x_levels,
            values=mat,
            value_label=v_title,
            x_label=x_title,
            y_label=y_title,
            annotate=display_value,
            value_format=".0f" if stat == "length" else ".2f",
            color_scheme=scheme,
            domain_mid=None,
            auto_text_color=True,
            font_size=fsize,
            width=w_px,
            height=h_px,
        )
        if display_value and scheme == "viridis":
            # Viridis runs dark purple (low) -> bright yellow (high), opposite of blues/greys.
            fin_vals = mat[np.isfinite(mat)]
            vmin = float(np.min(fin_vals)) if len(fin_vals) else 0.0
            vmax = float(np.max(fin_vals)) if len(fin_vals) else 1.0
            span = vmax - vmin if vmax > vmin else 1.0
            rows_v: list[dict[str, Any]] = []
            fmt_s = "{:.0f}" if stat == "length" else "{:.2f}"
            for ri, rk in enumerate(y_levels):
                for ci, ck in enumerate(x_levels):
                    vv = float(mat[ri, ci])
                    if not math.isfinite(vv):
                        continue
                    t = (vv - vmin) / span
                    rows_v.append(
                        {
                            "row": rk,
                            "col": ck,
                            "value": vv,
                            "plot_val": vv,
                            "text": fmt_s.format(vv),
                            "text_color": "#0f172a" if t >= 0.62 else "#ffffff",
                        }
                    )
            df_v = pl.DataFrame(rows_v)
            x_enc_v = alt.X("col:N", title=x_title, sort=x_levels)
            y_enc_v = alt.Y("row:N", title=y_title, sort=y_levels)
            tiles_v = (
                alt.Chart(df_v)
                .mark_rect()
                .encode(
                    x=x_enc_v,
                    y=y_enc_v,
                    color=alt.Color(
                        "plot_val:Q",
                        title=v_title,
                        scale=alt.Scale(scheme="viridis"),
                        legend=alt.Legend(title=v_title) if show_legend else None,
                    ),
                    tooltip=[
                        alt.Tooltip("row:N", title=y_title),
                        alt.Tooltip("col:N", title=x_title),
                        alt.Tooltip("value:Q", format=".0f" if stat == "length" else ".2f", title=v_title),
                    ],
                )
            )
            txt_v = (
                alt.Chart(df_v)
                .mark_text(baseline="middle", fontSize=fsize)
                .encode(
                    x=x_enc_v,
                    y=y_enc_v,
                    text="text:N",
                    color=alt.Color("text_color:N", scale=None, legend=None),
                )
            )
            return (
                alt.layer(tiles_v, txt_v)
                .resolve_scale(color="independent")
                .properties(width=w_px, height=h_px)
            )
        return chart

    # Discrete modal / identity heatmap
    rows: list[dict[str, Any]] = []
    for hk in x_levels:
        for vk in y_levels:
            vs = grouped.get((hk, vk))
            if not vs:
                continue
            clean = [str(x) for x in vs if x is not None]
            if not clean:
                continue
            if stat == "identity":
                agg = clean[0]
            else:
                cnts: dict[str, int] = {}
                for c in clean:
                    cnts[c] = cnts.get(c, 0) + 1
                max_c = max(cnts.values())
                tie_order = _order_unique(list(cnts.keys()), value_order)
                agg = next(lv for lv in tie_order if cnts[lv] == max_c)
            rows.append({"horizontal": hk, "vertical": vk, "value": agg, "label": str(agg)})

    if not rows:
        raise ValueError("No non-missing values for heatmap")

    df = pl.DataFrame(rows)
    val_sort = _order_unique([str(r["value"]) for r in rows], value_order)
    c_scale = _discrete_palette_scale(color_palette, val_sort)
    tiles = (
        alt.Chart(df)
        .mark_rect()
        .encode(
            x=alt.X("horizontal:N", title=x_title, sort=x_levels),
            y=alt.Y("vertical:N", title=y_title, sort=y_levels),
            color=alt.Color(
                "value:N",
                title=v_title,
                sort=val_sort,
                scale=c_scale,
                legend=alt.Legend(title=v_title) if show_legend else None,
            ),
            tooltip=[
                alt.Tooltip("horizontal:N", title=x_title),
                alt.Tooltip("vertical:N", title=y_title),
                alt.Tooltip("value:N", title=v_title),
            ],
        )
    )
    if display_value:
        txt = (
            alt.Chart(df)
            .mark_text(fontSize=fsize)
            .encode(
                x=alt.X("horizontal:N", sort=x_levels),
                y=alt.Y("vertical:N", sort=y_levels),
                text="label:N",
            )
        )
        return alt.layer(tiles, txt).properties(width=w_px, height=h_px)
    return tiles.properties(width=w_px, height=h_px)
