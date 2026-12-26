"""Regression tests for extreme-scale invariance and edge-case stability in jasp-descriptives."""

from __future__ import annotations

import math
import warnings
from pathlib import Path

import numpy as np
import polars as pl
import pytest

import jasp.testing as jt
import jasp_descriptives


def _make_extreme_df() -> pl.DataFrame:
    rng = np.random.default_rng(42)
    n = 60
    x = rng.normal(loc=1.5, scale=2.0, size=n)
    y = 0.7 * x + rng.normal(scale=1.0, size=n)
    pos = np.abs(x) + 0.5
    grp = ["A" if i % 2 == 0 else "B" for i in range(n)]
    return pl.DataFrame(
        {
            "t": list(range(1, n + 1)),
            "x_base": x.tolist(),
            "y_base": y.tolist(),
            "x_wide": (x * 1e99).tolist(),
            "y_wide": (y * 1e99).tolist(),
            "x_narrow": (x * 1e-100).tolist(),
            "y_narrow": (y * 1e-100).tolist(),
            "x_1e200": (x * 1e200).tolist(),
            "y_1e200": (y * 1e200).tolist(),
            "x_1e_200": (x * 1e-200).tolist(),
            "y_1e_200": (y * 1e-200).tolist(),
            "pos_1e200": (pos * 1e200).tolist(),
            "pos_1e_200": (pos * 1e-200).tolist(),
            "grp": grp,
            "const_col": [5.0] * n,
            "all_null": [None] * n,
            "inf_col": [float("inf") if i == 0 else float(v) for i, v in enumerate(x)],
        }
    )


def _table_by_stat(res: jt.RunResult) -> dict[str, float]:
    out: dict[str, float] = {}
    for row in res.table("descriptives_main").rows:
        out[str(row["stat"])] = row["c_0"]
    return out


def test_descriptives_extreme_scale_invariance_and_no_overflow(tmp_path: Path) -> None:
    df = _make_extreme_df()
    ds = jt.make_dataset(df, tmp_path / "desc_ext.manifest.json", column_types={"grp": "nominal"})
    fn = jasp_descriptives.MODULE.analyses["Descriptives"]

    opts_common = {
        "meanArithmetic": True,
        "sd": True,
        "variance": True,
        "skewness": True,
        "kurtosis": True,
        "shapiroWilkTest": True,
        "seMean": True,
        "meanCi": True,
        "sdCi": True,
        "varianceCi": True,
        "coefficientOfVariation": True,
    }
    base = _table_by_stat(jt.run(fn, ds, {"variables": ["x_base"], **opts_common}, record_stream=False))

    for col, scale in [
        ("x_wide", 1e99),
        ("x_narrow", 1e-100),
        ("x_1e200", 1e200),
        ("x_1e_200", 1e-200),
    ]:
        with warnings.catch_warnings(record=True) as wlist:
            warnings.simplefilter("always", RuntimeWarning)
            res = jt.run(fn, ds, {"variables": [col], **opts_common}, record_stream=False)
        mod_warns = [w for w in wlist if "jasp_descriptives" in (w.filename or "")]
        assert not mod_warns, f"Unexpected module warnings for {col}: {mod_warns}"
        jt.assert_valid_document(res.document)
        jt.assert_no_leaked_tokens(res.document, check_ids=True)

        stats_map = _table_by_stat(res)
        assert math.isclose(stats_map["Mean (arithmetic)"], base["Mean (arithmetic)"] * scale, rel_tol=1e-11)
        assert math.isclose(stats_map["Std. Deviation"], base["Std. Deviation"] * scale, rel_tol=1e-11)
        assert math.isclose(stats_map["Skewness"], base["Skewness"], rel_tol=1e-11)
        assert math.isclose(stats_map["Kurtosis"], base["Kurtosis"], rel_tol=1e-11)
        assert math.isclose(stats_map["Coefficient of variation"], base["Coefficient of variation"], rel_tol=1e-11)
        assert math.isclose(stats_map["Shapiro-Wilk"], base["Shapiro-Wilk"], rel_tol=1e-10)
        assert math.isclose(stats_map["95% CI Std. Dev. Upper"], base["95% CI Std. Dev. Upper"] * scale, rel_tol=1e-11)
        assert math.isclose(stats_map["95% CI Std. Dev. Lower"], base["95% CI Std. Dev. Lower"] * scale, rel_tol=1e-11)


def test_descriptives_corr_ts_raincloud_flexplot_plotbuilder_extreme(tmp_path: Path) -> None:
    df = _make_extreme_df()
    ds = jt.make_dataset(df, tmp_path / "desc_all.manifest.json", column_types={"grp": "nominal"})

    # Correlation table on 1e200 and 1e-200 matches base correlation
    desc_fn = jasp_descriptives.MODULE.analyses["Descriptives"]
    r_base = jt.run(desc_fn, ds, {"variables": ["x_base", "y_base"], "correlation": True}, record_stream=False)
    corr_base = float(r_base.table("assoc_correlation_0").rows[0]["v_1"])
    for pair in (["x_1e200", "y_1e200"], ["x_1e_200", "y_1e_200"]):
        r_ext = jt.run(desc_fn, ds, {"variables": pair, "correlation": True}, record_stream=False)
        jt.assert_valid_document(r_ext.document)
        assert math.isclose(float(r_ext.table("assoc_correlation_0").rows[0]["v_1"]), corr_base, rel_tol=1e-11)

    # Time series ACF/PACF + descriptives on 1e200 & 1e-200
    ts_fn = jasp_descriptives.MODULE.analyses["DescriptivesTimeSeries"]
    for col in ("x_1e200", "x_1e_200"):
        res_ts = jt.run(ts_fn, ds, {"dependent": col, "time": "t", "acf": True, "pacf": True, "lagPlot": True}, record_stream=False)
        jt.assert_valid_document(res_ts.document)

    # Raincloud, Flexplot, Plot Builder on extreme scales
    rc_fn = jasp_descriptives.MODULE.analyses["raincloudPlots"]
    fp_fn = jasp_descriptives.MODULE.analyses["flexplot"]
    pb_fn = jasp_descriptives.MODULE.analyses["jaspPlotBuilder"]
    for col in ("x_1e200", "x_1e_200"):
        jt.assert_valid_document(
            jt.run(rc_fn, ds, {"dependentVariables": [col], "primaryFactor": "grp", "table": True, "mean": True}, record_stream=False).document
        )
        jt.assert_valid_document(
            jt.run(fp_fn, ds, {"dependent": col, "variables": ["x_base"], "confidence": True, "type": "Regression"}, record_stream=False).document
        )
        jt.assert_valid_document(
            jt.run(
                pb_fn,
                ds,
                {
                    "PlotBuilderTab": [
                        {
                            "value": "P1",
                            "variableXPlotBuilder": "grp",
                            "variableYPlotBuilder": col,
                            "addBoxplot": True,
                            "addViolin": True,
                            "addPoints": True,
                        }
                    ]
                },
                record_stream=False,
            ).document
        )


def test_descriptives_edge_columns_no_crash(tmp_path: Path) -> None:
    df = _make_extreme_df()
    ds = jt.make_dataset(df, tmp_path / "desc_edge.manifest.json", column_types={"grp": "nominal"})
    fn = jasp_descriptives.MODULE.analyses["Descriptives"]
    for col in ("const_col", "all_null", "inf_col"):
        res = jt.run(fn, ds, {"variables": [col], "skewness": True, "kurtosis": True, "shapiroWilkTest": True}, record_stream=False)
        jt.assert_valid_document(res.document)
        jt.assert_no_leaked_tokens(res.document, check_ids=True)
