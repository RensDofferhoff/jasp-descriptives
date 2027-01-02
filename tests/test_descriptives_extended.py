"""Comprehensive 4-layer test suite for all 4 newly ported analyses in `jaspDescriptivesNeo`:
  - `raincloudPlots`
  - `DescriptivesTimeSeries`
  - `flexplot`
  - `jaspPlotBuilder`

Covers:
  - Layer 0: Strict module contract & QML control parity across all 5 analyses + `common/*.qml`.
  - Layer 1: Exact numerical & structural parity with Classic `jaspDescriptives` snapshots & math.
  - Layer 2: `LocalDiskCas` warm-cache reuse (including per-variable raincloud & per-tab Plot Builder CAS).
  - Layer 3: D11 `_end` Unicode/special-char encoding, integer `0`/`1` factors, non-alphabetical
             `pl.Enum` factor order preservation, QML `{value, types}` / `ComponentsList` 1-element
             list / `{$jaspFloat}` wire envelopes, and zero `jasp_zoom` emissions.
"""

from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import pytest

import jasp
from jasp.cache import LocalDiskCas
from jasp_descriptives import (
    MODULE,
    DescriptivesOptions,
    DescriptivesTimeSeriesOptions,
    FlexplotOptions,
    PlotBuilderOptions,
    RaincloudPlotsOptions,
    descriptives,
    descriptives_time_series,
    flexplot,
    jasp_plot_builder,
    raincloud_plots,
)
from jasp_descriptives.time_series import (
    complete_series,
    compute_acf_bartlett_bounds,
    compute_sample_acf,
    compute_sample_pacf,
    interpret_time_values,
)


# ── Helpers ──────────────────────────────────────────────────────────────────


def _nodes_by_type(doc: Any, node_type: str) -> list[dict[str, Any]]:
    raw = doc.model_dump()
    return [n for n in raw["nodes"] if n.get("type") == node_type]


def _assert_no_jasp_zoom(doc: Any) -> None:
    for p in _nodes_by_type(doc, "plot"):
        spec_json = json.dumps(p["spec"])
        assert "jasp_zoom" not in spec_json, f"Plot {p['id']} must never emit jasp_zoom"


def _make_grouped_dataset(n: int = 72, seed: int = 123) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    prim_enum = pl.Enum(["High", "Medium", "Low"])
    sec_enum = pl.Enum(["Post", "Pre"])
    prim = ["High"] * (n // 3) + ["Medium"] * (n // 3) + ["Low"] * (n - 2 * (n // 3))
    sec = (["Post", "Pre"] * (n // 2))[:n]
    base = np.array([15.0 if p == "High" else (10.0 if p == "Medium" else 6.0) for p in prim])
    shift = np.array([2.5 if s == "Post" else 0.0 for s in sec])
    y1 = base + shift + rng.normal(0.0, 1.8, size=n)
    y2 = 0.5 * y1 + rng.normal(3.0, 1.2, size=n)
    x_cont = rng.normal(0.0, 2.0, size=n)
    y_quad = 2.0 + 1.5 * x_cont - 0.6 * (x_cont**2) + rng.normal(0.0, 0.7, size=n)
    cov_cont = rng.uniform(10.0, 50.0, size=n)
    cov_cat = rng.choice(["North", "South"], size=n).tolist()
    subj_ids = [f"S{i % (n // 3):02d}" for i in range(n)]
    return pl.DataFrame(
        {
            "y1": y1.tolist(),
            "y2": y2.tolist(),
            "x_cont": x_cont.tolist(),
            "y_quad": y_quad.tolist(),
            "cov_cont": cov_cont.tolist(),
            "cov_cat": cov_cat,
            "prim": pl.Series("prim", prim, dtype=prim_enum),
            "sec": pl.Series("sec", sec, dtype=sec_enum),
            "obs_id": subj_ids,
            "bin_fac": [i % 2 for i in range(n)],
            "panel_a": rng.choice(["P1", "P2"], size=n).tolist(),
            "panel_b": rng.choice(["R1", "R2"], size=n).tolist(),
            "lbl": [f"pt{i}" if i < 6 else "" for i in range(n)],
        }
    )


def _classic_fixtures_dir() -> Path:
    return Path("/home/sp42/jasp-desktop/tmp/classic_refs/jaspDescriptives/tests/testthat")


# ── Layer 0: Module Contract & Full 5-Analysis QML Parity ────────────────────


def test_all_five_analyses_contract_and_common_qml_forms() -> None:
    warnings = jasp.testing.assert_valid_module(MODULE, check_qml_options=True)
    assert warnings == [], f"Unexpected QML/contract warnings: {warnings}"

    expected_analyses = {
        "Descriptives",
        "raincloudPlots",
        "DescriptivesTimeSeries",
        "flexplot",
        "jaspPlotBuilder",
    }
    assert set(MODULE.analyses.keys()) == expected_analyses

    discovered = jasp.discover_modules()
    assert "jaspDescriptivesNeo" in discovered
    assert set(discovered["jaspDescriptivesNeo"].analyses.keys()) == expected_analyses

    assert MODULE.ui_dir is not None
    qml_dir = Path(MODULE.ui_dir) / "qml"

    # Verify DescriptivesTimeSeries.qml & Flexplot.qml cleanly import "common" as COMMON
    assert 'import "common" as COMMON' in (qml_dir / "DescriptivesTimeSeries.qml").read_text(encoding="utf-8")
    assert 'import "common" as COMMON' in (qml_dir / "Flexplot.qml").read_text(encoding="utf-8")
    assert (qml_dir / "flexplot.qml").is_file()

    # Explicitly validate every QML control inside common/*.qml forms as well
    for rel_qml, opt_cls in (
        ("common/DescriptivesTimeSeriesForm.qml", DescriptivesTimeSeriesOptions),
        ("common/FlexplotForm.qml", FlexplotOptions),
    ):
        txt = (qml_dir / rel_qml).read_text(encoding="utf-8")
        avail = set(re.findall(r'AvailableVariablesList\s*\{[^{}]*?\bname\s*:\s*"([^"]+)"', txt, re.S))
        qml_names = set(jasp.testing._QML_CONTROL_NAME_RE.findall(txt)) - jasp.testing._QML_UI_ONLY_NAMES - avail
        accepted: set[str] = set()
        for fn, fi in opt_cls.model_fields.items():
            accepted.add(fn)
            if fi.alias:
                accepted.add(fi.alias)
        missing = sorted(n for n in qml_names if n not in accepted)
        assert missing == [], f"{rel_qml} missing controls in {opt_cls.__name__}: {missing}"


# ── Layer 1: raincloudPlots Parity & Customization ───────────────────────────


def test_raincloud_exact_parity_with_classic_penguins_snapshots() -> None:
    penguins_csv = _classic_fixtures_dir() / "palmerPenguins.csv"
    if not penguins_csv.is_file():
        pytest.skip("Classic palmerPenguins.csv fixture not present")

    df = pl.read_csv(penguins_csv, null_values=["NA", ""])

    # Snapshot 1: primaryFactor = island, table = TRUE, tableBoxStatistics = TRUE
    res1 = jasp.testing.run(
        raincloud_plots,
        df,
        {
            "dependentVariables": {"value": ["bill_length_mm"], "types": ["scale"]},
            "primaryFactor": {"value": "island", "types": ["nominal"]},
            "table": True,
            "tableBoxStatistics": True,
            "colorAnyway": False,
        },
        record_stream=False,
    )
    _assert_no_jasp_zoom(res1.document)
    tables1 = _nodes_by_type(res1.document, "table")
    assert len(tables1) == 1
    rows1 = {r["primaryFactor"]: r for r in tables1[0]["rows"]}
    # Exact golden values from _snaps/raincloudPlots/raincloud-plots.table.json
    assert rows1["Biscoe"]["n"] == 167
    assert rows1["Biscoe"]["ymin"] == pytest.approx(34.5, rel=1e-12)
    assert rows1["Biscoe"]["lower"] == pytest.approx(42.0, rel=1e-12)
    assert rows1["Biscoe"]["middle"] == pytest.approx(45.8, rel=1e-12)
    assert rows1["Biscoe"]["upper"] == pytest.approx(48.7, rel=1e-12)
    assert rows1["Biscoe"]["ymax"] == pytest.approx(55.9, rel=1e-12)
    assert rows1["Dream"]["n"] == 124
    assert rows1["Dream"]["lower"] == pytest.approx(39.15, rel=1e-12)
    assert rows1["Dream"]["middle"] == pytest.approx(44.65, rel=1e-12)
    assert rows1["Torgersen"]["n"] == 51
    assert rows1["Torgersen"]["middle"] == pytest.approx(38.9, rel=1e-12)
    assert "344" in tables1[0]["footnotes"][0]["text"]
    assert "excludes 2" in tables1[0]["footnotes"][0]["text"]

    # Snapshot 2: species x island, 99% CI, tableBoxStatistics = FALSE
    res2 = jasp.testing.run(
        raincloud_plots,
        df,
        {
            "dependentVariables": ["bill_length_mm"],
            "primaryFactor": "species",
            "secondaryFactor": "island",
            "mean": True,
            "meanInterval": True,
            "meanIntervalOption": "ci",
            "meanCiWidth": 99,  # test percent-style CIField normalization
            "table": True,
            "tableBoxStatistics": False,
        },
        record_stream=False,
    )
    _assert_no_jasp_zoom(res2.document)
    tbl2 = _nodes_by_type(res2.document, "table")[0]
    r2 = tbl2["rows"]
    # Exact golden values from _snaps/raincloudPlots/raincloud-plots-2.table.json
    by_pair = {}
    cur_p = ""
    for row in r2:
        if row["primaryFactor"]:
            cur_p = row["primaryFactor"]
        by_pair[(cur_p, row["secondaryFactor"])] = row
    assert by_pair[("Adelie", "Biscoe")]["n"] == 44
    assert by_pair[("Adelie", "Biscoe")]["mean"] == pytest.approx(38.975, rel=1e-12)
    assert by_pair[("Adelie", "Biscoe")]["lowerBound"] == pytest.approx(37.96699924287273, rel=1e-12)
    assert by_pair[("Adelie", "Biscoe")]["upperBound"] == pytest.approx(39.98300075712727, rel=1e-12)
    assert by_pair[("Gentoo", "Biscoe")]["n"] == 123
    assert by_pair[("Gentoo", "Biscoe")]["lowerBound"] == pytest.approx(46.77773683753935, rel=1e-12)
    assert by_pair[("Gentoo", "Biscoe")]["upperBound"] == pytest.approx(48.23201926002163, rel=1e-12)
    # Consecutive primaryFactor duplicates collapse to ""
    assert any(row["primaryFactor"] == "" for row in r2)


def test_raincloud_full_feature_matrix_horizontal_covariate_id_custom() -> None:
    df = _make_grouped_dataset(n=72)

    # 1. Horizontal + secondary factor + ID lines + within-subject SE + custom sides + custom limits
    res_h = jasp.testing.run(
        raincloud_plots,
        df,
        {
            "dependentVariables": ["y1", "y2"],
            "primaryFactor": "prim",
            "secondaryFactor": "sec",
            "observationId": "obs_id",
            "horizontal": True,
            "mean": True,
            "meanLines": True,
            "meanInterval": True,
            "meanIntervalOption": "se",
            "meanPosition": "onAxisTicks",
            "jitter": True,
            "customAxisLimits": True,
            "lowerAxisLimit": 2.0,
            "upperAxisLimit": 25.0,
            "customSides": True,
            "numberOfClouds": 6,
            "customizationTable": [
                {"name": "data 1", "values": ["L", "L", "R", "R", "L", "R"]},
                {"name": "data 2", "values": [0, 0, 0, 0, 0, 0]},
                {"name": "data 3", "values": [0, 0, 0, 0, 0, 0]},
                {"name": "data 4", "values": ["#00A9E6"] * 6},
            ],
            "table": True,
            "vioSmoothing": 65,  # raw PercentField integer
            "vioOpacity": 45,
        },
        record_stream=False,
    )
    _assert_no_jasp_zoom(res_h.document)
    plots = _nodes_by_type(res_h.document, "plot")
    tables = _nodes_by_type(res_h.document, "table")
    assert len(plots) == 2
    assert len(tables) == 2
    # Non-alphabetical Enum order preserved: High -> Medium -> Low (NOT alphabetical High -> Low -> Medium!)
    prim_order_in_tbl = [r["primaryFactor"] for r in tables[0]["rows"] if r["primaryFactor"]]
    assert prim_order_in_tbl == ["High", "Medium", "Low"]
    # Brushing metadata present
    assert plots[0].get("selectable") is True
    assert "jasp_select" in json.dumps(plots[0]["spec"])

    # 2. Continuous covariate + custom colors + custom mean intervals (no secondary factor)
    res_cov = jasp.testing.run(
        raincloud_plots,
        df,
        {
            "dependentVariables": ["y1"],
            "primaryFactor": "prim",
            "covariate": {"value": "cov_cont", "types": ["scale"]},
            "covariatePalette": "viridis",
            "customColors": True,
            "mean": True,
            "meanIntervalCustom": True,
            "numberOfClouds": 3,
            "customizationTable": [
                {"name": "data 1", "values": ["R", "R", "R"]},
                {"name": "data 2", "values": [12.0, 8.0, 4.0]},
                {"name": "data 3", "values": [18.0, 12.0, 8.0]},
                {"name": "data 4", "values": ["#8B93FF", "#5755FE", "#FF71CD"]},
            ],
            "table": True,
            "tableBoxStatistics": False,
        },
        record_stream=False,
    )
    _assert_no_jasp_zoom(res_cov.document)
    tbl_c = _nodes_by_type(res_cov.document, "table")[0]
    assert [r["lowerBound"] for r in tbl_c["rows"]] == [12.0, 8.0, 4.0]
    assert [r["upperBound"] for r in tbl_c["rows"]] == [18.0, 12.0, 8.0]

    # 3. Discrete covariate + unready state with ID but no primaryFactor
    res_dcov = jasp.testing.run(
        raincloud_plots,
        df,
        {
            "dependentVariables": ["y1"],
            "primaryFactor": "prim",
            "covariate": {"value": "cov_cat", "types": ["nominal"]},
            "covariatePalette": "colorblind3",
            "showLegend": True,
        },
        record_stream=False,
    )
    _assert_no_jasp_zoom(res_dcov.document)
    assert len(_nodes_by_type(res_dcov.document, "plot")) == 1

    res_unready = jasp.testing.run(
        raincloud_plots,
        df,
        {"dependentVariables": ["y1"], "observationId": "obs_id"},
        record_stream=False,
    )
    assert len(_nodes_by_type(res_unready.document, "callout")) >= 1


def test_tukey_boxplot_whiskers_never_invert_on_extreme_outliers() -> None:
    """Regression test matching R `ggplot2::StatBoxplot` (`range(c(stats[2:4], y[!outliers]))`).

    When every observation strictly above Q3 exceeds `Q3 + 1.5 * IQR` (or symmetrically every
    observation below Q1 falls under `Q1 - 1.5 * IQR`), the whisker must clamp to Q3 (or Q1)
    rather than inverting inside the IQR box (`ymax < Q3` or `ymin > Q1`).
    """
    from jasp_descriptives.raincloud_plots import _tukey_box_stats

    # 1. Direct `_tukey_box_stats` checks: upper outliers, lower outliers, constant, single-point
    upper_out = np.array([1.0, 2.0, 3.0, 100.0], dtype=np.float64)
    # R quantile(type=7): q1=1.75, med=2.5, q3=27.25, IQR=25.5, hi_fence=65.5 -> 100.0 is outlier,
    # max non-outlier is 3.0 < q3=27.25 -> ymax MUST clamp to q3=27.25.
    ymin, q1, med, q3, ymax = _tukey_box_stats(upper_out)
    assert (ymin, q1, med, q3, ymax) == pytest.approx((1.0, 1.75, 2.5, 27.25, 27.25), rel=1e-12)
    assert ymin <= q1 <= med <= q3 <= ymax

    upper_out_8 = np.array([10.0, 10.1, 10.2, 10.3, 10.4, 10.5, 100.0, 110.0], dtype=np.float64)
    ymin8, q18, med8, q38, ymax8 = _tukey_box_stats(upper_out_8)
    assert (ymin8, q18, med8, q38, ymax8) == pytest.approx((10.0, 10.175, 10.35, 32.875, 32.875), rel=1e-12)
    assert ymin8 <= q18 <= med8 <= q38 <= ymax8

    lower_out = np.array([-100.0, 1.0, 2.0, 3.0], dtype=np.float64)
    # R quantile(type=7): q1=-24.25, med=1.5, q3=2.25, IQR=26.5, lo_fence=-64.0 -> -100.0 is outlier,
    # min non-outlier is 1.0 > q1=-24.25 -> ymin MUST clamp to q1=-24.25.
    ymin_l, q1_l, med_l, q3_l, ymax_l = _tukey_box_stats(lower_out)
    assert (ymin_l, q1_l, med_l, q3_l, ymax_l) == pytest.approx((-24.25, -24.25, 1.5, 2.25, 3.0), rel=1e-12)
    assert ymin_l <= q1_l <= med_l <= q3_l <= ymax_l

    const_arr = np.array([5.0, 5.0, 5.0, 5.0], dtype=np.float64)
    assert _tukey_box_stats(const_arr) == pytest.approx((5.0, 5.0, 5.0, 5.0, 5.0), rel=1e-12)

    # 2. End-to-end `raincloud_plots` table & VL6 boxplot whisker rule parity
    df_rc = pl.DataFrame(
        {
            "y": upper_out.tolist() + lower_out.tolist(),
            "grp": pl.Series(
                "grp",
                ["UpperOut"] * len(upper_out) + ["LowerOut"] * len(lower_out),
                dtype=pl.Enum(["UpperOut", "LowerOut"]),
            ),
        }
    )
    res_rc = jasp.testing.run(
        raincloud_plots,
        df_rc,
        {
            "dependentVariables": ["y"],
            "primaryFactor": "grp",
            "table": True,
            "tableBoxStatistics": True,
            "meanInterval": False,
        },
        record_stream=False,
    )
    tbl = _nodes_by_type(res_rc.document, "table")[0]
    rows = {r["primaryFactor"]: r for r in tbl["rows"]}
    assert rows["UpperOut"]["ymin"] == pytest.approx(1.0, rel=1e-12)
    assert rows["UpperOut"]["upper"] == pytest.approx(27.25, rel=1e-12)
    assert rows["UpperOut"]["ymax"] == pytest.approx(27.25, rel=1e-12)
    assert rows["LowerOut"]["ymin"] == pytest.approx(-24.25, rel=1e-12)
    assert rows["LowerOut"]["lower"] == pytest.approx(-24.25, rel=1e-12)
    assert rows["LowerOut"]["ymax"] == pytest.approx(3.0, rel=1e-12)

    # Every whisker rule segment in the VL6 spec must satisfy v_lo <= v_hi (no inverted stems)
    rc_spec = _nodes_by_type(res_rc.document, "plot")[0]["spec"]
    rc_whisker_rows = [
        row
        for ds in rc_spec.get("datasets", {}).values()
        if isinstance(ds, list) and ds and isinstance(ds[0], dict) and "v_lo" in ds[0] and "v_hi" in ds[0]
        for row in ds
    ]
    assert len(rc_whisker_rows) == 4
    for wr in rc_whisker_rows:
        assert wr["v_lo"] <= wr["v_hi"], f"Inverted raincloud whisker stem: {wr}"

    # 3. End-to-end `jasp_plot_builder` boxplot whisker clamping (coef=1.5 AND coef=0.0 empty inliers)
    res_pb = jasp.testing.run(
        jasp_plot_builder,
        df_rc,
        {
            "PlotBuilderTab": [
                {
                    "value": "BoxOutliers",
                    "variableXPlotBuilder": "grp",
                    "variableYPlotBuilder": "y",
                    "addBoxplot": True,
                    "outlierBoxplotPlotBuilder": True,
                    "outlierCoefBoxplotPlotBuilder": 1.5,
                }
            ]
        },
        record_stream=False,
    )
    pb_spec = _nodes_by_type(res_pb.document, "plot")[0]["spec"]
    pb_box_rows = [
        row
        for ds in pb_spec.get("datasets", {}).values()
        if isinstance(ds, list) and ds and isinstance(ds[0], dict) and {"w_lo", "q1", "med", "q3", "w_hi"} <= set(ds[0])
        for row in ds
    ]
    assert len(pb_box_rows) == 2
    by_cx = {round(r["cx"]): r for r in pb_box_rows}
    # cx=0 -> UpperOut, cx=1 -> LowerOut
    assert by_cx[0]["w_lo"] == pytest.approx(1.0, rel=1e-12)
    assert by_cx[0]["q3"] == pytest.approx(27.25, rel=1e-12)
    assert by_cx[0]["w_hi"] == pytest.approx(27.25, rel=1e-12)
    assert by_cx[1]["w_lo"] == pytest.approx(-24.25, rel=1e-12)
    assert by_cx[1]["q1"] == pytest.approx(-24.25, rel=1e-12)
    assert by_cx[1]["w_hi"] == pytest.approx(3.0, rel=1e-12)
    for r in pb_box_rows:
        assert r["w_lo"] <= r["q1"] <= r["med"] <= r["q3"] <= r["w_hi"]

    pb_whisker_rows = [
        row
        for ds in pb_spec.get("datasets", {}).values()
        if isinstance(ds, list) and ds and isinstance(ds[0], dict) and {"v0", "v1"} <= set(ds[0])
        for row in ds
    ]
    assert len(pb_whisker_rows) == 4
    for wr in pb_whisker_rows:
        assert wr["v0"] <= wr["v1"], f"Inverted PlotBuilder whisker stem: {wr}"

    # When coef=0.0 and no observation lies inside [q1, q3], fallback MUST be q1/q3 (NOT vals.min/max!)
    df_two = pl.DataFrame({"y": [-100.0, 100.0], "grp": ["G", "G"]})
    res_pb0 = jasp.testing.run(
        jasp_plot_builder,
        df_two,
        {
            "PlotBuilderTab": [
                {
                    "value": "BoxZeroCoef",
                    "variableXPlotBuilder": "grp",
                    "variableYPlotBuilder": "y",
                    "addBoxplot": True,
                    "outlierBoxplotPlotBuilder": True,
                    "outlierCoefBoxplotPlotBuilder": 0.0,
                }
            ]
        },
        record_stream=False,
    )
    pb0_spec = _nodes_by_type(res_pb0.document, "plot")[0]["spec"]
    pb0_box_rows = [
        row
        for ds in pb0_spec.get("datasets", {}).values()
        if isinstance(ds, list) and ds and isinstance(ds[0], dict) and {"w_lo", "q1", "med", "q3", "w_hi"} <= set(ds[0])
        for row in ds
    ]
    assert len(pb0_box_rows) == 1
    assert pb0_box_rows[0]["w_lo"] == pytest.approx(-50.0, rel=1e-12)
    assert pb0_box_rows[0]["q1"] == pytest.approx(-50.0, rel=1e-12)
    assert pb0_box_rows[0]["q3"] == pytest.approx(50.0, rel=1e-12)
    assert pb0_box_rows[0]["w_hi"] == pytest.approx(50.0, rel=1e-12)


# ── Layer 1: DescriptivesTimeSeries Exact Parity & Edge Cases ────────────────


def test_time_series_exact_parity_with_classic_visits_and_acf_pacf_math() -> None:
    visits_csv = _classic_fixtures_dir() / "JASP Webpage Visits.csv"
    if visits_csv.is_file():
        df_vis = pl.read_csv(visits_csv)
        res = jasp.testing.run(
            descriptives_time_series,
            df_vis,
            {
                "dependent": "visits",
                "time": "date",
                "timeSeriesPlot": True,
                "timeSeriesPlotType": "both",
                "timeSeriesPlotDistribution": "density",
                "lagPlot": True,
                "lagPlotLag": 1,
                "lagPlotRegressionType": "smooth",
                "acf": True,
                "acfCiType": "movingAverage",
                "acfZeroLag": True,
                "pacf": True,
            },
            record_stream=False,
        )
        _assert_no_jasp_zoom(res.document)
        tbl = res.table("ts_descriptives")
        vals = {r["stat"]: r["val"] for r in tbl.rows}
        # Exact golden values from _snaps/DescriptivesTimeSeries/descriptive-statistics.table.json
        assert vals["Valid"] == 277
        assert vals["Missing"] == 0
        assert vals["Mean"] == pytest.approx(1839.7400722021662, rel=1e-12)
        assert vals["Std. Deviation"] == pytest.approx(734.3073076361292, rel=1e-12)
        assert vals["Variance"] == pytest.approx(539207.2220478208, rel=1e-12)
        assert vals["Range"] == pytest.approx(4242.0, rel=1e-12)
        assert vals["Minimum"] == pytest.approx(214.0, rel=1e-12)
        assert vals["Maximum"] == pytest.approx(4456.0, rel=1e-12)
        assert vals["Start"] == pytest.approx(214.0, rel=1e-12)
        assert vals["End"] == pytest.approx(3594.0, rel=1e-12)
        assert vals["Lag 1 Autocorrelation"] == pytest.approx(0.7563569227948391, rel=1e-12)
        assert len(_nodes_by_type(res.document, "plot")) == 4

    # Exact ACF / PACF & Bartlett MA(k-1) mathematical verification on Classic's acfBandY
    y = np.array([2, 7, 3, 6, 4, 5, 8, 9, 11, 10, 15, 14, 17, 16, 13, 12], dtype=np.float64)
    lags, r = compute_sample_acf(y, 5)
    assert lags.tolist() == [0, 1, 2, 3, 4, 5]
    assert r[0] == 1.0
    # Verify exact R stats::acf definition: sum((y_t - mu)(y_{t+k} - mu)) / sum((y_t - mu)^2)
    d = y - y.mean()
    expected_r1 = float(np.dot(d[:-1], d[1:]) / np.dot(d, d))
    expected_r2 = float(np.dot(d[:-2], d[2:]) / np.dot(d, d))
    assert r[1] == pytest.approx(expected_r1, rel=1e-14)
    assert r[2] == pytest.approx(expected_r2, rel=1e-14)

    # Exact Yule-Walker / Durbin-Levinson PACF check:
    # pacf[1] == r1; pacf[2] == (r2 - r1^2) / (1 - r1^2)
    p_lags, pacf = compute_sample_pacf(y, 5)
    assert p_lags.tolist() == [1, 2, 3, 4, 5]
    assert pacf[0] == pytest.approx(expected_r1, rel=1e-14)
    assert pacf[1] == pytest.approx((expected_r2 - expected_r1**2) / (1.0 - expected_r1**2), rel=1e-14)

    # Bartlett MA(k-1) confidence bounds: lag 1 equals white noise, lag 2 includes 2*r1^2
    bounds = compute_acf_bartlett_bounds(r[1:4], len(y), ci_level=0.95)
    from scipy.stats import norm
    z95 = float(norm.ppf(0.975))
    assert bounds[0] == pytest.approx(z95 / math.sqrt(len(y)), rel=1e-14)
    assert bounds[1] == pytest.approx(z95 * math.sqrt((1.0 + 2.0 * r[1] ** 2) / len(y)), rel=1e-14)
    assert bounds[2] == pytest.approx(z95 * math.sqrt((1.0 + 2.0 * (r[1] ** 2 + r[2] ** 2)) / len(y)), rel=1e-14)

    # Complete series missing value policies: listwise vs longest
    y_miss = np.array([2.0, 8.0, np.nan, 1.0, 3.0, 5.0, 7.0, np.nan, 6.0, 3.0])
    c_lw = complete_series(y_miss, "listwise")
    assert len(c_lw["y"]) == 8
    assert "8 of 10 observations retained" in (c_lw["note"] or "")
    c_lg = complete_series(y_miss, "longest")
    assert c_lg["y"].tolist() == [1.0, 3.0, 5.0, 7.0]
    assert "steps 4 to 7" in (c_lg["note"] or "")
    assert "infinite" in (complete_series(np.array([1.0, np.inf, 2.0]))["error"] or "")
    assert "no variation" in (complete_series(np.array([5.0, 5.0, 5.0]))["error"] or "")


def test_time_series_strict_time_interpretation_filtering_and_histogram_marginal() -> None:
    # Strict date & ambiguity interpretation unit checks (mirroring test-time-preparation.R)
    assert interpret_time_values(["2020-01-10", "2020-01-13"])["date_conventions"] == ["ymd"]
    assert interpret_time_values(["10/01/2020", "13/01/2020"])["date_conventions"] == ["dmy"]
    assert interpret_time_values(["01/10/2020", "01/13/2020"])["date_conventions"] == ["mdy"]
    assert interpret_time_values(["01/02/2020", "02/03/2020"])["status"] == "ambiguous"
    assert interpret_time_values(["15/1/2020", "1/15/2020"])["reason"] == "inconsistent"
    assert interpret_time_values(["2001.1", "2001.10"])["reason"] == "yearMonth"
    assert interpret_time_values(["2020-02-30", "2020-01-01"])["status"] == "invalid"

    # End-to-end date filtering (full UTC day End) + non-transposed table + histogram marginal + maxLag=1
    df = pl.DataFrame(
        {
            "t_date": [
                "2020-01-05",
                "2020-01-01",
                "2020-01-02",
                "2020-01-03",
                "2020-01-04",
                "2020-01-06",
            ],
            "val": [50.0, 10.0, 20.0, 35.0, 40.0, 65.0],
        }
    )
    res = jasp.testing.run(
        descriptives_time_series,
        df,
        {
            "dependent": "val",
            "time": "t_date",
            "descriptivesTableTransposed": True,
            "filter": True,
            "filterBy": "date",
            "dateStart": "2020-01-02",
            "dateEnd": "2020-01-05",
            "timeSeriesPlot": True,
            "timeSeriesPlotType": "line",
            "timeSeriesPlotDistribution": "histogram",
            "lagPlot": True,
            "lagPlotLag": 1,
            "lagPlotRegressionType": "linear",
            "acf": True,
            "acfMaxLag": 1,
            "acfCiType": "movingAverage",
            "pacf": True,
            "pacfMaxLag": 1,
        },
        record_stream=False,
    )
    _assert_no_jasp_zoom(res.document)
    tbl = res.table("ts_descriptives")
    assert tbl.rows[0]["valid"] == 4
    assert tbl.rows[0]["start"] == pytest.approx(20.0)
    assert tbl.rows[0]["end"] == pytest.approx(50.0)
    assert len(_nodes_by_type(res.document, "plot")) == 4

    # Invalid filter range emits clean error callout
    res_err = jasp.testing.run(
        descriptives_time_series,
        df,
        {
            "dependent": "val",
            "time": "t_date",
            "filter": True,
            "filterBy": "time",  # mismatch: date column filtered by numeric time
        },
        record_stream=False,
    )
    assert any("Choose Date" in c["content"] for c in _nodes_by_type(res_err.document, "callout"))


# ── Layer 1: flexplot Auto-Dispatch, Smoothers, Panels & Ghost Lines ─────────


def test_flexplot_all_dispatch_modes_smoothers_and_ghost_lines() -> None:
    df = _make_grouped_dataset(n=72)

    # 1. Univariate continuous (histogram) and univariate categorical (bar)
    r_uni_c = jasp.testing.run(flexplot, df, {"dependent": "y1"}, record_stream=False)
    r_uni_cat = jasp.testing.run(flexplot, df, {"dependent": "prim"}, record_stream=False)
    _assert_no_jasp_zoom(r_uni_c.document)
    _assert_no_jasp_zoom(r_uni_cat.document)
    assert len(_nodes_by_type(r_uni_c.document, "plot")) == 1
    assert len(_nodes_by_type(r_uni_cat.document, "plot")) == 1

    # 2. 1 categorical predictor + 2nd categorical predictor across all 3 interval modes
    for iv_mode in ("Quartiles", "Standard errors", "Standard deviations"):
        r_cat = jasp.testing.run(
            flexplot,
            df,
            {
                "dependent": "y1",
                "variables": ["prim", "sec"],
                "intervals": iv_mode,
                "jitx": 0.2,
                "jity": 0.05,
                "palette": "Nature",
            },
            record_stream=False,
        )
        _assert_no_jasp_zoom(r_cat.document)
        p = r_cat.plot("flexplot_main")
        assert p.selectable is True
        # Non-alphabetical Enum order preserved in labelExpr
        spec_txt = json.dumps(p.spec)
        assert '"High"' in spec_txt and '"Medium"' in spec_txt and '"Low"' in spec_txt

    # 3. Continuous predictor across all 5 fitted line types + confidence bands + custom labels
    for ftype in ("Loess", "Regression", "Quadratic", "Cubic", "None"):
        r_fit = jasp.testing.run(
            flexplot,
            df,
            {
                "dependent": "y_quad",
                "variables": ["x_cont"],
                "type": ftype,
                "confidence": True,
                "nameX": "Predictor X",
                "nameY": "Outcome Y",
                "palette": "AAAS",
            },
            record_stream=False,
        )
        _assert_no_jasp_zoom(r_fit.document)
        spec_txt = json.dumps(r_fit.plot("flexplot_main").spec)
        assert "Predictor X" in spec_txt and "Outcome Y" in spec_txt

    # 4. 2 continuous predictors (2nd binned into tertiles) + 2 paneled variables + ghost lines + bw grayscale
    r_pan = jasp.testing.run(
        flexplot,
        df,
        {
            "dependent": "y_quad",
            "variables": ["x_cont", "cov_cont"],
            "paneledVars": ["panel_a", "panel_b"],
            "type": "Quadratic",
            "confidence": True,
            "ghost": True,
            "bw": True,
            "nameCols": "Col Panel",
            "nameRows": "Row Panel",
            "nameLegend": "Binned Cov",
        },
        record_stream=False,
    )
    _assert_no_jasp_zoom(r_pan.document)
    p_spec = r_pan.plot("flexplot_main").spec
    assert "vconcat" in p_spec
    assert "Col Panel" in json.dumps(p_spec) and "Row Panel" in json.dumps(p_spec)

    # 5. Categorical DV association plot + paneled univariate
    r_assoc = jasp.testing.run(
        flexplot,
        df,
        {"dependent": "sec", "variables": ["prim"], "paneledVars": ["panel_a"]},
        record_stream=False,
    )
    _assert_no_jasp_zoom(r_assoc.document)
    assert len(_nodes_by_type(r_assoc.document, "plot")) == 1


# ── Layer 1: jaspPlotBuilder Multi-Tab, Geometries, RM & Combined Grid ───────


def test_plot_builder_multi_tab_geometries_rm_and_combined_grid() -> None:
    df = _make_grouped_dataset(n=72)

    # Multi-tab run exercising:
    # - Tab 1: Boxplot + Violin + Jittered Points + Mean bar/dot/value + CI95 errorbar + P-value bracket + annotation
    # - Tab 2: Scatter + Stat Ellipse (norm) + Curve Fit (loess + SE) + Reference & Identity lines + size/shape/labels
    # - Tab 3: Histogram + Density overlay (count)
    # - Tab 4: Categorical stacked proportions (relative) + flipPlot
    # - Tab 5: Repeated Measures wide-to-long + RM connecting lines + Mean line + SEM ribbon
    # - Combined Plot Grid arranging tabs in column + full-row layout with shared legend & ComponentsList 1-element lists!
    res = jasp.testing.run(
        jasp_plot_builder,
        df,
        {
            "PlotBuilderTab": [
                {
                    "value": ["Plot 1"],  # Qt QML ComponentsList/TabView 1-element list quirk
                    "variableXPlotBuilder": {"value": "prim", "types": "nominal"},
                    "variableYPlotBuilder": {"value": "y1", "types": "scale"},
                    "variableColorPlotBuilder": {"value": "sec", "types": "nominal"},
                    "colorByGroup": "grouping",
                    "colorsAll": "colors_discrete_okabeito",
                    "addBoxplot": True,
                    "outlierBoxplotPlotBuilder": True,
                    "addViolin": True,
                    "addDataPoint": True,
                    "emptyCircles": True,
                    "whiteBorder": True,
                    "addMeanDot": True,
                    "addMeanValue": True,
                    "addCI95ErrorBar": True,
                    "layerOrder": "violin, boxplot, point, ci95_errorbar, mean_dot, mean_value",
                    "titlePlotBuilder": "Grouped Distribution",
                    "pairwiseComparisons": [
                        {"group1": ["High"], "group2": ["Low"], "pAdj": ["***"], "tipLengthPValue": [0.03], "bracketSizePValue": [0.3]}
                    ],
                    "yPositionPValue": 22.0,
                    "annotationPlotBuilder": [
                        {"annotationText": ["Peak"], "annotationX": [1], "annotationY": [20], "annotationSize": [4.5], "colorText": ["black"]}
                    ],
                    "annotationLineList": [
                        {"xAnnotation": [1], "xendAnnotation": [2], "yAnnotation": [19], "yendAnnotation": [19], "textAnnotationline": ["diff"], "colorAnnotationLine": ["black"]}
                    ],
                },
                {
                    "value": "Plot 2",
                    "variableXPlotBuilder": {"value": "x_cont", "types": "scale"},
                    "variableYPlotBuilder": {"value": "y_quad", "types": "scale"},
                    "variableColorPlotBuilder": {"value": "sec", "types": "nominal"},
                    "colorByGroup": "grouping",
                    "addDataPoint": True,
                    "sizeByVariable": True,
                    "sizeVariablePlotBuilder": "cov_cont",
                    "shapebyVariable": True,
                    "pointShapeVariable": "cov_cat",
                    "labelVariablePlotBuilder": "lbl",
                    "addStatEllipse": True,
                    "ellipseType": "norm",
                    "addCurveFitPlotBuilder": True,
                    "curvaFitMethod": "loess",
                    "seCurveFit": True,
                    "addReferenceLinePlotBuilder": True,
                    "xReferenceLine": "0",
                    "yReferenceLine": "c(0, 2)",
                    "addIdentityLinePlotBuilder": True,
                },
                {
                    "value": "Plot 3",
                    "variableXPlotBuilder": {"value": "y1", "types": "scale"},
                    "variableColorPlotBuilder": {"value": "sec", "types": "nominal"},
                    "colorByGroup": "grouping",
                    "addHistogram": True,
                    "binsPlotBuilder": 15,
                    "blackHistogramOutline": True,
                    "addDensity": True,
                    "densityOverlayMode": "count",
                },
                {
                    "value": "Plot 4",
                    "variableXPlotBuilder": {"value": "prim", "types": "nominal"},
                    "variableColorPlotBuilder": {"value": "sec", "types": "nominal"},
                    "colorByGroup": "grouping",
                    "addBarStack": True,
                    "propMode": "relative",
                    "flipPlot": True,
                    "xAxisLabelRenamer": [{"originalXLabel": ["High"], "newXLabel": ["Top"]}],
                },
                {
                    "value": "Plot 5",
                    "isRM": "RM",
                    "repeatedMeasuresFactors": [{"name": "Time", "levels": ["T1", "T2"]}],
                    "repeatedMeasuresCells": ["y1", "y2"],
                    "betweenSubjectFactors": ["sec"],
                    "xVarRM": "Time",
                    "groupVarRM": "sec",
                    "colorByGroup": "grouping",
                    "addDataPoint": True,
                    "connectRMPlotBuilder": True,
                    "addMeanLine": True,
                    "addSemRibbon": True,
                },
            ],
            "rowSpecifications": [
                {"plotIDs": ["Plot 1"], "labelsColumn": ["A"], "value": ["#"]},
                {"plotIDs": ["Plot 2"], "labelsColumn": ["B"], "value": ["#"]},
            ],
            "fullRowSpecifications": [
                {"plotIDsFullRow": ["Plot 3, Plot 4, Plot 5"], "labelsFullRow": ["C, D, E"], "value": ["#"]},
            ],
            "getCommonLegend": True,
            "layoutWidth": 900,
            "layoutHeight": 650,
        },
        record_stream=False,
    )
    _assert_no_jasp_zoom(res.document)
    plots = {p["id"]: p for p in _nodes_by_type(res.document, "plot")}
    # 5 individual tab plots + 1 Combined Plot Grid = 6 plots
    assert len(plots) == 6
    assert "plot_builder_grid" in plots
    # Available Plot IDs callout emitted
    callouts = _nodes_by_type(res.document, "callout")
    assert any("Plot 1, Plot 2, Plot 3, Plot 4, Plot 5" in c["content"] for c in callouts)
    # Combined grid must have NO duplicate selection params
    grid_json = json.dumps(plots["plot_builder_grid"]["spec"])
    assert "jasp_select" not in grid_json


def test_plot_builder_split_and_grid_faceting_and_sum_median_geoms() -> None:
    df = _make_grouped_dataset(n=72)
    res = jasp.testing.run(
        jasp_plot_builder,
        df,
        {
            "PlotBuilderTab": [
                {
                    "value": "SplitPlot",
                    "variableXPlotBuilder": "prim",
                    "variableYPlotBuilder": "y1",
                    "columnsvariableSplitPlotBuilder": "panel_a",
                    "rowsvariableSplitPlotBuilder": "panel_b",
                    "addMedianBar": True,
                    "addMedianDash": True,
                    "addMedianLine": True,
                    "addMedianDot": True,
                    "addMedianValue": True,
                    "addSDErrorBar": True,
                    "addRangeErrorBar": True,
                    "enableSort": True,
                    "sortXLabelsOrder": "Decreasing",
                    "aggregationFun": "median",
                },
                {
                    "value": "GridPlot",
                    "variableXPlotBuilder": "prim",
                    "variableYPlotBuilder": "y2",
                    "gridVariablePlotBuilder": "sec",
                    "ncolFacetWrap": 2,
                    "addSumBar": True,
                    "addSumDot": True,
                    "addSumValue": True,
                },
            ]
        },
        record_stream=False,
    )
    _assert_no_jasp_zoom(res.document)
    assert len(_nodes_by_type(res.document, "plot")) == 2


# ── Layer 2: LocalDiskCas Warm-Cache Reuse Across All 4 New Analyses ─────────


def test_cas_cache_reuse_all_four_new_analyses(tmp_path: Path) -> None:
    df = _make_grouped_dataset(n=60)
    cache = LocalDiskCas(tmp_path / "cas")

    # 1. raincloudPlots: per-variable CAS reuse when adding a 2nd dependent variable
    rc1 = jasp.testing.run(
        raincloud_plots,
        df,
        {"dependentVariables": ["y1"], "primaryFactor": "prim", "table": True},
        cache=cache,
        cas_threshold_ms=0.0,
        record_stream=False,
    )
    assert rc1.stats.misses_persisted >= 2  # plot step + stats step
    rc2 = jasp.testing.run(
        raincloud_plots,
        df,
        {"dependentVariables": ["y1", "y2"], "primaryFactor": "prim", "table": True},
        cache=cache,
        cas_threshold_ms=0.0,
        record_stream=False,
    )
    assert rc2.stats.hits >= 2  # y1 plot + y1 stats BOTH hit CAS!

    # 2. DescriptivesTimeSeries: toggling ACF/PACF hits CAS on prepare + stats + timeSeriesPlot
    ts1 = jasp.testing.run(
        descriptives_time_series,
        df,
        {"dependent": "y1", "timeSeriesPlot": True},
        cache=cache,
        cas_threshold_ms=0.0,
        record_stream=False,
    )
    assert ts1.stats.misses_persisted >= 3
    ts2 = jasp.testing.run(
        descriptives_time_series,
        df,
        {"dependent": "y1", "timeSeriesPlot": True, "acf": True, "pacf": True},
        cache=cache,
        cas_threshold_ms=0.0,
        record_stream=False,
    )
    assert ts2.stats.hits >= 3

    # 3. flexplot: warm re-run hits CAS
    fp1 = jasp.testing.run(
        flexplot,
        df,
        {"dependent": "y_quad", "variables": ["x_cont", "sec"], "type": "Loess", "confidence": True},
        cache=cache,
        cas_threshold_ms=0.0,
        record_stream=False,
    )
    assert fp1.stats.misses_persisted >= 1
    fp2 = jasp.testing.run(
        flexplot,
        df,
        {"dependent": "y_quad", "variables": ["x_cont", "sec"], "type": "Loess", "confidence": True},
        cache=cache,
        cas_threshold_ms=0.0,
        record_stream=False,
    )
    assert fp2.stats.hits >= 1

    # 4. jaspPlotBuilder CRITICAL CAS INVARIANT:
    #    Editing Tab 2 hits CAS for Tab 1; reordering & renaming tab labels hits CAS for ALL tabs!
    tab_a = {"value": "Plot 1", "variableXPlotBuilder": "prim", "variableYPlotBuilder": "y1", "addBoxplot": True}
    tab_b = {"value": "Plot 2", "variableXPlotBuilder": "x_cont", "variableYPlotBuilder": "y2", "addDataPoint": True}
    pb1 = jasp.testing.run(
        jasp_plot_builder,
        df,
        {"PlotBuilderTab": [tab_a, tab_b]},
        cache=cache,
        cas_threshold_ms=0.0,
        record_stream=False,
    )
    assert pb1.stats.misses_persisted == 2

    # Edit Tab 2 -> Tab 1 MUST hit CAS!
    tab_b_edited = {**tab_b, "addCurveFitPlotBuilder": True}
    pb2 = jasp.testing.run(
        jasp_plot_builder,
        df,
        {"PlotBuilderTab": [tab_a, tab_b_edited]},
        cache=cache,
        cas_threshold_ms=0.0,
        record_stream=False,
    )
    assert pb2.stats.hits == 1
    assert pb2.stats.misses_persisted == 1

    # Reorder tabs AND rename UI-only `value` labels -> BOTH tabs MUST hit CAS (0 misses)!
    pb3 = jasp.testing.run(
        jasp_plot_builder,
        df,
        {
            "PlotBuilderTab": [
                {**tab_b_edited, "value": "Renamed Second"},
                {**tab_a, "value": "Renamed First"},
            ]
        },
        cache=cache,
        cas_threshold_ms=0.0,
        record_stream=False,
    )
    assert pb3.stats.hits == 2
    assert pb3.stats.misses_persisted == 0


# ── Layer 3: D11 `_end` Unicode Encoding, Numeric Factors & QML Envelopes ────


def test_d11_encoded_unicode_numeric_factors_and_jasp_float_envelopes(tmp_path: Path) -> None:
    rng = np.random.default_rng(77)
    n = 36
    raw_df = pl.DataFrame(
        {
            "Score (A+B)": rng.normal(10.0, 2.0, size=n).tolist(),
            "국어 점수": rng.normal(50.0, 5.0, size=n).tolist(),
            "contBinom": [i % 2 for i in range(n)],
            "Group #1": pl.Series(
                "Group #1",
                (["High"] * 12) + (["Medium"] * 12) + (["Low"] * 12),
                dtype=pl.Enum(["High", "Medium", "Low"]),
            ),
            "Time (Date)": [f"2024-01-{i + 1:02d}" for i in range(n)],
        }
    )

    # 1. raincloudPlots encoded=True with integer 0/1 factor + Unicode DV + {$jaspFloat}
    r_rc = jasp.testing.run(
        raincloud_plots,
        raw_df,
        {
            "dependentVariables": {"value": ["Score (A+B)", "국어 점수"], "types": ["scale", "scale"]},
            "primaryFactor": {"value": "Group #1", "types": ["nominal"]},
            "secondaryFactor": {"value": "contBinom", "types": ["nominal"]},
            "table": True,
            "mean": True,
            "meanInterval": True,
            "lowerAxisLimit": {"$jaspFloat": "-Inf"},
        },
        encoded=True,
        record_stream=False,
    )
    jasp.testing.assert_no_leaked_tokens(r_rc.document, check_ids=True)
    _assert_no_jasp_zoom(r_rc.document)

    # 2. DescriptivesTimeSeries encoded=True with Unicode column & Date Time
    r_ts = jasp.testing.run(
        descriptives_time_series,
        raw_df,
        {
            "dependent": {"value": "국어 점수", "types": ["scale"]},
            "time": {"value": "Time (Date)", "types": ["nominal"]},
            "timeSeriesPlot": True,
            "lagPlot": True,
            "acf": True,
            "pacf": True,
        },
        encoded=True,
        record_stream=False,
    )
    jasp.testing.assert_no_leaked_tokens(r_ts.document, check_ids=True)
    _assert_no_jasp_zoom(r_ts.document)

    # 3. flexplot encoded=True with Unicode DV + integer 0/1 nominal factor + non-alpha Enum panel
    r_fp = jasp.testing.run(
        flexplot,
        raw_df,
        {
            "dependent": {"value": "Score (A+B)", "types": ["scale"]},
            "variables": {"value": ["국어 점수", "contBinom"], "types": ["scale", "nominal"]},
            "paneledVars": {"value": ["Group #1"], "types": ["nominal"]},
            "type": "Regression",
            "confidence": True,
            "ghost": True,
        },
        encoded=True,
        record_stream=False,
    )
    jasp.testing.assert_no_leaked_tokens(r_fp.document, check_ids=True)
    _assert_no_jasp_zoom(r_fp.document)

    # 4. jaspPlotBuilder encoded=True with Unicode columns + 1-element list wire quirks + {$jaspFloat}
    r_pb = jasp.testing.run(
        jasp_plot_builder,
        raw_df,
        {
            "PlotBuilderTab": [
                {
                    "value": ["Tab 1"],
                    "variableXPlotBuilder": {"value": ["Group #1"], "types": ["nominal"]},
                    "variableYPlotBuilder": {"value": ["Score (A+B)"], "types": ["scale"]},
                    "variableColorPlotBuilder": {"value": ["contBinom"], "types": ["nominal"]},
                    "colorByGroup": "grouping",
                    "addBoxplot": True,
                    "addDataPoint": True,
                    "limitFromY": {"$jaspFloat": "NaN"},
                }
            ]
        },
        encoded=True,
        record_stream=False,
    )
    jasp.testing.assert_no_leaked_tokens(r_pb.document, check_ids=True)
    _assert_no_jasp_zoom(r_pb.document)

    # 5. Audit Descriptives {$jaspFloat} handling
    opts_d = DescriptivesOptions.model_validate(
        {"variables": ["Score (A+B)"], "percentileValues": [{"$jaspFloat": "NaN"}]}
    )
    assert len(opts_d.percentile_values) == 1 and math.isnan(opts_d.percentile_values[0])


def test_p1_plot_builder_mean_dot_stroke_and_raincloud_box_with_mean_ci() -> None:
    """Regression: Plot Builder mean dots preserve theme stroke; raincloud keeps box when meanInterval=True."""
    df = _make_grouped_dataset(n=48)

    # 1. Plot Builder box+violin+mean dot must NOT emit `"stroke": null`
    r_pb = jasp.testing.run(
        jasp_plot_builder,
        df,
        {
            "PlotBuilderTab": [
                {
                    "value": "BoxViolinMean",
                    "variableXPlotBuilder": "prim",
                    "variableYPlotBuilder": "y1",
                    "addBoxplot": True,
                    "addViolin": True,
                    "addMeanDot": True,
                }
            ]
        },
        record_stream=False,
    )
    pb_plots = _nodes_by_type(r_pb.document, "plot")
    assert len(pb_plots) == 1
    assert '"stroke": null' not in json.dumps(pb_plots[0]["spec"])

    # 2. Raincloud with showBox=True AND meanInterval=True must still emit boxplot `rect` layer
    r_rc = jasp.testing.run(
        raincloud_plots,
        df,
        {
            "dependentVariables": ["y1"],
            "primaryFactor": "prim",
            "showBox": True,
            "mean": True,
            "meanInterval": True,
        },
        record_stream=False,
    )
    rc_plots = _nodes_by_type(r_rc.document, "plot")
    assert len(rc_plots) == 1
    rc_marks = [
        (ly["mark"]["type"] if isinstance(ly["mark"], dict) else ly["mark"])
        for ly in rc_plots[0]["spec"]["layer"]
    ]
    assert "rect" in rc_marks, "Boxplot rect layer must remain visible alongside mean interval"
