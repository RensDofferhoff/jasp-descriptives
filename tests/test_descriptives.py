"""Comprehensive test suite for `jaspDescriptivesNeo` (`Descriptives`).

Covers:
  - Layer 1: Unit math & exact R reference parity (quantiles 1-9, SPSS skew/kurtosis,
    KDE mode, MAD, Shapiro-Wilk, CIs, association matrices, histogram bins, stem-and-leaf).
  - Layer 2: Full end-to-end analysis, QML camelCase option parity, tables (transposed &
    non-transposed, split & unsplit, frequency, stem-and-leaf, cov/cor), all 12 interactive
    plot families + row-selection metadata, D11 `encoded=True` zero-token-leak, CAS caching,
    and `max_rows` limit guard / override.
  - Layer 3: Hypothesis property-based mathematical invariance (affine & permutation).
  - Layer 4: Module discovery & contract checks (`jasp.testing.check_module_contract`).
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

import jasp
from jasp.cache import LocalDiskCas
from jasp_descriptives import MODULE, DescriptivesOptions, descriptives, stats


# ── Helpers ──────────────────────────────────────────────────────────────────


def _nodes_by_type(doc: Any, node_type: str) -> list[dict[str, Any]]:
    raw = doc.model_dump()
    return [n for n in raw["nodes"] if n.get("type") == node_type]


def _make_rich_dataset(n: int = 60, seed: int = 42) -> dict[str, list[Any]]:
    rng = np.random.default_rng(seed)
    x = rng.normal(10.0, 2.5, size=n).tolist()
    y = (rng.normal(5.0, 1.5, size=n) + np.linspace(0.0, 3.0, n)).tolist()
    z = (0.6 * np.array(x) - 0.3 * np.array(y) + rng.normal(0.0, 1.0, size=n)).tolist()
    likert_levels = [
        "1 - Strongly Disagree",
        "2 - Disagree",
        "3 - Neutral",
        "4 - Agree",
        "5 - Strongly Agree",
    ]
    data: dict[str, list[Any]] = {
        "x": x,
        "y": y,
        "z": z,
        "ord1": rng.choice(likert_levels, size=n).tolist(),
        "ord2": rng.choice(likert_levels, size=n).tolist(),
        "cat": rng.choice(["Apple", "Banana", "Cherry", "Date"], size=n).tolist(),
        "grp": (["Control"] * (n // 2)) + (["Treatment"] * (n - n // 2)),
        "row_cat": rng.choice(["R1", "R2", "R3"], size=n).tolist(),
        "col_cat": rng.choice(["C1", "C2", "C3"], size=n).tolist(),
        "wt": rng.integers(1, 10, size=n).tolist(),
    }
    data["x"][3] = None
    data["y"][7] = None
    data["cat"][5] = None
    return data


# ── Layer 4: Module Discovery & Contract ─────────────────────────────────────


def test_module_discovery_and_contract() -> None:
    warnings = jasp.testing.assert_valid_module(MODULE, check_qml_options=True)
    assert warnings == [], f"Unexpected QML/contract warnings: {warnings}"

    discovered = jasp.discover_modules()
    assert "jaspDescriptivesNeo" in discovered
    assert "Descriptives" in discovered["jaspDescriptivesNeo"].analyses


# ── Layer 1: Unit Math & Exact R Reference Parity ────────────────────────────


def test_quantiles_match_r_types_1_through_9() -> None:
    x = np.array([-3.2, -1.5, 0.0, 0.0, 1.2, 2.7, 2.7, 4.1, 5.8, 9.4, 15.0, 22.3])
    probs = np.array([0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0])

    # Golden outputs generated with R 4.6.2: quantile(x, probs=probs, type=t)
    r_expected = {
        1: [-3.2, -1.5, 0.0, 2.7, 5.8, 15.0, 22.3],
        2: [-3.2, -1.5, 0.0, 2.7, 7.6, 15.0, 22.3],
        3: [-3.2, -3.2, 0.0, 2.7, 5.8, 15.0, 22.3],
        4: [-3.2, -2.86, 0.0, 2.7, 5.8, 13.88, 22.3],
        5: [-3.2, -2.01, 0.0, 2.7, 7.6, 17.19, 22.3],
        6: [-3.2, -2.69, 0.0, 2.7, 8.5, 20.11, 22.3],
        7: [-3.2, -1.35, 0.0, 2.7, 6.7, 14.44, 22.3],
        8: [-3.2, -2.236666666666667, 0.0, 2.7, 7.9, 18.16333333333333, 22.3],
        9: [-3.2, -2.18, 0.0, 2.7, 7.825, 17.92, 22.3],
    }
    for qtype, expected in r_expected.items():
        got = stats.r_quantile(x, probs, qtype=qtype)
        np.testing.assert_allclose(got, expected, rtol=1e-12, atol=1e-12)


def test_ordinal_quantile_fallback_rule() -> None:
    assert stats.ordinal_quantile_type(1) == 1
    assert stats.ordinal_quantile_type(3) == 3
    for t in (2, 4, 5, 6, 7, 8, 9):
        assert stats.ordinal_quantile_type(t) == 3

    levels = ["Low", "Med", "High", "Max", "Top"]
    ranks = np.array([1, 1, 2, 3, 4, 5], dtype=np.float64)
    q_default = stats.ordinal_quantile(ranks, levels, [0.5], qtype=7)
    q_type3 = stats.ordinal_quantile(ranks, levels, [0.5], qtype=3)
    assert q_default == q_type3 == ["Med"]


def test_spss_skewness_kurtosis_mad_shapiro_kde_match_r() -> None:
    x = np.array([-3.2, -1.5, 0.0, 0.0, 1.2, 2.7, 2.7, 4.1, 5.8, 9.4, 15.0, 22.3])

    # Exact golden values computed directly in R 4.6.2
    assert stats.skewness_spss(x) == pytest.approx(1.4286743659904031, rel=1e-12)
    assert stats.ses_spss(len(x)) == pytest.approx(0.63730200545255322, rel=1e-12)
    assert stats.kurtosis_spss(x) == pytest.approx(1.7275627971192309, rel=1e-12)
    assert stats.sek_spss(len(x)) == pytest.approx(1.2322464739446488, rel=1e-12)

    mad1, mad_rob = stats.mad_stats(x)
    assert mad1 == pytest.approx(2.9, rel=1e-12)
    assert mad_rob == pytest.approx(4.29954, rel=1e-12)

    w, p = stats.shapiro_wilk(x)
    assert w == pytest.approx(0.86316937064700805, rel=1e-12)
    assert p == pytest.approx(0.053575784983534179, rel=1e-10)

    assert stats.bw_nrd0(x) == pytest.approx(2.7376395385194252, rel=1e-12)
    mode_val, multimodal = stats.compute_mode_continuous(x)
    assert mode_val == pytest.approx(1.3515136552513418, rel=1e-9)
    assert multimodal >= 1

    # Edge cases
    assert math.isnan(stats.skewness_spss(np.array([1.0, 2.0])))
    assert math.isnan(stats.kurtosis_spss(np.array([1.0, 2.0, 3.0])))
    assert math.isnan(stats.skewness_spss(np.array([5.0, 5.0, 5.0, 5.0])))
    w_const, p_const = stats.shapiro_wilk(np.array([5.0, 5.0, 5.0, 5.0]))
    assert math.isnan(w_const) and math.isnan(p_const)
    w_small, p_small = stats.shapiro_wilk(np.array([1.0, 2.0]))
    assert math.isnan(w_small) and math.isnan(p_small)


def test_geometric_harmonic_and_discrete_mode() -> None:
    pos = np.array([1.0, 2.0, 4.0, 8.0])
    assert stats.geometric_mean(pos) == pytest.approx(math.sqrt(8.0), rel=1e-12)
    assert stats.harmonic_mean(pos) == pytest.approx(4.0 / (1.0 + 0.5 + 0.25 + 0.125), rel=1e-12)

    assert math.isnan(stats.geometric_mean(np.array([-1.0, 2.0, 3.0])))
    assert math.isnan(stats.geometric_mean(np.array([0.0, 2.0, 3.0])))
    assert math.isnan(stats.harmonic_mean(np.array([0.0, 2.0, 3.0])))

    mode_str, n_modes = stats.compute_mode_discrete(["B", "A", "B", "A", "C"], level_order=["A", "B", "C"])
    assert mode_str == "A"
    assert n_modes == 2


def test_confidence_intervals_analytical_and_bootstrap() -> None:
    rng = np.random.default_rng(123)
    x = rng.normal(10.0, 2.0, size=100)
    m = float(np.mean(x))
    s = float(np.std(x, ddof=1))
    v = float(np.var(x, ddof=1))

    lo_t, hi_t = stats.mean_ci(x, ci_level=0.95, method="oneSampleTTest")
    lo_z, hi_z = stats.mean_ci(x, ci_level=0.95, method="normalModel")
    lo_b, hi_b = stats.mean_ci(x, ci_level=0.95, method="bootstrap", n_boot=400)
    assert lo_t < lo_z < m < hi_z < hi_t
    assert lo_b < m < hi_b

    # Bootstrap must be deterministic across repeated calls
    assert stats.mean_ci(x, ci_level=0.95, method="bootstrap", n_boot=400) == (lo_b, hi_b)

    sd_lo, sd_hi = stats.sd_ci(x, ci_level=0.95, method="chiSquaredModel")
    var_lo, var_hi = stats.variance_ci(x, ci_level=0.95, method="chiSquaredModel")
    assert sd_lo < s < sd_hi
    assert var_lo < v < var_hi
    assert sd_lo**2 == pytest.approx(var_lo, rel=1e-12)
    assert sd_hi**2 == pytest.approx(var_hi, rel=1e-12)

    sd_blo, sd_bhi = stats.sd_ci(x, ci_level=0.95, method="bootstrap", n_boot=400)
    var_blo, var_bhi = stats.variance_ci(x, ci_level=0.95, method="bootstrap", n_boot=400)
    assert sd_blo < s < sd_bhi
    assert var_blo < v < var_bhi


def test_association_matrices_match_r() -> None:
    cols = [
        np.array([1.0, 2.0, np.nan, 4.0, 5.0, 6.0]),
        np.array([2.0, np.nan, 6.0, 8.0, 10.0, 11.0]),
        np.array([5.0, 4.0, 3.0, 2.0, 1.0, 0.5]),
    ]
    cov_ev = stats.association_matrix(cols, kind="covariance", use="everything")
    assert math.isnan(cov_ev[0, 0]) and math.isnan(cov_ev[0, 1]) and not math.isnan(cov_ev[2, 2])

    cov_cc = stats.association_matrix(cols, kind="covariance", use="complete.obs")
    assert cov_cc[0, 1] == pytest.approx(8.6666666666666661, rel=1e-12)
    assert cov_cc[0, 2] == pytest.approx(-4.333333333333333, rel=1e-12)

    cor_pw = stats.association_matrix(cols, kind="correlation", use="pairwise.complete.obs")
    assert cor_pw[0, 1] == pytest.approx(0.99522670305623862, rel=1e-12)
    assert cor_pw[0, 2] == pytest.approx(-0.99611649018350457, rel=1e-12)


def test_histogram_bin_edges_and_fd_cap() -> None:
    x = np.linspace(0.0, 10.0, 100)
    for method in ("sturges", "scott", "doane", "fd", "manual"):
        edges, capped = stats.histogram_bin_edges(x, bin_width_type=method, manual_bins=12)
        assert len(edges) >= 2
        assert edges[0] == pytest.approx(0.0)
        assert edges[-1] == pytest.approx(10.0)
        assert not capped
        if method == "manual":
            assert len(edges) == 13

    # Trigger FD 10,000 bin cap with extreme outlier + tiny IQR
    extreme = np.concatenate([np.linspace(0.0, 1e-4, 500), np.array([1e6])])
    edges_fd, capped_fd = stats.histogram_bin_edges(extreme, bin_width_type="fd")
    assert capped_fd is True
    assert len(edges_fd) == 10_001


def test_stem_and_leaf_matches_r_including_negative_zero_and_scale() -> None:
    x = np.array([-3.2, -1.5, 0.0, 0.0, 1.2, 2.7, 2.7, 4.1, 5.8, 9.4, 15.0, 22.3])
    rows, note = stats.stem_and_leaf(x, scale=1.0)
    assert rows == [("-0", "32"), ("0", "00133469"), ("1", "5"), ("2", "2")]
    assert "1 digit to the right" in note

    neg = np.array([-25.0, -21.0, -18.0, -14.0])
    rows_neg, _ = stats.stem_and_leaf(neg, scale=1.0)
    assert rows_neg == [("-2", "5"), ("-2", "1"), ("-1", "8"), ("-1", "4")]

    split = np.array([-15.0, -8.0, -3.0, 2.0, 7.0, 14.0])
    rows_s2, _ = stats.stem_and_leaf(split, scale=2.0)
    assert rows_s2 == [("-1", "5"), ("-1", ""), ("-0", "8"), ("-0", "3"), ("0", "2"), ("0", "7"), ("1", "4")]


# ── Layer 2: End-to-End Analysis, QML Parity, Tables, Plots, Encoding, CAS ──


def test_qml_options_coercion_and_empty_preview() -> None:
    opts = DescriptivesOptions.model_validate(
        {
            "variables": {"value": ["x", "cat"], "types": ["scale", "nominal"]},
            "splitBy": ["grp"],
            "mean": True,
            "meanCi": True,
            "meanCiLevel": 95,
            "paretoPlotRuleCi": 80,
            "percentileValues": "10, 50 90",
            "quantilesType": "6",
        }
    )
    assert opts.variables == ["x", "cat"]
    assert opts.variables_types == ["scale", "nominal"]
    assert opts.split_by == "grp"
    assert opts.mean_arithmetic is True
    assert opts.mean_ci_level == pytest.approx(0.95)
    assert opts.pareto_plot_rule_ci == pytest.approx(0.80)
    assert opts.percentile_values == [10.0, 50.0, 90.0]
    assert opts.quantiles_type == 6

    # Empty variables -> preview table (default transposed=False and transposed=True)
    res_t = jasp.testing.run(descriptives, {"x": [1.0, 2.0]}, {"variables": []}, record_stream=False)
    tbl_t = res_t.table("descriptives_main")
    assert len(tbl_t.rows) >= 5  # Valid, Missing, Mean, Std. Deviation, Minimum, Maximum

    res_nt = jasp.testing.run(
        descriptives,
        {"x": [1.0, 2.0]},
        {"variables": [], "descriptivesTableTransposed": True},
        record_stream=False,
    )
    tbl_nt = res_nt.table("descriptives_main")
    assert tbl_nt.rows == []
    assert len(tbl_nt.columns) >= 6


def test_main_table_transposed_and_nontransposed_mixed_types_and_split() -> None:
    data = _make_rich_dataset(n=40)
    base_opts = {
        "variables": {"value": ["x", "ord1", "cat"], "types": ["scale", "ordinal", "nominal"]},
        "splitBy": "grp",
        "mode": True,
        "median": True,
        "quartiles": True,
        "quantilesType": 7,
        "meanGeometric": True,
        "meanHarmonic": True,
        "shapiroWilkTest": True,
        "skewness": True,
        "kurtosis": True,
    }

    # Default transposed mode (stats as rows, variable x split as columns)
    res_def = jasp.testing.run(descriptives, data, base_opts, record_stream=False)
    tbl_def = res_def.table("descriptives_main")
    # Scale columns keep numeric type for live decimal editing; nominal/ordinal use string type so modes never become NaN
    scale_cols = [c for c in tbl_def.columns if c.overtitle == "x"]
    ord_cols = [c for c in tbl_def.columns if c.overtitle == "ord1"]
    nom_cols = [c for c in tbl_def.columns if c.overtitle == "cat"]
    assert len(scale_cols) == 2 and all(c.type == "number" for c in scale_cols)
    assert len(ord_cols) == 2 and all(c.type == "string" for c in ord_cols)
    assert len(nom_cols) == 2 and all(c.type == "string" for c in nom_cols)
    # Footnote about ordinal quantile type 3 fallback must be present
    assert any("type 3" in fn.text for fn in tbl_def.footnotes)
    # Mode row for nominal variable must contain real category names, never "NaN"
    mode_row = next(r for r in tbl_def.rows if r["stat"] == "Mode")
    for c in nom_cols:
        assert mode_row[c.key] in {"Apple", "Banana", "Cherry", "Date"}

    # Non-transposed mode (variables x split as rows, stats as columns)
    res_nt = jasp.testing.run(
        descriptives,
        data,
        {**base_opts, "descriptivesTableTransposed": True},
        record_stream=False,
    )
    tbl_nt = res_nt.table("descriptives_main")
    assert len(tbl_nt.rows) == 6  # 3 variables x 2 split levels
    col_types = {c.key: c.type for c in tbl_nt.columns}
    assert col_types["valid"] == "int"
    assert col_types["shapiro_p"] == "pvalue"
    assert col_types["mode"] == "string"  # mixed scale + nominal -> string column


def test_additional_tables_frequency_stem_and_association() -> None:
    data = _make_rich_dataset(n=40)
    data["many_cats"] = [f"L{i}" for i in range(40)]

    res = jasp.testing.run(
        descriptives,
        data,
        {
            "variables": {"value": ["x", "y", "cat", "many_cats"], "types": ["scale", "scale", "nominal", "nominal"]},
            "frequencyTables": True,
            "frequencyTablesMaximumDistinctValues": 10,
            "stemAndLeaf": True,
            "covariance": True,
            "correlation": True,
            "associationMatrixUse": "pairwise.complete.obs",
        },
        record_stream=False,
    )
    tables = {t["id"]: t for t in _nodes_by_type(res.document, "table")}
    callouts = {c["id"]: c for c in _nodes_by_type(res.document, "callout")}

    assert "freq_2" in tables  # cat (index 2) has 4 distinct values <= 10
    assert any(
        "more than 10 distinct values and are omitted" in c["content"] and "many_cats" in c["content"]
        for c in callouts.values()
    )
    assert "stem_0_0" in tables and "stem_1_0" in tables
    assert "assoc_covariance_0" in tables and "assoc_correlation_0" in tables

    # Stem-and-leaf with < 2 valid values emits warning callout cleanly
    res_tiny = jasp.testing.run(
        descriptives,
        {"x": [1.0, None]},
        {"variables": ["x"], "stemAndLeaf": True},
        record_stream=False,
    )
    tiny_callouts = _nodes_by_type(res_tiny.document, "callout")
    assert any("fewer than 2" in c["content"] for c in tiny_callouts)


def test_all_12_plot_families_selectability_and_zero_encoded_leaks() -> None:
    data = _make_rich_dataset(n=48)
    opts = {
        "variables": {"value": ["x", "y", "ord1", "ord2"], "types": ["scale", "scale", "ordinal", "ordinal"]},
        "splitBy": "grp",
        "distributionPlots": True,
        "distributionAndCorrelationPlotDensity": True,
        "distributionAndCorrelationPlotRugMarks": True,
        "distributionAndCorrelationPlotHistogramBinWidthType": "doane",
        "correlationPlots": True,
        "boxPlot": True,
        "boxPlotBoxPlot": True,
        "boxPlotViolin": True,
        "boxPlotJitter": True,
        "boxPlotOutlierLabel": True,
        "boxPlotColourPalette": True,
        "intervalPlot": True,
        "pieChart": True,
        "dotPlot": True,
        "qqPlot": True,
        "qqPlotCi": True,
        "qqPlotCiLevel": 95,
        "scatterPlot": True,
        "scatterPlotRegressionLine": True,
        "scatterPlotRegressionLineType": "smooth",
        "scatterPlotRegressionLineCi": True,
        "scatterPlotGraphTypeAbove": "density",
        "scatterPlotGraphTypeRight": "histogram",
        "paretoPlot": True,
        "paretoPlotRule": True,
        "paretoPlotRuleCi": 80,
        "paretoShiftAccumulationLine": True,
        "paretoPlotTiltXAxisLabels": True,
        "likertPlot": True,
        "likertPlotAssumeVariablesSameLevel": True,
        "densityPlot": True,
        "densityPlotSeparate": "grp",
        "densityPlotType": "histogram",
        "customHistogramPosition": "dodge",
        "densityPlotCategoricalType": "condProp",
        "heatmapPlot": True,
        "heatmapHorizontalAxis": "col_cat",
        "heatmapVerticalAxis": "row_cat",
        "heatmapDisplayValue": True,
        "heatmapLegend": True,
    }

    res = jasp.testing.run(descriptives, data, opts, encoded=True, record_stream=False)
    raw = res.document.model_dump()
    serialized = json.dumps(raw)

    # D11: Zero leaked encoded column tokens anywhere in tables, footnotes, plots, or callouts
    assert "jasp_enc_hex_" not in serialized

    plots = {p["id"]: p for p in _nodes_by_type(res.document, "plot")}
    # Verify every plot family emitted cleanly
    for prefix in ("dist_", "corr_mat_", "box_", "int_", "pie_", "dot_", "qq_", "scat_", "pareto_", "likert_", "freqplot_", "heat_"):
        matching = [pid for pid in plots if pid.startswith(prefix)]
        assert matching, f"Expected plot(s) with prefix {prefix!r}"

    # Verify observation-level plots carry `_row_id`, `jasp_select`, and `selectable=True`
    for prefix in ("box_", "dot_", "qq_", "scat_"):
        p = next(v for k, v in plots.items() if k.startswith(prefix))
        spec_json = json.dumps(p["spec"])
        assert p.get("selectable") is True, f"Plot {p['id']} should be selectable"
        assert "jasp_select" in spec_json
        assert "_row_id" in spec_json

    # Regression check: grouped scatter marginal density/histogram panels must NOT stack
    # and must NOT set `order` on mark_area (which fragments Vega area marks into zero-width slivers)
    scat_spec = plots["scat_0"]["spec"]
    top_panel = scat_spec["vconcat"][0]
    right_panel = scat_spec["vconcat"][1]["hconcat"][1]
    assert top_panel["encoding"]["y"]["stack"] is None
    assert "order" not in top_panel["encoding"]
    if "layer" in right_panel:
        assert right_panel["layer"][0]["encoding"]["x"]["stack"] is None
        assert "order" not in right_panel["layer"][0]["encoding"]
        assert right_panel["layer"][1]["encoding"]["order"]["field"] == "v"
    else:
        assert right_panel["encoding"]["x"]["stack"] is None
        assert "order" not in right_panel["encoding"]
    assert scat_spec["resolve"]["legend"]["color"] == "shared"


def test_plot_edge_cases_emit_clean_callouts() -> None:
    data = _make_rich_dataset(n=20)
    # 1. Boxplot with all 3 elements unchecked -> clean callout
    r_box = jasp.testing.run(
        descriptives,
        data,
        {
            "variables": ["x"],
            "boxPlot": True,
            "boxPlotBoxPlot": False,
            "boxPlotViolin": False,
            "boxPlotJitter": False,
        },
        record_stream=False,
    )
    assert any("No plot type selected" in c["content"] for c in _nodes_by_type(r_box.document, "callout"))

    # 2. Pareto count variable equal to category variable -> clean callout
    r_par = jasp.testing.run(
        descriptives,
        data,
        {
            "variables": {"value": ["cat"], "types": ["nominal"]},
            "paretoPlot": True,
            "paretoAddCountVariable": "cat",
        },
        record_stream=False,
    )
    assert any("must be different" in c["content"] for c in _nodes_by_type(r_par.document, "callout"))

    # 3. Heatmap with `identity` statistic on duplicate (row_cat, col_cat) cells -> clean callout
    r_heat = jasp.testing.run(
        descriptives,
        data,
        {
            "variables": ["x"],
            "heatmapPlot": True,
            "heatmapHorizontalAxis": "col_cat",
            "heatmapVerticalAxis": "row_cat",
            "heatmapStatisticContinuous": "identity",
        },
        record_stream=False,
    )
    assert any("unique" in c["content"].lower() for c in _nodes_by_type(r_heat.document, "callout"))


def test_column_granular_cas_cache_reuse(tmp_path: Path) -> None:
    data = _make_rich_dataset(n=80)
    cache = LocalDiskCas(tmp_path / "cas")

    # First run: compute x with bootstrap CI (guaranteed > threshold and cached)
    opts1 = {
        "variables": ["x"],
        "meanCi": True,
        "meanCiMethod": "bootstrap",
        "ciBootstrapSamples": 200,
    }
    r1 = jasp.testing.run(
        descriptives,
        data,
        opts1,
        cache=cache,
        cas_threshold_ms=0.0,
        record_stream=False,
    )
    assert r1.stats.misses_persisted >= 1

    # Second run: add `y` and enable `qqPlot` -> `x`'s summary step MUST hit CAS!
    opts2 = {
        "variables": ["x", "y"],
        "meanCi": True,
        "meanCiMethod": "bootstrap",
        "ciBootstrapSamples": 200,
        "qqPlot": True,
    }
    r2 = jasp.testing.run(
        descriptives,
        data,
        opts2,
        cache=cache,
        cas_threshold_ms=0.0,
        record_stream=False,
    )
    assert r2.stats.hits >= 1


def test_dot_plot_row_limit_guard_and_override() -> None:
    rng = np.random.default_rng(99)
    n = 5_050
    data = {"x": rng.normal(0.0, 1.0, size=n).tolist()}

    # Without override -> dot plot emits warning callout with semantic limitId instead of failing
    r_lim = jasp.testing.run(descriptives, data, {"variables": ["x"], "dotPlot": True}, record_stream=False)
    callouts = _nodes_by_type(r_lim.document, "callout")
    assert len(callouts) == 1
    assert callouts[0]["limitInfo"]["stepId"] == "descriptives_dot_plot"
    assert callouts[0]["limitInfo"]["metric"] == "rows"
    assert callouts[0]["limitInfo"]["limit"] == 5_000
    assert _nodes_by_type(r_lim.document, "plot") == []

    # With override -> dot plot renders normally
    r_ovr = jasp.testing.run(
        descriptives,
        data,
        {"variables": ["x"], "dotPlot": True, "overrideLimits": ["descriptives_dot_plot"]},
        record_stream=False,
    )
    assert len(_nodes_by_type(r_ovr.document, "plot")) == 1


def test_column_count_guards_for_scatter_and_correlation_plots() -> None:
    rng = np.random.default_rng(17)
    n = 20
    var_names = [f"v{i}" for i in range(11)]
    data = {name: rng.normal(float(i), 1.0, size=n).tolist() for i, name in enumerate(var_names)}

    # 9 scale vars -> 36 scatter pairs exceeds max_cols=8; 11 scale vars -> 121-panel corr matrix exceeds max_cols=10
    r_lim = jasp.testing.run(
        descriptives,
        data,
        {
            "variables": var_names,
            "scatterPlot": True,
            "correlationPlots": True,
        },
        record_stream=False,
    )
    callouts = {c["limitInfo"]["stepId"]: c["limitInfo"] for c in _nodes_by_type(r_lim.document, "callout") if c.get("limitInfo")}
    assert set(callouts.keys()) == {"descriptives_scatter_plot", "descriptives_corr_plot"}
    assert callouts["descriptives_scatter_plot"]["metric"] == "columns"
    assert callouts["descriptives_scatter_plot"]["limit"] == 8
    assert callouts["descriptives_corr_plot"]["metric"] == "columns"
    assert callouts["descriptives_corr_plot"]["limit"] == 10
    assert _nodes_by_type(r_lim.document, "plot") == []

    # Overriding scatter plot limit renders all C(9, 2) = 36 pairwise scatter plots
    r_ovr = jasp.testing.run(
        descriptives,
        data,
        {
            "variables": var_names[:9],
            "scatterPlot": True,
            "scatterPlotGraphTypeAbove": "none",
            "scatterPlotGraphTypeRight": "none",
            "overrideLimits": ["descriptives_scatter_plot"],
        },
        record_stream=False,
    )
    assert len(_nodes_by_type(r_ovr.document, "plot")) == 36


def test_large_row_guards_bootstrap_stem_jitter_and_pure_boxplot_unblocked() -> None:
    rng = np.random.default_rng(23)
    n = 50_050
    data = {"x": rng.normal(10.0, 2.0, size=n).tolist()}

    # Pure boxplot (no jitter), analytical CI, and Q-Q plot (<= 100k limit) all succeed cleanly at 50,050 rows
    r_ok = jasp.testing.run(
        descriptives,
        data,
        {
            "variables": ["x"],
            "meanCi": True,
            "meanCiMethod": "oneSampleTTest",
            "boxPlot": True,
            "boxPlotBoxPlot": True,
            "boxPlotViolin": True,
            "boxPlotJitter": False,
            "qqPlot": True,
        },
        record_stream=False,
    )
    assert _nodes_by_type(r_ok.document, "callout") == []
    plot_ids = {p["id"] for p in _nodes_by_type(r_ok.document, "plot")}
    assert {"box_0", "qq_0_0"} <= plot_ids

    # Jitter boxplot, stem-and-leaf, and bootstrap CI all guard cleanly at 50,000 rows while main table still succeeds
    r_guarded = jasp.testing.run(
        descriptives,
        data,
        {
            "variables": ["x"],
            "meanCi": True,
            "meanCiMethod": "bootstrap",
            "ciBootstrapSamples": 100,
            "stemAndLeaf": True,
            "boxPlot": True,
            "boxPlotJitter": True,
        },
        record_stream=False,
    )
    limit_ids = {
        c["limitInfo"]["stepId"]
        for c in _nodes_by_type(r_guarded.document, "callout")
        if c.get("limitInfo")
    }
    assert limit_ids == {
        "descriptives_bootstrap_ci",
        "descriptives_stem_and_leaf",
        "descriptives_box_jitter",
    }
    # Main summary table is still emitted with exact Valid count & Mean
    main_tbl = r_guarded.table("descriptives_main")
    valid_row = next(r for r in main_tbl.rows if r["stat"] == "Valid")
    assert valid_row["c_0"] == n


# ── Layer 3: Hypothesis Property-Based Mathematical Invariance ───────────────


_sample_floats = st.lists(
    st.floats(min_value=-1e3, max_value=1e3, allow_nan=False, allow_infinity=False),
    min_size=8,
    max_size=40,
).filter(lambda xs: (max(xs) - min(xs)) > 1e-2 and np.std(xs, ddof=1) > 1e-2)


@settings(max_examples=35, deadline=None)
@given(
    xs=_sample_floats,
    scale=st.floats(min_value=0.1, max_value=50.0, allow_nan=False, allow_infinity=False),
    shift=st.floats(min_value=-500.0, max_value=500.0, allow_nan=False, allow_infinity=False),
    qtype=st.integers(min_value=1, max_value=9),
)
def test_affine_and_permutation_invariance(
    xs: list[float],
    scale: float,
    shift: float,
    qtype: int,
) -> None:
    arr = np.array(xs, dtype=np.float64)
    aff = scale * arr + shift
    perm = arr[::-1].copy()

    # Quantiles (all 9 Hyndman-Fan types): Q(k*x + c) == k*Q(x) + c
    probs = np.array([0.25, 0.5, 0.75])
    q0 = stats.r_quantile(arr, probs, qtype=qtype)
    qa = stats.r_quantile(aff, probs, qtype=qtype)
    qp = stats.r_quantile(perm, probs, qtype=qtype)
    np.testing.assert_allclose(qa, scale * q0 + shift, rtol=1e-7, atol=1e-7)
    np.testing.assert_allclose(qp, q0, rtol=1e-12, atol=1e-12)

    # MAD & MAD robust scale by k and are shift/permutation invariant
    m1_0, mr_0 = stats.mad_stats(arr)
    m1_a, mr_a = stats.mad_stats(aff)
    assert m1_a == pytest.approx(scale * m1_0, rel=1e-7, abs=1e-7)
    assert mr_a == pytest.approx(scale * mr_0, rel=1e-7, abs=1e-7)

    # Skewness, Kurtosis, Shapiro-Wilk W/p are strictly affine- and permutation-invariant
    sk0, ska, skp = stats.skewness_spss(arr), stats.skewness_spss(aff), stats.skewness_spss(perm)
    ku0, kua, kup = stats.kurtosis_spss(arr), stats.kurtosis_spss(aff), stats.kurtosis_spss(perm)
    assert ska == pytest.approx(sk0, rel=1e-6, abs=1e-6)
    assert skp == pytest.approx(sk0, rel=1e-10, abs=1e-10)
    assert kua == pytest.approx(ku0, rel=1e-6, abs=1e-6)
    assert kup == pytest.approx(ku0, rel=1e-10, abs=1e-10)

    w0, p0 = stats.shapiro_wilk(arr)
    wa, pa = stats.shapiro_wilk(aff)
    wp, pp = stats.shapiro_wilk(perm)
    assert wa == pytest.approx(w0, rel=1e-6, abs=1e-6)
    assert pa == pytest.approx(p0, rel=1e-5, abs=1e-5)
    assert wp == pytest.approx(w0, rel=1e-10, abs=1e-10)
    assert pp == pytest.approx(p0, rel=1e-10, abs=1e-10)


# ── Layer 5: Upstream Parity Regressions (Fixed Audit Findings) ──────────────


def test_parity_constant_float_and_inf_propagation(recwarn: Any) -> None:
    """Verify debSame (12.3*100) and debInf (Inf*100) match R with zero RuntimeWarnings."""
    deb_same = [12.3] * 100
    deb_inf = [math.inf] * 100

    assert math.isnan(stats.skewness_spss(deb_same))
    assert math.isnan(stats.kurtosis_spss(deb_same))
    assert stats.bw_nrd0(np.asarray(deb_same, dtype=float)) == pytest.approx(4.407046378027214, rel=1e-12)

    mixed_inf = np.array([1.0, 2.0, 3.0, 4.0, math.inf])
    assert math.isinf(stats.r_quantile(mixed_inf, [0.99], qtype=7)[0])
    assert stats.r_quantile(mixed_inf, [0.5], qtype=7)[0] == pytest.approx(3.0)
    assert math.isinf(stats.geometric_mean(mixed_inf))
    assert stats.mad_stats(mixed_inf) == pytest.approx((1.0, 1.4826))
    assert all(math.isnan(v) for v in stats.mad_stats(np.asarray(deb_inf)))

    res = jasp.testing.run(
        descriptives,
        {"debInf": deb_inf, "debSame": deb_same},
        {
            "variables": {"value": ["debInf", "debSame"], "types": ["scale", "scale"]},
            "median": True,
            "mode": True,
            "variance": True,
            "skewness": True,
            "kurtosis": True,
            "range": True,
            "iqr": True,
            "meanCi": True,
            "meanCiMethod": "oneSampleTTest",
            "meanGeometric": True,
            "meanHarmonic": True,
            "mad": True,
            "madRobust": True,
            "coefficientOfVariation": True,
            "stemAndLeaf": True,
            "densityPlot": True,
        },
        record_stream=False,
    )
    runtime_warnings = [w for w in recwarn if issubclass(w.category, RuntimeWarning)]
    assert runtime_warnings == [], f"Unexpected RuntimeWarnings: {[str(w.message) for w in runtime_warnings]}"

    tables = {t["id"]: t for t in _nodes_by_type(res.document, "table")}
    rows = {r["stat"]: r for r in tables["descriptives_main"]["rows"]}
    # debInf (c_0)
    assert rows["Median"]["c_0"] == "Inf"
    assert rows["Mean (arithmetic)"]["c_0"] == "Inf"
    assert rows["Mean (geometric)"]["c_0"] == "Inf"
    assert rows["Mean (harmonic)"]["c_0"] == "Inf"
    assert rows["IQR"]["c_0"] == "NaN"
    assert rows["Range"]["c_0"] == "NaN"
    assert rows["95% CI A. Mean Lower"]["c_0"] == "NaN"
    # debSame (c_1)
    assert rows["Mean (arithmetic)"]["c_1"] == pytest.approx(12.3, abs=1e-12)
    assert rows["Std. Deviation"]["c_1"] == 0.0
    assert rows["Variance"]["c_1"] == 0.0
    assert rows["Coefficient of variation"]["c_1"] == 0.0
    assert rows["Skewness"]["c_1"] == "NaN"
    assert rows["Kurtosis"]["c_1"] == "NaN"
    assert rows["95% CI A. Mean Lower"]["c_1"] == "NaN"

    # debInf emits clean stem callout and constant debSame density plot emits valid plot
    callouts = [c["content"] for c in _nodes_by_type(res.document, "callout")]
    assert any("fewer than 2" in c for c in callouts)
    assert any("contains infinite values" in c for c in callouts)
    plots = _nodes_by_type(res.document, "plot")
    assert any(p["id"] == "freqplot_1_0" for p in plots)


def test_parity_stem_and_leaf_r_edge_cases() -> None:
    """Verify mu==20 decade splitting, descending negative leaves, and decimal footnotes."""
    # R: stem(seq(0, 58, length.out=25)) -> decimal point is 1 digit to the right of |
    rows_pos, foot_pos = stats.stem_and_leaf(np.linspace(0.0, 58.0, 25))
    assert foot_pos == "The decimal point is 1 digit to the right of the |"
    assert rows_pos == [("0", "025702579"), ("2", "24791469"), ("4", "14681368")]

    # R: stem(seq(0, 12, length.out=100)) -> decimal point is at the |
    rows_100, foot_100 = stats.stem_and_leaf(np.linspace(0.0, 12.0, 100))
    assert foot_100 == "The decimal point is at the |"
    assert rows_100[0] == ("0", "01245678012356789")
    assert rows_100[-1] == ("12", "0")

    # R: stem(seq(-58, 0, length.out=25)) -> negative stems descending
    rows_neg, foot_neg = stats.stem_and_leaf(np.linspace(-58.0, 0.0, 25))
    assert foot_neg == "The decimal point is 1 digit to the right of the |"
    assert rows_neg == [("-4", "86318641"), ("-2", "96419742"), ("-0", "97520752"), ("0", "0")]


def test_parity_verified_descriptives_1_to_5_and_sleep_t_ci() -> None:
    """Exact match against upstream test-verified-descriptives.R (Data=1:5) & R sleep t.test."""
    res_15 = jasp.testing.run(
        descriptives,
        {"x": [1, 2, 3, 4, 5]},
        {
            "variables": ["x"],
            "median": True,
            "variance": True,
            "seMean": True,
            "quartiles": True,
            "meanGeometric": True,
            "meanHarmonic": True,
        },
        record_stream=False,
    )
    tables = {t["id"]: t for t in _nodes_by_type(res_15.document, "table")}
    rows = {r["stat"]: r["c_0"] for r in tables["descriptives_main"]["rows"]}
    expected_keys = list(rows.keys())
    # Exact R ordering: Mean (arithmetic) before Mean (geometric) before Mean (harmonic), SE right after Mean
    assert expected_keys.index("Median") < expected_keys.index("Mean (arithmetic)")
    assert expected_keys.index("Mean (arithmetic)") + 1 == expected_keys.index("Std. Error of A. Mean")
    assert expected_keys.index("Std. Error of A. Mean") < expected_keys.index("Mean (geometric)")
    assert expected_keys.index("Mean (geometric)") < expected_keys.index("Mean (harmonic)")

    assert rows["Valid"] == 5
    assert rows["Median"] == pytest.approx(3.0)
    assert rows["Mean (arithmetic)"] == pytest.approx(3.0)
    assert rows["Std. Error of A. Mean"] == pytest.approx(0.707106781186548, rel=1e-12)
    assert rows["Mean (geometric)"] == pytest.approx(2.60517108469735, rel=1e-12)
    assert rows["Mean (harmonic)"] == pytest.approx(2.18978102189781, rel=1e-12)
    assert rows["Std. Deviation"] == pytest.approx(1.58113883008419, rel=1e-12)
    assert rows["Variance"] == pytest.approx(2.5, rel=1e-12)
    assert rows["Minimum"] == pytest.approx(1.0)
    assert rows["Maximum"] == pytest.approx(5.0)
    assert rows["25th percentile"] == pytest.approx(2.0)
    assert rows["50th percentile"] == pytest.approx(3.0)
    assert rows["75th percentile"] == pytest.approx(4.0)

    # R sleep$extra exact SPSS skewness, kurtosis, median, and t.test 95% CI
    sleep_extra = [0.7, -1.6, -0.2, -1.2, -0.1, 3.4, 3.7, 0.8, 0.0, 2.0, 1.9, 0.8, 1.1, 0.1, -0.1, 4.4, 5.5, 1.6, 4.6, 3.4]
    res_sleep = jasp.testing.run(
        descriptives,
        {"extra": sleep_extra},
        {
            "variables": ["extra"],
            "median": True,
            "skewness": True,
            "kurtosis": True,
            "meanCi": True,
            "meanCiMethod": "oneSampleTTest",
            "meanGeometric": True,
        },
        record_stream=False,
    )
    sleep_tables = {t["id"]: t for t in _nodes_by_type(res_sleep.document, "table")}
    sleep_rows = list(sleep_tables["descriptives_main"]["rows"])
    sleep_order = [r["stat"] for r in sleep_rows]
    assert sleep_order.index("95% CI A. Mean Lower") < sleep_order.index("95% CI A. Mean Upper")
    assert sleep_order.index("95% CI A. Mean Upper") < sleep_order.index("Mean (geometric)")
    sleep_map = {r["stat"]: r["c_0"] for r in sleep_rows}
    assert sleep_map["Median"] == pytest.approx(0.95, rel=1e-12)
    assert sleep_map["Skewness"] == pytest.approx(0.451857393990815, rel=1e-12)
    assert sleep_map["Kurtosis"] == pytest.approx(-0.774743640286796, rel=1e-12)
    assert sleep_map["95% CI A. Mean Lower"] == pytest.approx(0.595584499619604, rel=1e-12)
    assert sleep_map["95% CI A. Mean Upper"] == pytest.approx(2.484415500380396, rel=1e-12)

    # Binary data returns (NaN, NaN) under oneSampleTTest (length(unique(x)) <= 2)
    lo_bin, hi_bin = stats.mean_ci(np.array([0.0, 1.0, 0.0, 1.0, 1.0]), method="oneSampleTTest")
    assert math.isnan(lo_bin) and math.isnan(hi_bin)
    lo_2, hi_2 = stats.mean_ci(np.array([1.0, 3.0]), method="oneSampleTTest")
    assert math.isnan(lo_2) and math.isnan(hi_2)


def test_parity_frequency_tables_snapshot_split_and_scale() -> None:
    """Exact match against upstream frequencies-table-matches-with-missing-values & scale/all-omitted."""
    # Exact upstream fixture from test-descriptives.R: x=c(rep(NA,10), rep(1:2, 10)), split=c(rep(1,15), rep(2,15))
    df_miss = {
        "x": [None] * 10 + [1, 2] * 10,
        "split": [1] * 15 + [2] * 15,
    }
    res_miss = jasp.testing.run(
        descriptives,
        df_miss,
        {
            "variables": {"value": ["x"], "types": ["nominal"]},
            "splitBy": {"value": "split", "types": ["nominal"]},
            "frequencyTables": True,
        },
        record_stream=False,
    )
    tables = {t["id"]: t for t in _nodes_by_type(res_miss.document, "table")}
    assert "freq_0" in tables
    rows = tables["freq_0"]["rows"]
    assert rows == [
        {"factor": "1", "level": "1", "freq": 3, "percent": pytest.approx(20.0), "valid_percent": pytest.approx(60.0), "cum_percent": pytest.approx(60.0)},
        {"factor": "1", "level": "2", "freq": 2, "percent": pytest.approx(13.333333333333334), "valid_percent": pytest.approx(40.0), "cum_percent": pytest.approx(100.0)},
        {"factor": "", "level": "Missing", "freq": 10, "percent": pytest.approx(66.66666666666667), "valid_percent": None, "cum_percent": None},
        {"factor": "", "level": "Total", "freq": 15, "percent": pytest.approx(100.0), "valid_percent": None, "cum_percent": None},
        {"factor": "2", "level": "1", "freq": 7, "percent": pytest.approx(46.666666666666664), "valid_percent": pytest.approx(46.666666666666664), "cum_percent": pytest.approx(46.666666666666664)},
        {"factor": "2", "level": "2", "freq": 8, "percent": pytest.approx(53.333333333333336), "valid_percent": pytest.approx(53.333333333333336), "cum_percent": pytest.approx(100.0)},
        {"factor": "", "level": "Missing", "freq": 0, "percent": pytest.approx(0.0), "valid_percent": None, "cum_percent": None},
        {"factor": "", "level": "Total", "freq": 15, "percent": pytest.approx(100.0), "valid_percent": None, "cum_percent": None},
    ]

    # Scale variable <= max_distinct is included, and empty valid split on nominal gives valid_percent='NaN'
    res_scale = jasp.testing.run(
        descriptives,
        {"s": [1.5, 2.5, 1.5, 2.5], "nom": ["a", "a", None, None], "many": [1.0, 2.0, 3.0, 4.0], "sp": ["G1", "G1", "G2", "G2"]},
        {
            "variables": {"value": ["s", "nom", "many"], "types": ["scale", "nominal", "scale"]},
            "splitBy": {"value": "sp", "types": ["nominal"]},
            "frequencyTables": True,
            "frequencyTablesMaximumDistinctValues": 2,
        },
        record_stream=False,
    )
    stables = {t["id"]: t for t in _nodes_by_type(res_scale.document, "table")}
    assert "freq_0" in stables and stables["freq_0"]["title"] == "Frequencies for s"
    assert "freq_1" in stables and stables["freq_1"]["title"] == "Frequencies for nom"
    g2_nom_rows = [r for r in stables["freq_1"]["rows"] if r["factor"] == "G2"]
    assert g2_nom_rows[0]["valid_percent"] == "NaN" and g2_nom_rows[0]["cum_percent"] == "NaN"
    scalls = [c["content"] for c in _nodes_by_type(res_scale.document, "callout")]
    assert any("many has more than 2 distinct values and is omitted" in c for c in scalls)

    # All omitted -> dummy Frequencies table matching R
    res_all_omit = jasp.testing.run(
        descriptives,
        {"many": list(range(20))},
        {
            "variables": {"value": ["many"], "types": ["scale"]},
            "frequencyTables": True,
            "frequencyTablesMaximumDistinctValues": 5,
        },
        record_stream=False,
    )
    atables = {t["id"]: t for t in _nodes_by_type(res_all_omit.document, "table")}
    assert "freq_dummy" in atables and atables["freq_dummy"]["title"] == "Frequencies"
    assert any("more than 5 distinct values" in f["text"] for f in atables["freq_dummy"].get("footnotes", []))


def test_parity_ordinal_iqr_and_ordered_levels_and_split_missing() -> None:
    """Verify 1-based rank ordinal IQR, Enum/DictionaryArray order, split NA count, and PR #498 footnote."""
    import polars as pl

    # Reordered ordinal Enum: ['b', 'e', 'a', 'd', 'c'] -> ranks [1, 2, 3, 4, 5] -> IQR(type=3) = 4 - 1 = 3
    df_ord = pl.DataFrame(
        {
            "ord": pl.Series("ord", ["b", "e", "a", "d", "c"], dtype=pl.Enum(["b", "e", "a", "d", "c"])),
            "ord_int": pl.Series("ord_int", [1, 5, 10, 100, 1000], dtype=pl.Int64),
            "s_nan": pl.Series("s_nan", [1.0, float("nan"), 2.0, 2.0, 3.0]),
            "grp_split": pl.Series("grp_split", ["G1", "G1", None, "G2", "G2"]),
        }
    )
    res = jasp.testing.run(
        descriptives,
        df_ord,
        {
            "variables": {"value": ["ord", "ord_int", "s_nan"], "types": ["ordinal", "ordinal", "scale"]},
            "mode": True,
            "median": True,
            "iqr": True,
            "quartiles": True,
            "quantilesType": 3,
            "quantilesForEqualGroups": True,
            "quantilesForEqualGroupsNumber": 3,
            "percentiles": True,
            "percentileValues": "2, 5, 8",
            "boxPlot": True,
            "distributionPlots": True,
        },
        record_stream=False,
    )
    tables = {t["id"]: t for t in _nodes_by_type(res.document, "table")}
    main = tables["descriptives_main"]
    rows = {r["stat"]: r for r in main["rows"]}
    # Ordinal IQR falls back from quantilesType=7 to 3 (Q1=rank 1, Q3=rank 4 -> IQR=3); type=1 gives 4-2=2
    assert rows["IQR"]["c_0"] == 3 and isinstance(rows["IQR"]["c_0"], int)
    assert rows["IQR"]["c_1"] == 3 and isinstance(rows["IQR"]["c_1"], int)
    res_q7 = jasp.testing.run(
        descriptives,
        df_ord,
        {"variables": {"value": ["ord_int"], "types": ["ordinal"]}, "iqr": True},
        record_stream=False,
    )
    rows_q7 = {r["stat"]: r for r in {t["id"]: t for t in _nodes_by_type(res_q7.document, "table")}["descriptives_main"]["rows"]}
    assert rows_q7["IQR"]["c_0"] == 3 and isinstance(rows_q7["IQR"]["c_0"], int)
    res_q1 = jasp.testing.run(
        descriptives,
        df_ord,
        {"variables": {"value": ["ord_int"], "types": ["ordinal"]}, "iqr": True, "quantilesType": 1},
        record_stream=False,
    )
    rows_q1 = {r["stat"]: r for r in {t["id"]: t for t in _nodes_by_type(res_q1.document, "table")}["descriptives_main"]["rows"]}
    assert rows_q1["IQR"]["c_0"] == 2 and isinstance(rows_q1["IQR"]["c_0"], int)
    assert rows["Minimum"]["c_0"] == "b"
    assert rows["Maximum"]["c_0"] == "c"
    assert rows["33.33th percentile"]["c_0"] == "e"
    assert rows["66.67th percentile"]["c_0"] == "a"

    # PR #498 variable-specific multimodal footnote & NO unconditional nominal footnote
    fnotes = [f["text"] for f in main.get("footnotes", [])]
    assert not any("For nominal and ordinal variables, arithmetic mean" in t for t in fnotes)
    assert any("Multiple modes were detected in" in t and "ord" in t and "ord_int" in t for t in fnotes)

    # Split missing row exclusion footnote + Arrow dictionary order with unobserved level & NaN exclusion
    res_split = jasp.testing.run(
        descriptives,
        df_ord,
        {
            "variables": {"value": ["s_nan"], "types": ["scale"]},
            "splitBy": {"value": "grp_split", "types": ["nominal"]},
            "mean": True,
            "distributionPlots": True,
        },
        record_stream=False,
    )
    split_main = {t["id"]: t for t in _nodes_by_type(res_split.document, "table")}["descriptives_main"]
    assert any("Excluded 1 rows" in f["text"] for f in split_main.get("footnotes", []))

    # Enum/Arrow DictionaryArray level ordering + unobserved level preservation & NaN non-leakage
    df_enum_ord = pl.DataFrame(
        {"num_lbl": pl.Series("num_lbl", ["2", "10", "1"], dtype=pl.Enum(["10", "1", "2", "UNOBS"]))}
    )
    res_enum = jasp.testing.run(
        descriptives,
        df_enum_ord,
        {"variables": {"value": ["num_lbl"], "types": ["nominal"]}, "frequencyTables": True},
        record_stream=False,
    )
    efreq = {t["id"]: t for t in _nodes_by_type(res_enum.document, "table")}["freq_0"]["rows"]
    assert [r["level"] for r in efreq] == ["10", "1", "2", "UNOBS", "Missing", "Total"]
    assert "'NaN'" not in json.dumps(_nodes_by_type(res_split.document, "plot"))


def test_parity_pareto_categorical_count_and_association_edge_cases() -> None:
    """Verify paretoAddCountVariable with Categorical/Enum counts & association matrix guards."""
    import polars as pl

    df = pl.DataFrame(
        {
            "cat": pl.Series("cat", ["A", "B", "C", "D"], dtype=pl.Enum(["A", "B", "C", "D"])),
            "cnt_str_enum": pl.Series("cnt_str_enum", ["14", "10", "7", "6"], dtype=pl.Enum(["14", "10", "7", "6"])),
        }
    )
    res_p = jasp.testing.run(
        descriptives,
        df,
        {
            "variables": {"value": ["cat", "cnt_str_enum"], "types": ["nominal", "nominal"]},
            "paretoPlot": True,
            "paretoAddCountVariable": {"value": "cnt_str_enum", "types": ["nominal"]},
        },
        encoded=True,
        record_stream=False,
    )
    plots = _nodes_by_type(res_p.document, "plot")
    assert any(p["id"] == "pareto_0_0" for p in plots)
    # Count variable skipped from Pareto loop when >1 categorical variable
    assert not any(p["id"] == "pareto_1_0" for p in plots)

    # Association matrices: <=1 scale var emits nothing; complete.obs with 0 complete rows emits callout;
    # everything with all-NA col sets cor diag to 1.0 and emits footnote
    res_one = jasp.testing.run(
        descriptives,
        {"x": [1.0, 2.0, 3.0], "c": ["a", "b", "c"]},
        {"variables": {"value": ["x", "c"], "types": ["scale", "nominal"]}, "correlation": True, "covariance": True, "correlationPlots": True},
        record_stream=False,
    )
    assert not any(t["id"].startswith("assoc_") for t in _nodes_by_type(res_one.document, "table"))
    assert not any(p["id"].startswith("corr_mat") for p in _nodes_by_type(res_one.document, "plot"))

    res_0comp = jasp.testing.run(
        descriptives,
        {"a": [1.0, None, 3.0], "b": [None, 2.0, None]},
        {
            "variables": ["a", "b"],
            "correlation": True,
            "covariance": True,
            "associationMatrixUse": "complete.obs",
        },
        record_stream=False,
    )
    assert any("cannot be computed due to missing values" in c["content"] for c in _nodes_by_type(res_0comp.document, "callout"))

    res_ev = jasp.testing.run(
        descriptives,
        {"a": [1.0, 2.0, 3.0], "b_miss": [1.0, None, 3.0]},
        {
            "variables": ["a", "b_miss"],
            "correlation": True,
            "associationMatrixUse": "everything",
        },
        record_stream=False,
    )
    cor_tbl = {t["id"]: t for t in _nodes_by_type(res_ev.document, "table")}["assoc_correlation_0"]
    assert cor_tbl["rows"][1]["v_1"] == 1.0
    assert cor_tbl["rows"][0]["v_1"] == "NaN"
    assert any("Some associations cannot be computed due to missing values" in f["text"] for f in cor_tbl["footnotes"])

    # Invalid percentiles >100 emits error callout instead of silent drop
    res_bad_pct = jasp.testing.run(
        descriptives,
        {"a": [1.0, 2.0, 3.0]},
        {"variables": ["a"], "percentiles": True, "percentileValues": "25, 150"},
        record_stream=False,
    )
    assert any("all values should >=0 and <=100" in c["content"] for c in _nodes_by_type(res_bad_pct.document, "callout"))


def test_parity_plots_loess_qq_guards_and_palettes() -> None:
    """Verify Cleveland degree-2 LOESS vs R, Beta QQ bands, n<3 guards, heatmap mode tie-break, palettes."""
    from jasp_descriptives import plots
    import jasp_graphs as jg

    # 1) Cleveland degree=2 LOESS exact match with R loess(..., surface="direct", statistics="exact")
    lx = np.linspace(0.0, 10.0, 50)
    ly = np.sin(lx) + 0.2 * np.cos(2 * lx) + (((np.arange(1, 51) % 5) - 2) * 0.08)
    gx = np.array([0.5, 2.5, 5.0, 7.5, 9.5])
    fit, se, df = plots._loess_1d(lx, ly, gx, span=0.75)
    assert fit == pytest.approx([0.662897461193, 0.257725280835, -0.800371444601, 0.593689424912, 0.172212119060], rel=1e-10, abs=1e-10)
    assert se == pytest.approx([0.098379422469, 0.069346613310, 0.074403843164, 0.069346613310, 0.098379422469], rel=1e-10, abs=1e-10)
    assert df == pytest.approx(45.042667967557, rel=1e-10)

    # Large-n (>1000) sandwich SE path runs cleanly with finite SE and df
    lx_big = np.linspace(0.0, 10.0, 1100)
    ly_big = np.sin(lx_big) + 0.1 * np.cos(3 * lx_big)
    fit_b, se_b, df_b = plots._loess_1d(lx_big, ly_big, np.array([1.0, 5.0, 9.0]), span=0.75)
    assert np.all(np.isfinite(fit_b)) and np.all(np.isfinite(se_b)) and df_b > 0

    # 2) QQ plot Beta(i, n-i+1) order-statistic CI bands vs R qnorm(qbeta(...)) at n=10
    qq_spec = jg.qq_plot(np.arange(1.0, 11.0), ci_level=0.95).to_dict()
    ci_rows = sorted(
        next(v for v in qq_spec["datasets"].values() if isinstance(v, list) and v and "lo" in v[0] and "hi" in v[0]),
        key=lambda r: r["x"],
    )
    assert ci_rows[0]["lo"] == pytest.approx(-2.803370283422956, abs=1e-6)
    assert ci_rows[0]["hi"] == pytest.approx(-0.500114842516570, abs=1e-6)
    assert ci_rows[4]["lo"] == pytest.approx(-0.888685628541676, abs=1e-6)
    assert ci_rows[4]["hi"] == pytest.approx(0.636031097667226, abs=1e-6)

    # 3) Observation guards (<3 categorical dist/pie, per-group violin fallback, heatmap tie-break, palettes)
    res_tiny_cat = jasp.testing.run(
        descriptives,
        {"c": ["A", "B"]},
        {"variables": {"value": ["c"], "types": ["nominal"]}, "distributionPlots": True, "pieChart": True},
        record_stream=False,
    )
    calls = [c["content"] for c in _nodes_by_type(res_tiny_cat.document, "callout")]
    assert sum("fewer than 3 valid observations" in c for c in calls) == 2

    # Correlation matrix plot lower triangle has empty spacer panels ("") and upper has numeric labels
    res_corr_plot = jasp.testing.run(
        descriptives,
        _make_rich_dataset(40),
        {"variables": ["x", "y", "z"], "correlationPlots": True, "colorPalette": "ggplot2"},
        record_stream=False,
    )
    corr_p = next(p for p in _nodes_by_type(res_corr_plot.document, "plot") if p["id"] == "corr_mat_0")
    corr_rows = corr_p["spec"]["vconcat"]
    assert len(corr_rows) == 3
    # Lower triangle cells (row > col) are empty spacer mark_text panels; upper triangle (col > row) are layered scatter+OLS
    empty_ds_names = {
        k
        for k, v in corr_p["spec"]["datasets"].items()
        if isinstance(v, list) and v == [{"x": 0.5, "y": 0.5, "label": ""}]
    }
    assert empty_ds_names
    for r_i, row_spec in enumerate(corr_rows):
        cells = row_spec["hconcat"]
        assert len(cells) == 3
        for c_i, cell in enumerate(cells):
            if r_i > c_i:
                assert cell["data"]["name"] in empty_ds_names
            elif c_i > r_i:
                assert "layer" in cell

    # Heatmap mode discrete tie-break uses canonical order (first in value_order; sorted if omitted)
    hm = plots.tile_heatmap_chart(
        ["X1", "X1", "X1", "X1"],
        ["Y1", "Y1", "Y1", "Y1"],
        ["B", "B", "A", "A"],
        x_label="X",
        y_label="Y",
        value_label="V",
        is_scale=False,
        stat="mode",
        value_order=["B", "A"],
    )
    hm_rows = next(v for v in hm.to_dict()["datasets"].values() if isinstance(v, list) and v and "value" in v[0])
    assert hm_rows[0]["value"] == "B"
    hm_sorted = plots.tile_heatmap_chart(
        ["X1", "X1", "X1", "X1"],
        ["Y1", "Y1", "Y1", "Y1"],
        ["B", "B", "A", "A"],
        is_scale=False,
        stat="mode",
    )
    hm_sorted_rows = next(v for v in hm_sorted.to_dict()["datasets"].values() if isinstance(v, list) and v and "value" in v[0])
    assert hm_sorted_rows[0]["value"] == "A"

    # Palette wiring: colorblind uses canonical Okabe-Ito (#E69F00); viridis uses canonical viridis (#440154)
    sc_default = plots.scatter_plot_chart(
        np.array([1.0, 2.0, 3.0]),
        np.array([1.0, 2.0, 3.0]),
        x_label="X",
        y_label="Y",
        groups=["A", "B", "A"],
        color_palette="colorblind",
    ).to_dict()
    sc_vir = plots.scatter_plot_chart(
        np.array([1.0, 2.0, 3.0]),
        np.array([1.0, 2.0, 3.0]),
        x_label="X",
        y_label="Y",
        groups=["A", "B", "A"],
        color_palette="viridis",
    ).to_dict()
    assert "#E69F00" in json.dumps(sc_default)
    assert "#440154" not in json.dumps(sc_default)
    assert "#440154" in json.dumps(sc_vir)

    # D11 encoded=True: zero JASP token leakage across tables, footnotes, callouts, and plots
    res_enc = jasp.testing.run(
        descriptives,
        {
            "Score": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
            "Group": ["G1", "G1", "G1", "G2", "G2", None],
        },
        {
            "variables": ["Score"],
            "splitBy": {"value": "Group", "types": ["nominal"]},
            "meanCi": True,
            "meanCiMethod": "bootstrap",
            "meanCiBootstrapSamples": 50,
            "mode": True,
            "scatterPlot": True,
            "distributionPlots": True,
        },
        encoded=True,
        record_stream=False,
    )
    dumped = json.dumps(res_enc.document.model_dump())
    assert "__end" not in dumped and "JaspColumn_" not in dumped
    assert "Score" in dumped and "Group" in dumped


def test_desc_py_p1_1_transposed_mixed_table_preserves_float_precision() -> None:
    """Desc-Py-P1-1: Scale rows in mixed transposed tables preserve full float precision."""
    data = {
        "tiny": [0.00010, 0.00012, 0.00014, 0.00016, 0.00018, 0.00020],
        "cat": ["Apple", "Apple", "Banana", "Banana", "Apple", "Cherry"],
    }
    res = jasp.testing.run(
        descriptives,
        data,
        {
            "variables": {"value": ["tiny", "cat"], "types": ["scale", "nominal"]},
            "descriptivesTableTransposed": True,
            "mode": True,
            "median": True,
            "min": True,
            "max": True,
            "quartiles": True,
        },
        record_stream=False,
    )
    tbl = res.table("descriptives_main")
    by_var = {r["variable"]: r for r in tbl.rows}
    tiny_row = by_var["tiny"]
    cat_row = by_var["cat"]

    # Scale row must emit full-precision floats, never truncated "0.000" strings
    for key, expected in [
        ("min", 0.00010),
        ("median", 0.00015),
        ("max", 0.00020),
        ("q1", 0.000125),
        ("q3", 0.000175),
    ]:
        val = tiny_row[key]
        assert isinstance(val, float), f"Expected float for tiny[{key}], got {val!r}"
        assert math.isclose(val, expected, rel_tol=1e-9, abs_tol=1e-12)
    assert isinstance(tiny_row["mode"], float) and tiny_row["mode"] > 0.0

    # Nominal row still reports string category mode
    assert cat_row["mode"] == "Apple"


def test_descriptives_declarative_column_constraints() -> None:
    """Declarative splitBy constraints accept filtered Enum with 2 observed levels and reject 1 or >256 levels."""
    enum5 = pl.Enum(["S1", "S2", "S3", "S4", "S5"])
    df_ok = pl.DataFrame(
        {
            "x": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
            "grp": pl.Series("grp", ["S2", "S2", "S2", "S4", "S4", "S4"], dtype=enum5),
        }
    )
    res_ok = jasp.testing.run(
        descriptives,
        df_ok,
        {"variables": ["x"], "splitBy": "grp"},
        record_stream=False,
    )
    assert res_ok.document.status == "complete"

    # 1 observed level -> OptionValidationError(option="splitBy", code="min_levels")
    df_one = pl.DataFrame(
        {
            "x": [1.0, 2.0, 3.0],
            "grp": pl.Series("grp", ["S2", "S2", "S2"], dtype=enum5),
        }
    )
    with pytest.raises(jasp.OptionValidationError) as exc_min:
        jasp.testing.run(descriptives, df_one, {"variables": ["x"], "splitBy": "grp"}, record_stream=False)
    assert exc_min.value.errors[0].option == "splitBy"
    assert exc_min.value.errors[0].code == "min_levels"

    # 257 observed levels -> OptionValidationError(option="splitBy", code="max_levels")
    df_many = pl.DataFrame(
        {
            "x": [float(i) for i in range(257)],
            "grp": [f"G{i}" for i in range(257)],
        }
    )
    with pytest.raises(jasp.OptionValidationError) as exc_max:
        jasp.testing.run(descriptives, df_many, {"variables": ["x"], "splitBy": "grp"}, record_stream=False)
    assert exc_max.value.errors[0].option == "splitBy"
    assert exc_max.value.errors[0].code == "max_levels"


def test_descriptives_unstructured_text_fast_path_and_explicit_nominal_cast() -> None:
    """Unstructured `pl.String` columns report Valid/Missing via Polars without factorizing,
    skip categorical-only Mode/Frequency/Plots, and still compute them when explicitly cast to `nominal`."""
    df = pl.DataFrame(
        {
            "score": [1.0, 2.0, 3.0, None, 5.0],
            "notes": pl.Series("notes", ["alpha", "beta", "alpha", None, "gamma"], dtype=pl.String),
            "grp": pl.Series("grp", ["A", "A", "B", "B", "B"], dtype=pl.Enum(["A", "B"])),
        }
    )

    # 1. Default unstructured: Valid=4, Missing=1, Mode/Mean/SD/Min/Max blank, zero freq tables or plots for `notes`
    res_unstr = jasp.testing.run(
        descriptives,
        df,
        {
            "variables": {"value": ["score", "notes", "grp"], "types": ["scale", "unstructured", "nominal"]},
            "descriptivesTableTransposed": True,
            "valid": True,
            "missing": True,
            "mode": True,
            "meanArithmetic": True,
            "frequencyTables": True,
            "distributionPlots": True,
            "dotPlot": True,
            "pieChart": True,
        },
        record_stream=False,
    )
    assert res_unstr.document.status == "complete"
    stats_tbl = res_unstr.table("descriptives_main")
    by_var = {r["variable"]: r for r in stats_tbl.rows}
    assert by_var["notes"]["valid"] == 4
    assert by_var["notes"]["missing"] == 1
    assert by_var["notes"]["mode"] is None
    assert by_var["notes"]["mean"] is None
    assert by_var["grp"]["mode"] == "B"

    all_tables = {t["id"]: t for t in _nodes_by_type(res_unstr.document, "table")}
    all_plots = _nodes_by_type(res_unstr.document, "plot")
    assert "freq_2" in all_tables  # grp (index 2, nominal)
    assert "freq_1" not in all_tables  # notes (index 1, unstructured)
    assert not any("notes" in str(p.get("title", "")) for p in all_plots)

    # 2. Explicit user cast `notes` -> `nominal`: Mode ("alpha") & Frequency table ARE computed
    res_cast = jasp.testing.run(
        descriptives,
        df,
        {
            "variables": {"value": ["notes"], "types": ["nominal"]},
            "descriptivesTableTransposed": True,
            "valid": True,
            "missing": True,
            "mode": True,
            "frequencyTables": True,
        },
        record_stream=False,
    )
    assert res_cast.document.status == "complete"
    cast_tbl = res_cast.table("descriptives_main")
    assert cast_tbl.rows[0]["valid"] == 4
    assert cast_tbl.rows[0]["missing"] == 1
    assert cast_tbl.rows[0]["mode"] == "alpha"
    cast_tables = {t["id"]: t for t in _nodes_by_type(res_cast.document, "table")}
    assert "freq_0" in cast_tables


def test_p0_violin_boxplot_per_group_detail_uncolored() -> None:
    """Multi-group violin boxplot with boxPlotColourPalette=False encodes detail='group' so violins never bridge."""
    rng = np.random.default_rng(114)
    n_per = 25
    df = pl.DataFrame(
        {
            "Response (ms)": np.concatenate([rng.normal(268.0, 15.0, n_per), rng.normal(239.0, 14.0, n_per)]).tolist(),
            "Arm (\u03b1/\u03b2)": pl.Series(
                "Arm (\u03b1/\u03b2)",
                ["Zebra"] * n_per + ["Alpha"] * n_per,
                dtype=pl.Enum(["Zebra", "Alpha"]),
            ),
        }
    )
    res = jasp.testing.run(
        descriptives,
        df,
        {
            "variables": ["Response (ms)"],
            "splitBy": "Arm (\u03b1/\u03b2)",
            "boxPlot": True,
            "boxPlotBoxPlot": True,
            "boxPlotViolin": True,
            "boxPlotColourPalette": False,
        },
        record_stream=False,
    )
    assert res.document.status == "complete"
    box_node = next(p for p in _nodes_by_type(res.document, "plot") if p["id"].startswith("box_"))
    layers = box_node["spec"]["layer"]
    area_layers = [
        ly for ly in layers
        if (ly["mark"]["type"] if isinstance(ly["mark"], dict) else ly["mark"]) == "area"
    ]
    assert len(area_layers) == 1
    enc = area_layers[0]["encoding"]
    assert enc["detail"]["field"] == "group"
    assert enc["detail"]["type"] == "nominal"
    assert "Zebra" in enc["x"]["axis"]["labelExpr"] and "Alpha" in enc["x"]["axis"]["labelExpr"]


def test_p0_dot_plot_no_clipping_and_clean_y_axis() -> None:
    """Continuous and categorical dot plots pad y-domain above max stack and suppress the bare y-axis line."""
    rng = np.random.default_rng(104)
    df = pl.DataFrame(
        {
            "x": rng.normal(15.0, 3.0, 60).tolist(),
            "strata": pl.Series(
                "strata",
                ["West"] * 30 + ["East"] * 30,
                dtype=pl.Enum(["West", "East"]),
            ),
        }
    )
    res = jasp.testing.run(
        descriptives,
        df,
        {"variables": ["x", "strata"], "dotPlot": True},
        record_stream=False,
    )
    assert res.document.status == "complete"
    dot_plots = [p for p in _nodes_by_type(res.document, "plot") if p["id"].startswith("dot_")]
    assert len(dot_plots) == 2

    # Continuous dot plot (x)
    spec_x = dot_plots[0]["spec"]
    rows_x = next(iter(spec_x["datasets"].values()))
    max_x = max(r["stack"] for r in rows_x)
    y_enc_x = spec_x["encoding"]["y"]
    assert y_enc_x["axis"] is None
    assert y_enc_x["scale"]["domain"][0] == 0.0
    assert y_enc_x["scale"]["domain"][1] > max_x

    # Categorical dot plot (strata)
    spec_s = dot_plots[1]["spec"]
    rows_s = next(iter(spec_s["datasets"].values()))
    max_s = max(r["stack"] for r in rows_s)
    assert max_s == 30
    y_enc_s = spec_s["encoding"]["y"]
    assert y_enc_s["axis"] is None
    assert y_enc_s["scale"]["domain"][0] == 0.0
    assert y_enc_s["scale"]["domain"][1] > max_s
    assert spec_s["encoding"]["x"]["sort"] == ["West", "East"]
    assert spec_s["encoding"]["x"]["axis"]["labelAngle"] == 0


def test_p1_visual_parity_heatmap_pareto_likert() -> None:
    """Regression suite for Descriptives P1 plot fixes (viridis contrast, dual-axis Pareto, Likert)."""
    df = pl.DataFrame(
        {
            "val": [0.0, 0.25, 0.85, 1.0],
            "row_c": pl.Series("row_c", ["R1", "R1", "R2", "R2"], dtype=pl.Enum(["R1", "R2"])),
            "col_c": pl.Series("col_c", ["C1", "C2", "C1", "C2"], dtype=pl.Enum(["C1", "C2"])),
            "cat": pl.Series("cat", ["A", "A", "B", "C"], dtype=pl.Enum(["A", "B", "C"])),
            "lik": pl.Series("lik", ["1", "2", "3", "2"], dtype=pl.Enum(["1", "2", "3"])),
        }
    )

    # 1. Heatmap with viridis palette: dark low cells get white text, bright high cells get dark text
    r_hm = jasp.testing.run(
        descriptives,
        df,
        {
            "variables": ["val"],
            "heatmapPlot": True,
            "heatmapHorizontalAxis": "col_c",
            "heatmapVerticalAxis": "row_c",
            "heatmapDisplayValue": True,
            "colorPalette": "viridis",
        },
        record_stream=False,
    )
    hm_spec = next(p["spec"] for p in _nodes_by_type(r_hm.document, "plot") if p["id"].startswith("heat_"))
    assert hm_spec.get("resolve", {}).get("scale", {}).get("color") == "independent"
    hm_rows = next(iter(hm_spec["datasets"].values()))
    by_val = {round(float(r["value"]), 2): r["text_color"] for r in hm_rows}
    assert by_val[0.0] == "#ffffff"
    assert by_val[0.25] == "#ffffff"
    assert by_val[0.85] == "#0f172a"
    assert by_val[1.0] == "#0f172a"

    # 2. Pareto plot: dual independent y-axes (Counts + Percentage (%) right axis) and unclipped points
    r_par = jasp.testing.run(
        descriptives,
        df,
        {
            "variables": {"value": ["cat"], "types": ["nominal"]},
            "paretoPlot": True,
            "paretoPlotRule": True,
            "paretoPlotRuleCi": 80,
        },
        record_stream=False,
    )
    par_spec = next(p["spec"] for p in _nodes_by_type(r_par.document, "plot") if p["id"].startswith("pareto_"))
    assert par_spec["resolve"]["scale"]["y"] == "independent"
    par_json = json.dumps(par_spec)
    assert '"Counts"' in par_json and '"Percentage (%)"' in par_json and '"right"' in par_json
    # Flatten top-level + nested right-axis layers to inspect point clip=False
    flat_par: list[dict[str, Any]] = []
    for ly in par_spec["layer"]:
        flat_par.extend(ly["layer"] if "layer" in ly else [ly])
    pt_layers = [
        ly for ly in flat_par
        if (ly["mark"]["type"] if isinstance(ly["mark"], dict) else ly["mark"]) == "point"
    ]
    assert pt_layers and pt_layers[0]["mark"].get("clip") is False

    # 3. Likert plot: dashed zero rule is Layer 0 BEHIND opaque bars, with symmetric positive ticks
    r_lik = jasp.testing.run(
        descriptives,
        df,
        {
            "variables": {"value": ["lik"], "types": ["ordinal"]},
            "likertPlot": True,
            "likertPlotAssumeVariablesSameLevel": True,
        },
        record_stream=False,
    )
    lik_spec = next(p["spec"] for p in _nodes_by_type(r_lik.document, "plot") if p["id"].startswith("likert_"))
    lik_layers = lik_spec["layer"]
    first_mark = lik_layers[0]["mark"]["type"] if isinstance(lik_layers[0]["mark"], dict) else lik_layers[0]["mark"]
    assert first_mark == "rule", "Zero line rule must be Layer 0 behind bars"
    bar_layers = [
        ly for ly in lik_layers
        if (ly["mark"]["type"] if isinstance(ly["mark"], dict) else ly["mark"]) == "bar"
    ]
    assert bar_layers and bar_layers[0]["mark"].get("opacity") == 1.0
    x_axis = bar_layers[0]["encoding"]["x"]["axis"]
    assert x_axis["values"] == [-100, -50, 0, 50, 100]
    assert x_axis["labelExpr"] == "abs(datum.value)"


def test_wave7_descriptives_smooth_scatter_loess_domain_and_dark_ribbon() -> None:
    """Wave 7 P1 fix: degree-2 LOESS parity, nice padded y-domain enclosing outliers, Dark-safe CI ribbon."""
    rng = np.random.default_rng(714)
    x_a = np.linspace(210.0, 267.0, 25)
    y_a = 28.0 - 0.015 * (x_a - 250.0) ** 2 + rng.normal(0.0, 2.0, size=25)
    y_a[2] = 9.4  # Low point that previously sat below y=10 axis spine
    x_z = np.linspace(240.0, 300.0, 25)
    y_z = 22.0 + 0.05 * (x_z - 240.0) + rng.normal(0.0, 2.0, size=25)
    df = pl.DataFrame(
        {
            "Response (ms)": np.concatenate([x_a, x_z]),
            "Pre-Test \u03bc": np.concatenate([y_a, y_z]),
            "Arm (\u03b1/\u03b2)": pl.Series(["Alpha"] * 25 + ["Zebra"] * 25, dtype=pl.Enum(["Zebra", "Alpha"])),
        }
    )
    res = jasp.testing.run(
        descriptives,
        df,
        {
            "variables": ["Response (ms)", "Pre-Test \u03bc"],
            "splitBy": {"value": "Arm (\u03b1/\u03b2)", "types": ["nominal"]},
            "scatterPlot": True,
            "scatterPlotRegressionLine": True,
            "scatterPlotRegressionLineType": "smooth",
            "scatterPlotRegressionLineCi": True,
            "scatterPlotGraphTypeAbove": "histogram",
            "scatterPlotGraphTypeRight": "none",
            "scatterPlotLegend": False,
        },
        record_stream=False,
    )
    spec = next(p["spec"] for p in _nodes_by_type(res.document, "plot") if p["id"].startswith("scat_"))
    top_x_sc = spec["vconcat"][0]["encoding"]["x"]["scale"]
    main_layers = spec["vconcat"][1]["layer"]
    ribbon = main_layers[0]
    pts = main_layers[1]
    assert top_x_sc == pts["encoding"]["x"]["scale"]
    assert top_x_sc.get("nice") is True
    y_sc = pts["encoding"]["y"]["scale"]
    assert y_sc.get("nice") is True
    assert y_sc["domain"][0] < 9.4
    assert ribbon["mark"]["type"] == "area"
    assert ribbon["mark"]["opacity"] >= 0.28
    # Factor order preserved
    assert pts["encoding"]["color"]["sort"] == ["Zebra", "Alpha"]





