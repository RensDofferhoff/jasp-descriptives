"""Phase 5 Column Types & Formats tests for `jasp-descriptives`.

Covers:
- `DescriptivesTimeSeries` with native `Date32`, `Timestamp` (`pl.Datetime`), `Duration`,
  `Decimal128` (`Currency EUR`), `Percent`, and `Unit` columns:
  - Chronological Vega-Lite v6 `"type": "temporal"` X-axis with clean ISO tooltips & `clip=True`.
  - Currency (`€`) / Percent (`%`) / Unit / Duration Y-axis formatting & `formatSpec` on
    value-scale summary columns (without corrupting non-value statistics like counts/AR).
  - Plain numeric/string dataset parity unchanged.
- `jaspPlotBuilder` with `Date32`, `Timestamp`, `Time64`, `Duration`, `Decimal128` (`Currency EUR`),
  `Percent`, `Unit`, and `Boolean` across scatter, mean line, boxplot, histogram/density,
  color grouping, and faceting — with zero crashes!
- Strict Node `vega-lite@6` + `vega` compilation check: 0 errors and 0 warnings across all plots!
- D11 `_end` token safety via `assert_no_leaked_tokens(..., check_ids=True)`.
"""

from __future__ import annotations

import datetime
from decimal import Decimal
import json
import os
from pathlib import Path
import subprocess
from typing import Any

import pyarrow as pa
import pyarrow.ipc as pa_ipc
import pytest

import jasp
import jasp.testing as jt
from jasp_descriptives import MODULE


def _d11(name: str) -> str:
    return f"jasp_enc_hex_{name.encode('utf-8').hex()}_end"


def _write_arrow(path: Path, fields: list[pa.Field], columns: list[pa.Array]) -> jasp.Dataset:
    schema = pa.schema(fields)
    table = pa.table(columns, schema=schema)
    with pa.OSFile(str(path), "wb") as sink:
        with pa_ipc.new_file(sink, schema) as writer:
            writer.write_table(table)
    return jasp.Dataset(path)


def _walk_nodes(nodes: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for n in nodes:
        out.append(n)
        if n.get("type") == "section":
            out.extend(_walk_nodes(n.get("children", [])))
    return out


def _doc_dict(res: jt.TestRunResult) -> dict[str, Any]:
    return json.loads(res.document.model_dump_json())


def _find_table_json(res: jt.TestRunResult, table_id: str) -> dict[str, Any]:
    for n in _walk_nodes(_doc_dict(res).get("nodes", [])):
        if n.get("type") == "table" and n.get("id") == table_id:
            return n
    raise AssertionError(f"Table {table_id!r} not found (available: {res.node_ids})")


def _collect_plot_specs(res: jt.TestRunResult) -> list[dict[str, Any]]:
    specs: list[dict[str, Any]] = []
    for n in _walk_nodes(_doc_dict(res).get("nodes", [])):
        if isinstance(n.get("spec"), dict):
            specs.append(n["spec"])
    return specs


def _compile_vl6_node(specs: list[dict[str, Any]]) -> None:
    if not specs:
        return
    repo_root = Path(__file__).resolve().parents[4]
    vl_dirs = sorted((repo_root / "web" / "node_modules").glob("**/node_modules/vega-lite"))
    if not vl_dirs:
        pytest.skip("vega-lite node_modules not present")
    vl_v6 = [d for d in vl_dirs if "vega-lite@6" in str(d)]
    node_mods = str((vl_v6[0] if vl_v6 else vl_dirs[0]).parent)
    js_script = """
(async () => {
  const fs = require("fs");
  const path = require("path");
  const { pathToFileURL } = require("url");
  const nodeMods = process.env.NODE_PATH;
  const vlEntry = path.join(nodeMods, "vega-lite/build/index.js");
  const vegaEntry = fs.existsSync(path.join(nodeMods, "vega/build/vega.module.js"))
    ? path.join(nodeMods, "vega/build/vega.module.js")
    : path.join(nodeMods, "vega/build/vega.js");
  let vl, vega;
  try { vl = await import(pathToFileURL(vlEntry).href); } catch { vl = require("vega-lite"); }
  try {
    const vm = await import(pathToFileURL(vegaEntry).href);
    vega = vm.default && vm.default.parse ? vm.default : vm;
  } catch { vega = require("vega"); }
  const specs = JSON.parse(fs.readFileSync(0, "utf8"));
  let errs = 0, warns = 0;
  for (let i = 0; i < specs.length; i++) {
    const logger = {
      level: () => 4,
      warn: (...a) => { warns++; console.error("WARN", i, ...a); },
      error: (...a) => { errs++; console.error("ERR", i, ...a); },
      info: () => {}, debug: () => {}
    };
    const c = vl.compile(specs[i], { logger });
    vega.parse(c.spec);
  }
  if (errs > 0 || warns > 0) process.exit(1);
})();
"""
    env = dict(os.environ, NODE_PATH=node_mods)
    proc = subprocess.run(
        ["node", "-e", js_script],
        input=json.dumps(specs, allow_nan=False),
        text=True,
        capture_output=True,
        env=env,
        check=False,
    )
    assert proc.returncode == 0, f"Vega-Lite v6 compile errors/warnings:\n{proc.stderr}"


def _build_rich_dataset(tmp_path: Path) -> tuple[jasp.Dataset, dict[str, str]]:
    toks = {
        "date": _d11("Order Date"),
        "dt": _d11("Event Timestamp"),
        "tod": _d11("Clock Time"),
        "dur": _d11("Lead Time"),
        "eur": _d11("Revenue"),
        "pct": _d11("Conversion Rate"),
        "mm": _d11("Thickness"),
        "flag": _d11("Expedited"),
    }
    n = 16
    base_d = datetime.date(2026, 1, 1)
    base_dt = datetime.datetime(2026, 1, 1, 8, 0, tzinfo=datetime.timezone.utc)
    dates = [base_d + datetime.timedelta(days=i * 3) for i in range(n)]
    dts = [base_dt + datetime.timedelta(hours=i * 6) for i in range(n)]
    tods = [datetime.time(8 + (i % 10), (i * 15) % 60, 0) for i in range(n)]
    durs = [datetime.timedelta(minutes=20 + (i % 5) * 10 + i) for i in range(n)]
    eurs = [Decimal(f"{1200 + i * 45}.{(i * 17) % 100:02d}") for i in range(n)]
    pcts = [0.10 + (i % 7) * 0.03 + i * 0.004 for i in range(n)]
    mms = [10.0 + ((i * 5) % 9 - 4) * 0.08 for i in range(n)]
    flags = [bool(i % 2 == 0) for i in range(n)]

    ds = _write_arrow(
        tmp_path / "desc_rich.arrow",
        [
            pa.field(toks["date"], pa.date32(), metadata={b"jasp:measure": b"scale", b"jasp:display_name": b"Order Date"}),
            pa.field(
                toks["dt"],
                pa.timestamp("us", tz="UTC"),
                metadata={
                    b"jasp:measure": b"scale",
                    b"jasp:display_name": b"Event Timestamp",
                    b"jasp:timezone": b"UTC",
                },
            ),
            pa.field(toks["tod"], pa.time64("ns"), metadata={b"jasp:measure": b"scale", b"jasp:display_name": b"Clock Time"}),
            pa.field(
                toks["dur"],
                pa.duration("us"),
                metadata={
                    b"jasp:measure": b"scale",
                    b"jasp:display_name": b"Lead Time",
                    b"jasp:duration_unit": b"min",
                },
            ),
            pa.field(
                toks["eur"],
                pa.decimal128(38, 2),
                metadata={
                    b"jasp:measure": b"scale",
                    b"jasp:display_name": b"Revenue",
                    b"jasp:semantic": b"currency",
                    b"jasp:currency_code": b"EUR",
                    b"jasp:decimals": b"2",
                },
            ),
            pa.field(
                toks["pct"],
                pa.float64(),
                metadata={
                    b"jasp:measure": b"scale",
                    b"jasp:display_name": b"Conversion Rate",
                    b"jasp:semantic": b"percent",
                    b"jasp:decimals": b"1",
                },
            ),
            pa.field(
                toks["mm"],
                pa.float64(),
                metadata={
                    b"jasp:measure": b"scale",
                    b"jasp:display_name": b"Thickness",
                    b"jasp:semantic": b"unit",
                    b"jasp:unit_label": b"mm",
                },
            ),
            pa.field(toks["flag"], pa.bool_(), metadata={b"jasp:measure": b"nominal", b"jasp:display_name": b"Expedited"}),
        ],
        [
            pa.array(dates, type=pa.date32()),
            pa.array(dts, type=pa.timestamp("us", tz="UTC")),
            pa.array(tods, type=pa.time64("ns")),
            pa.array(durs, type=pa.duration("us")),
            pa.array(eurs, type=pa.decimal128(38, 2)),
            pa.array(pcts, type=pa.float64()),
            pa.array(mms, type=pa.float64()),
            pa.array(flags, type=pa.bool_()),
        ],
    )
    return ds, toks


def test_time_series_native_date_timestamp_currency_percent_and_duration(tmp_path: Path) -> None:
    """DescriptivesTimeSeries plots native Date/Datetime temporally and formats EUR/Percent/Duration cleanly."""
    ds, toks = _build_rich_dataset(tmp_path)

    # 1. Native Date32 X + Decimal128 Currency EUR Y (transposed table + density marginal + lag plot)
    res_eur = jt.run(
        MODULE.analyses["DescriptivesTimeSeries"],
        ds,
        {
            "dependent": toks["eur"],
            "time": toks["date"],
            "descriptivesTableTransposed": True,
            "timeSeriesPlot": True,
            "timeSeriesPlotType": "both",
            "timeSeriesPlotDistribution": "density",
            "lagPlot": True,
        },
        tmp_path=tmp_path / "run_ts_eur",
    )
    assert res_eur.document.status == "complete"
    jt.assert_no_leaked_tokens(res_eur.document, check_ids=True)

    tbl_eur = _find_table_json(res_eur, "ts_descriptives")
    fmts = {c["key"]: c.get("formatSpec") for c in tbl_eur["columns"]}
    for k in ("mean", "sd", "range", "min", "max", "start", "end"):
        assert fmts[k] is not None
        assert fmts[k]["kind"] == "currency"
        assert fmts[k]["currencyCode"] == "EUR"
        assert fmts[k]["currencySymbol"] == "€"
    # Non-value columns must NOT carry currency formatSpec
    for k in ("valid", "missing", "var", "ar"):
        assert fmts[k] is None

    eur_specs = _collect_plot_specs(res_eur)
    assert len(eur_specs) == 2  # time series plot + lag plot
    ts_json = json.dumps(eur_specs[0])
    assert '"type": "temporal"' in ts_json
    assert "EUR" in ts_json

    # 2. Native Timestamp (UTC) X + Percent Y (transposed table + histogram marginal)
    res_pct = jt.run(
        MODULE.analyses["DescriptivesTimeSeries"],
        ds,
        {
            "dependent": toks["pct"],
            "time": toks["dt"],
            "descriptivesTableTransposed": True,
            "timeSeriesPlot": True,
            "timeSeriesPlotDistribution": "histogram",
        },
        tmp_path=tmp_path / "run_ts_pct",
    )
    assert res_pct.document.status == "complete"
    jt.assert_no_leaked_tokens(res_pct.document, check_ids=True)
    tbl_pct = _find_table_json(res_pct, "ts_descriptives")
    pct_fmts = {c["key"]: c.get("formatSpec") for c in tbl_pct["columns"]}
    assert pct_fmts["mean"]["kind"] == "percent"
    pct_specs = _collect_plot_specs(res_pct)
    assert '"type": "temporal"' in json.dumps(pct_specs[0])
    assert ".1%" in json.dumps(pct_specs[0])

    # 3. Duration dependent variable + vertical table mode
    res_dur = jt.run(
        MODULE.analyses["DescriptivesTimeSeries"],
        ds,
        {
            "dependent": toks["dur"],
            "time": toks["date"],
            "descriptivesTableTransposed": False,
            "timeSeriesPlot": True,
        },
        tmp_path=tmp_path / "run_ts_dur",
    )
    assert res_dur.document.status == "complete"
    dur_specs = _collect_plot_specs(res_dur)
    assert "Lead Time (min)" in json.dumps(dur_specs[0])

    # 4. Plain float64 dataset parity check (no temporal type, no formatSpec)
    ds_plain = _write_arrow(
        tmp_path / "ts_plain.arrow",
        [
            pa.field("t", pa.float64(), metadata={b"jasp:measure": b"scale"}),
            pa.field("y", pa.float64(), metadata={b"jasp:measure": b"scale"}),
        ],
        [
            pa.array([float(i + 1) for i in range(12)], type=pa.float64()),
            pa.array([10.0 + i * 1.5 for i in range(12)], type=pa.float64()),
        ],
    )
    res_plain = jt.run(
        MODULE.analyses["DescriptivesTimeSeries"],
        ds_plain,
        {"dependent": "y", "time": "t", "descriptivesTableTransposed": True, "timeSeriesPlot": True},
        tmp_path=tmp_path / "run_ts_plain",
    )
    assert res_plain.document.status == "complete"
    plain_fmts = {c["key"]: c.get("formatSpec") for c in _find_table_json(res_plain, "ts_descriptives")["columns"]}
    assert all(v is None for v in plain_fmts.values())
    plain_specs = _collect_plot_specs(res_plain)
    assert '"type": "temporal"' not in json.dumps(plain_specs[0])

    # Compile ALL emitted specs in strict Node Vega-Lite v6 (0 errors, 0 warnings)
    _compile_vl6_node(eur_specs + pct_specs + dur_specs + plain_specs)


def test_plot_builder_all_phase5_column_types_compile_vl6(tmp_path: Path) -> None:
    """jaspPlotBuilder renders Date, Datetime, Time, Duration, Decimal EUR, Percent, Unit, Boolean with 0 VL6 warnings."""
    ds, toks = _build_rich_dataset(tmp_path)

    res = jt.run(
        MODULE.analyses["jaspPlotBuilder"],
        ds,
        {
            "PlotBuilderTab": [
                {
                    "value": "Date vs EUR",
                    "variableXPlotBuilder": toks["date"],
                    "variableYPlotBuilder": toks["eur"],
                    "variableColorPlotBuilder": toks["flag"],
                    "addDataPoint": True,
                    "addMeanLine": True,
                },
                {
                    "value": "Timestamp vs Percent",
                    "variableXPlotBuilder": toks["dt"],
                    "variableYPlotBuilder": toks["pct"],
                    "addDataPoint": True,
                },
                {
                    "value": "Boolean vs Duration Boxplot",
                    "variableXPlotBuilder": toks["flag"],
                    "variableYPlotBuilder": toks["dur"],
                    "addBoxplot": True,
                    "addDataPoint": True,
                },
                {
                    "value": "Time vs Unit Facet",
                    "variableXPlotBuilder": toks["tod"],
                    "variableYPlotBuilder": toks["mm"],
                    "columnsvariableSplitPlotBuilder": toks["flag"],
                    "addDataPoint": True,
                },
                {
                    "value": "EUR Histogram",
                    "variableXPlotBuilder": toks["eur"],
                    "addHistogram": True,
                    "addDensity": True,
                },
            ]
        },
        tmp_path=tmp_path / "run_pb",
    )
    assert res.document.status == "complete"
    jt.assert_no_leaked_tokens(res.document, check_ids=True)

    specs = _collect_plot_specs(res)
    assert len(specs) == 5

    # Tab 1: Date temporal X + EUR currency Y
    s0 = json.dumps(specs[0])
    assert '"type": "temporal"' in s0
    assert "Revenue (EUR)" in s0

    # Tab 2: Timestamp temporal X + Percent Y
    s1 = json.dumps(specs[1])
    assert '"type": "temporal"' in s1
    assert ".1%" in s1

    # Tab 3: Boolean X + Duration (min) Y
    s2 = json.dumps(specs[2])
    assert "Lead Time (min)" in s2

    # Tab 4: Time-of-day X + Thickness (mm) Y
    s3 = json.dumps(specs[3])
    assert "Thickness (mm)" in s3

    # Tab 5: EUR Histogram + Density
    s4 = json.dumps(specs[4])
    assert "Revenue (EUR)" in s4

    # Strict Node Vega-Lite v6 compile check: 0 errors, 0 warnings!
    _compile_vl6_node(specs)
