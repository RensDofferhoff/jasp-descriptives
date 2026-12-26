"""NEO JASP Plot Builder (`jaspPlotBuilder`) — full multi-tab interactive Vega-Lite v6 port."""

from __future__ import annotations

import itertools
import json
import math
from typing import Any, Literal, Sequence

import altair as alt
import numpy as np
import polars as pl
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator
from scipy import stats as sp_stats

import jasp
import jasp_graphs as jg
from jasp_stats import r_quantile

from ._common import (
    coerce_bool,
    coerce_float,
    coerce_int,
    coerce_optional_float,
    coerce_single_str,
    coerce_str_list,
    discrete_color_scale,
    epoch_seconds_to_iso_utc,
    extract_qml_types,
    fit_smoother_1d,
    is_numeric_column,
    is_temporal_column,
    ordered_levels_for_col,
    parse_csv_str_list,
    parse_r_numeric_vec,
    resolve_continuous_scheme,
    resolve_discrete_palette,
    safe_slug_id,
    sanitize_css_color,
    series_to_epoch_seconds,
    series_to_numeric_float,
    series_to_str_list,
    strip_selection_params,
    unwrap_component_scalar,
    unwrap_jasp_float,
)
from .stats import fft_gaussian_kde, safe_mean, safe_std


# ── Helpers for Nested QML Wire Structures ───────────────────────────────────


def _unwrap_scalar_dict(raw: dict[str, Any]) -> dict[str, Any]:
    """Unwrap `{$jaspFloat}`, `{value, types}`, and 1-element list envelopes in a ComponentsList row."""
    clean = unwrap_jasp_float(raw)
    out: dict[str, Any] = {}
    for k, v in clean.items():
        if k in ("repeatedMeasuresFactors", "repeatedMeasuresCells", "betweenSubjectFactors", "covariates"):
            out[k] = v
        elif isinstance(v, list) and len(v) == 1 and not isinstance(v[0], dict):
            out[k] = unwrap_component_scalar(v)
        else:
            out[k] = v
    return out


def _coerce_component_rows(raw: Any) -> list[dict[str, Any]]:
    if raw is None:
        return []
    if isinstance(raw, dict):
        return [_unwrap_scalar_dict(raw)]
    if isinstance(raw, list):
        return [_unwrap_scalar_dict(r) for r in raw if isinstance(r, dict)]
    return []


# ── Tab Specification Model (1:1 parity with jaspPlotBuilderWrapper.R) ───────


class PlotBuilderTabSpec(BaseModel):
    model_config = ConfigDict(populate_by_name=True, extra="ignore")

    # UI-only tab identity (STRIPPED before hashing into @jasp.step CAS key!)
    value: str = "Plot 1"

    # Design mode
    isRM: str = "noRM"
    deleteNAListwise: bool = True

    # Non-RM variable assignments
    variableXPlotBuilder: str = jasp.Var(min_levels=2)
    variableYPlotBuilder: str = jasp.Var()
    variableColorPlotBuilder: str = jasp.Var(min_levels=2)
    columnsvariableSplitPlotBuilder: str = ""
    rowsvariableSplitPlotBuilder: str = ""
    gridVariablePlotBuilder: str = ""
    variableXPlotBuilder_types: list[str] = Field(default_factory=list, alias="variableXPlotBuilder.types")
    variableYPlotBuilder_types: list[str] = Field(default_factory=list, alias="variableYPlotBuilder.types")
    variableColorPlotBuilder_types: list[str] = Field(default_factory=list, alias="variableColorPlotBuilder.types")

    # RM variable assignments
    repeatedMeasuresFactors: list[dict[str, Any]] = Field(default_factory=list)
    repeatedMeasuresCells: list[str] = Field(default_factory=list)
    betweenSubjectFactors: list[str] = jasp.Vars(min_levels=2)
    covariates: list[str] = jasp.Vars(min_numeric_levels=2)
    xVarRM: str = ""
    groupVarRM: str = ""
    colSplitRM: str = ""
    rowSplitRM: str = ""
    gridVarRM: str = ""

    # Individual data points
    addDataPoint: bool = False
    pointsizePlotBuilder: float = 3.0
    sizeByVariable: bool = False
    sizeVariablePlotBuilder: str = ""
    pointSizeMin: float = 1.0
    pointSizeMax: float = 4.0
    shapebyVariable: bool = False
    pointShapeVariable: str = ""
    jitterhPlotBuilder: float = 0.3
    jitterwPlotBuilder: float = 0.3
    alphaPlotBuilder: float = 0.5
    pointDodgePlotBuilder: float = 0.8
    blackOutlineDataPoint: bool = False
    whiteBorder: bool = False
    emptyCircles: bool = False

    # Ellipse & RM connecting lines
    addStatEllipse: bool = False
    ellipseType: str = "t"
    fillEllipse: float = 0.2
    levelEllipse: float = 0.95
    connectRMPlotBuilder: bool = False
    lineRMtransparency: float = 0.5
    lineRMsize: float = 0.5

    # Histogram & Density
    addHistogram: bool = False
    binsPlotBuilder: float = 30.0
    alphaHistogramPlotBuilder: float = 0.8
    blackHistogramOutline: bool = False
    addDensity: bool = False
    densityOverlayMode: str = "count"
    alphaDensityPlotBuilder: float = 0.8
    lineWidthDensity: float = 0.8
    blackDensityOutline: bool = False

    # Boxplot & Violin
    addBoxplot: bool = False
    dodgeBoxplotPlotBuilder: float = 0.8
    alphaBoxplotPlotBuilder: float = 0.8
    widthBoxplotPlotBuilder: float = 0.6
    widthLineBoxplotPlotBuilder: float = 0.8
    widthWhiskersPlotBuilder: float = 0.3
    outlierBoxplotPlotBuilder: bool = False
    outlierSizeBoxplotPlotBuilder: float = 1.0
    outlierCoefBoxplotPlotBuilder: float = 1.5
    blackOutlineBoxplot: bool = True
    whiteOutlineBoxplot: bool = False

    addViolin: bool = False
    drawQuantilesViolinPlotBuilder: str = "0.25, 0.5, 0.75"
    alphaViolinPlotBuilder: float = 0.8
    dodgeViolinPlotBuilder: float = 0.8
    linewidthViolinPlotBuilder: float = 0.8
    trimViolinPlotBuilder: bool = False
    scaleViolinPlotBuilder: str = "width"
    blackOutlineViolin: bool = False
    whiteOutlineViolin: bool = False

    # Count geometries
    addCountBar: bool = False
    dodgeCountBar: float = 0.8
    barwidthCountBar: float = 0.8
    alphaCountBar: float = 1.0
    addCountDash: bool = False
    dodgeCountDash: float = 0.8
    linewidthCountDash: float = 1.0
    dashwidthCountDash: float = 0.8
    alphaCountDash: float = 1.0
    blackOutlineCountDash: bool = False
    addCountLine: bool = False
    dodgeCountLine: float = 0.8
    linewidthCountLine: float = 1.0
    alphaCountLine: float = 1.0
    blackOutlineCountLine: bool = False
    addCountArea: bool = False
    dodgeCountArea: float = 0.8
    alphaCountArea: float = 1.0
    addCountDot: bool = False
    dodgeCountDot: float = 0.8
    sizeCountDot: float = 5.0
    alphaCountDot: float = 1.0
    blackOutlineCountDot: bool = False
    whiteOutlineCountDot: bool = False
    addCountValue: bool = False
    fontsizeCountValue: float = 14.0
    accuracyCountValue: float = 0.1
    alphaCountValue: float = 1.0
    hjustCountValue: float = 0.5
    vjustCountValue: float = -0.5
    blackOutlineCountValue: bool = False

    # Sum geometries
    addSumBar: bool = False
    dodgeSumBar: float = 0.8
    widthSumBar: float = 0.8
    alphaSumBar: float = 1.0
    addSumDash: bool = False
    dodgeSumDash: float = 0.8
    widthSumDash: float = 0.8
    linewidthSumDash: float = 1.0
    alphaSumDash: float = 1.0
    blackOutlineSumDash: bool = False
    addSumLine: bool = False
    dodgeSumLine: float = 0.8
    linewidthSumLine: float = 0.5
    alphaSumLine: float = 1.0
    blackOutlineSumLine: bool = False
    addSumArea: bool = False
    dodgeSumArea: float = 0.8
    linewidthSumArea: float = 0.5
    alphaSumArea: float = 1.0
    addSumDot: bool = False
    dodgeSumDot: float = 0.8
    sizeSumDot: float = 5.0
    alphaSumDot: float = 1.0
    blackOutlineSumDot: bool = False
    whiteOutlineSumDot: bool = False
    addSumValue: bool = False
    fontsizeSumValue: float = 14.0
    accuracySumValue: float = 0.1
    alphaSumValue: float = 1.0
    hjustSumValue: float = 0.5
    vjustSumValue: float = -0.5
    blackOutlineSumValue: bool = False

    # Proportions
    propMode: str = "absolute"
    addBarStack: bool = False
    reverseBarStack: bool = False
    alphaBarStack: float = 0.8
    addAreaStack: bool = False
    reverseAreaStack: bool = False
    alphaAreaStack: float = 0.4
    linewidthAreaStack: float = 0.25
    replaceNaAreaStack: bool = False

    # Mean geometries
    addMeanBar: bool = False
    dodgeMeanBar: float = 0.8
    widthMeanBar: float = 0.8
    alphaMeanBar: float = 1.0
    addMeanDash: bool = False
    dodgeMeanDash: float = 0.8
    dashwidthMeanDash: float = 0.8
    linewidthMeanDash: float = 1.0
    alphaMeanDash: float = 1.0
    blackOutlineMeanDash: bool = False
    addMeanLine: bool = False
    dodgeMeanLine: float = 0.8
    linewidthMeanLine: float = 1.0
    alphaMeanLine: float = 1.0
    blackOutlineMeanLine: bool = False
    addMeanArea: bool = False
    dodgeMeanArea: float = 0.8
    linewidthMeanArea: float = 1.0
    alphaMeanArea: float = 1.0
    addMeanDot: bool = False
    dodgeMeanDot: float = 0.8
    sizeMeanDot: float = 5.0
    alphaMeanDot: float = 1.0
    blackOutlineMeanDot: bool = False
    whiteOutlineMeanDot: bool = False
    addMeanValue: bool = False
    dodgeMeanValue: float = 0.8
    fontsizeMeanValue: float = 14.0
    accuracyMeanValue: float = 0.1
    alphaMeanValue: float = 1.0
    hjustMeanValue: float = 0.5
    vjustMeanValue: float = -0.5
    blackOutlineMeanValue: bool = False

    # Median geometries
    addMedianBar: bool = False
    dodgeMedianBar: float = 0.8
    widthMedianBar: float = 0.8
    alphaMedianBar: float = 1.0
    addMedianDash: bool = False
    dodgeMedianDash: float = 0.8
    dashwidthMedianDash: float = 0.8
    linewidthMedianDash: float = 1.0
    alphaMedianDash: float = 1.0
    blackOutlineMedianDash: bool = False
    addMedianLine: bool = False
    dodgeMedianLine: float = 0.8
    linewidthMedianLine: float = 1.0
    alphaMedianLine: float = 1.0
    blackOutlineMedianLine: bool = False
    addMedianArea: bool = False
    dodgeMedianArea: float = 0.8
    linewidthMedianArea: float = 1.0
    alphaMedianArea: float = 1.0
    addMedianDot: bool = False
    dodgeMedianDot: float = 0.8
    sizeMedianDot: float = 5.0
    alphaMedianDot: float = 1.0
    blackOutlineMedianDot: bool = False
    whiteOutlineMedianDot: bool = False
    addMedianValue: bool = False
    fontsizeMedianValue: float = 14.0
    accuracyMedianValue: float = 0.1
    alphaMedianValue: float = 1.0
    hjustMedianValue: float = 0.5
    vjustMedianValue: float = -0.5
    blackOutlineMedianValue: bool = False

    # Error bars & ribbons
    addSEMErrorBar: bool = False
    dodgeSEMErrorBar: float = 0.8
    widthSEMErrorBar: float = 0.3
    linewidthSEMErrorBar: float = 1.0
    transparencySEMErrorBar: float = 1.0
    blackOutlineSEMErrorBar: bool = False
    addRangeErrorBar: bool = False
    dodgeRangeErrorBar: float = 0.8
    widthRangeErrorBar: float = 0.3
    linewidthRangeErrorBar: float = 1.0
    transparencyRangeErrorBar: float = 1.0
    blackOutlineRangeErrorBar: bool = False
    addSDErrorBar: bool = False
    dodgeSDErrorBar: float = 0.8
    widthSDErrorBar: float = 0.3
    linewidthSDErrorBar: float = 1.0
    transparencySDErrorBar: float = 1.0
    blackOutlineSDErrorBar: bool = False
    addCI95ErrorBar: bool = False
    dodgeCI95ErrorBar: float = 0.8
    widthCI95ErrorBar: float = 0.3
    linewidthCI95ErrorBar: float = 1.0
    transparencyCI95ErrorBar: float = 1.0
    blackOutlineCI95ErrorBar: bool = False

    addSemRibbon: bool = False
    alphaSemRibbon: float = 0.4
    blackOutlineSemRibbon: bool = False
    addRangeRibbon: bool = False
    alphaRangeRibbon: float = 0.4
    blackOutlineRangeRibbon: bool = False
    addSdRibbon: bool = False
    alphaSdRibbon: float = 0.4
    blackOutlineSdRibbon: bool = False
    addCi95Ribbon: bool = False
    alphaCi95Ribbon: float = 0.4
    blackOutlineCi95Ribbon: bool = False

    # Curve fit, reference & identity lines
    addCurveFitPlotBuilder: bool = False
    curvaFitMethod: str = "lm"
    linewidthCurveFit: float = 1.0
    dodgeCurveFit: float = 0.8
    transparencyCurveFit: float = 0.2
    seCurveFit: bool = True
    blackOutlineCurveFit: bool = False

    addReferenceLinePlotBuilder: bool = False
    xReferenceLine: str = ""
    yReferenceLine: str = ""
    linewidhtReferenceLines: float = 1.0
    colorReferenceLine: str = "lightgray"

    addIdentityLinePlotBuilder: bool = False
    reversedirectionIdentityLine: bool = False
    colorIdentityLine: str = "lightgray"

    # Axis controls
    titleXPlotBuilder: str = ""
    limitFromX: str = ""
    limitToX: str = ""
    breakFromX: str = ""
    breakToX: str = ""
    breakByX: str = ""
    rotateXLabel: bool = False
    cutShortScale: bool = False
    XPaddingFirst: float = 0.05
    XPaddingSecond: float = 0.05
    enableSort: bool = False
    sortXLabelsOrder: str = "Increasing"
    aggregationFun: str = "mean"
    xAxisLabelRenamer: list[dict[str, Any]] = Field(default_factory=list)

    titleYPlotBuilder: str = ""
    limitFromY: str = ""
    limitToY: str = ""
    breakFromY: str = ""
    breakToY: str = ""
    breakByY: str = ""
    rotateYLabel: bool = False
    cutShortScaleY: bool = False
    YPaddingFirst: float = 0.04
    YPaddingSecond: float = 0.05
    enableSortY: bool = False
    sortYLabelsOrder: str = "Increasing"
    aggregationFunY: str = "mean"
    yAxisLabelRenamer: list[dict[str, Any]] = Field(default_factory=list)
    asPercentage: bool = False

    # Title, caption, labels & annotations
    titlePlotBuilder: str = ""
    captionPlotBuilder: str = ""
    labelVariablePlotBuilder: str = ""
    fontsizeDataLabels: float = 4.0
    backgroundDataLabels: bool = False
    annotationPlotBuilder: list[dict[str, Any]] = Field(default_factory=list)

    # Theme, color, sizing, legend, layer order
    plotStyle: str = "JASP"
    baseFontSize: float = 18.0
    colorByGroup: str = "none"
    colorsAll: str = "jaspPalette"
    customColors: str = ""
    widthPlotBuilder: float = 380.0
    heightPlotBuilder: float = 300.0
    topMargin: float = 10.0
    rightMargin: float = 10.0
    bottomMargin: float = 10.0
    leftMargin: float = 10.0
    flipPlot: bool = False
    legendPosistionPlotBuilder: str = "right"
    removeLegendTitle: bool = False
    colorLabelRenamer: list[dict[str, Any]] = Field(default_factory=list)
    layerOrder: str = ""

    # Split & Grid controls
    scales: str = "fixed"
    axes: str = "margins"
    axisLabels: str = "all"
    asTable: Any = "bottom-right"
    space: str = "fixed"
    margins: bool = False
    xAxisTitleSplit: str = ""
    yAxisTitleSplit: str = ""
    scalesFacetWrap: str = "fixed"
    asTableFacetWrap: Any = "bottom-rightFacetWrap"
    nrowFacetWrap: Any = 1
    ncolFacetWrap: Any = 1
    stripPosition: str = "top"

    # P-value brackets & custom comparison lines
    labelcolor: str = "black"
    labelSizePValue: float = 4.5
    yPositionPValue: float = 70.0
    stepDistance: float = 0.15
    pairwiseComparisons: list[dict[str, Any]] = Field(default_factory=list)
    annotationLineList: list[dict[str, Any]] = Field(default_factory=list)

    @model_validator(mode="before")
    @classmethod
    def _coerce_tab(cls, data: Any) -> Any:
        if cls is not PlotBuilderTabSpec:
            return data
        if not isinstance(data, dict):
            return {}
        out = unwrap_jasp_float(dict(data))

        # Extract `.types` metadata from variable QML envelopes
        for vkey in ("variableXPlotBuilder", "variableYPlotBuilder", "variableColorPlotBuilder"):
            tkey = f"{vkey}.types"
            if vkey in out and tkey not in out:
                t = extract_qml_types(out[vkey])
                if t:
                    out[tkey] = t

        # Unwrap single-variable and string fields (including 1-element list envelopes from ComponentsList/TabView!)
        str_fields = (
            "value",
            "isRM",
            "variableXPlotBuilder",
            "variableYPlotBuilder",
            "variableColorPlotBuilder",
            "columnsvariableSplitPlotBuilder",
            "rowsvariableSplitPlotBuilder",
            "gridVariablePlotBuilder",
            "xVarRM",
            "groupVarRM",
            "colSplitRM",
            "rowSplitRM",
            "gridVarRM",
            "sizeVariablePlotBuilder",
            "pointShapeVariable",
            "labelVariablePlotBuilder",
            "ellipseType",
            "densityOverlayMode",
            "drawQuantilesViolinPlotBuilder",
            "scaleViolinPlotBuilder",
            "propMode",
            "curvaFitMethod",
            "xReferenceLine",
            "yReferenceLine",
            "colorReferenceLine",
            "colorIdentityLine",
            "titleXPlotBuilder",
            "limitFromX",
            "limitToX",
            "breakFromX",
            "breakToX",
            "breakByX",
            "sortXLabelsOrder",
            "aggregationFun",
            "titleYPlotBuilder",
            "limitFromY",
            "limitToY",
            "breakFromY",
            "breakToY",
            "breakByY",
            "sortYLabelsOrder",
            "aggregationFunY",
            "titlePlotBuilder",
            "captionPlotBuilder",
            "plotStyle",
            "colorByGroup",
            "colorsAll",
            "customColors",
            "legendPosistionPlotBuilder",
            "layerOrder",
            "scales",
            "axes",
            "axisLabels",
            "space",
            "xAxisTitleSplit",
            "yAxisTitleSplit",
            "scalesFacetWrap",
            "stripPosition",
            "labelcolor",
        )
        for sf in str_fields:
            if sf in out:
                out[sf] = coerce_single_str(out[sf], "")

        for lf in ("repeatedMeasuresCells", "betweenSubjectFactors", "covariates"):
            if lf in out:
                out[lf] = coerce_str_list(out[lf])

        for cf in (
            "xAxisLabelRenamer",
            "yAxisLabelRenamer",
            "colorLabelRenamer",
            "annotationPlotBuilder",
            "pairwiseComparisons",
            "annotationLineList",
        ):
            if cf in out:
                out[cf] = _coerce_component_rows(out[cf])

        if "repeatedMeasuresFactors" in out and isinstance(out["repeatedMeasuresFactors"], list):
            rm_facs: list[dict[str, Any]] = []
            for fac in out["repeatedMeasuresFactors"]:
                if isinstance(fac, dict):
                    rm_facs.append(
                        {
                            "name": coerce_single_str(fac.get("name"), ""),
                            "levels": coerce_str_list(fac.get("levels")),
                        }
                    )
            out["repeatedMeasuresFactors"] = rm_facs

        # Coerce accuracy fields that may arrive as string like "0.1" or "0.01"
        for af in ("accuracyCountValue", "accuracySumValue", "accuracyMeanValue", "accuracyMedianValue"):
            if af in out:
                out[af] = coerce_float(out[af], 0.1)

        # Unwrap any scalar numeric/bool fields wrapped in 1-element lists
        for k, v in list(out.items()):
            if (
                isinstance(v, list)
                and len(v) == 1
                and not isinstance(v[0], dict)
                and k
                not in (
                    "repeatedMeasuresFactors",
                    "repeatedMeasuresCells",
                    "betweenSubjectFactors",
                    "covariates",
                    "xAxisLabelRenamer",
                    "yAxisLabelRenamer",
                    "colorLabelRenamer",
                    "annotationPlotBuilder",
                    "pairwiseComparisons",
                    "annotationLineList",
                    "variableXPlotBuilder.types",
                    "variableYPlotBuilder.types",
                    "variableColorPlotBuilder.types",
                    "variableXPlotBuilder_types",
                    "variableYPlotBuilder_types",
                    "variableColorPlotBuilder_types",
                )
            ):
                out[k] = unwrap_component_scalar(v)

        for tf in (
            "variableXPlotBuilder.types",
            "variableYPlotBuilder.types",
            "variableColorPlotBuilder.types",
            "variableXPlotBuilder_types",
            "variableYPlotBuilder_types",
            "variableColorPlotBuilder_types",
        ):
            if tf in out:
                out[tf] = coerce_str_list(out[tf])

        return out

    def referenced_columns(self) -> list[str]:
        """Return ONLY the dataset columns needed to render this single tab (for minimal `data.select`)."""
        cols: list[str] = []
        if self.isRM == "RM":
            cols.extend(c for c in self.repeatedMeasuresCells if c)
            cols.extend(c for c in self.betweenSubjectFactors if c)
            cols.extend(c for c in self.covariates if c)
        else:
            for c in (
                self.variableXPlotBuilder,
                self.variableYPlotBuilder,
                self.variableColorPlotBuilder,
                self.columnsvariableSplitPlotBuilder,
                self.rowsvariableSplitPlotBuilder,
                self.gridVariablePlotBuilder,
            ):
                if c:
                    cols.append(c)
        for c in (self.sizeVariablePlotBuilder, self.pointShapeVariable, self.labelVariablePlotBuilder):
            if c:
                cols.append(c)
        return list(dict.fromkeys(cols))

    def canonical_render_spec_json(self) -> str:
        """Canonical JSON excluding UI-only tab label (`value`) so renaming/reordering tabs hits CAS!"""
        d = self.model_dump(mode="json", exclude={"value"})
        return json.dumps(d, sort_keys=True, separators=(",", ":"))


# ── Top-Level Options Model (0 QML warnings via nested control declarations) ─


class _PlotBuilderNestedQmlFields(BaseModel):
    """Declares nested `TabView` / `ComponentsList` control names from `jaspPlotBuilder.qml` so static
    `assert_valid_module(..., check_qml_options=True)` succeeds with 0 warnings."""

    # Nested ComponentsList row fields (layout, renamers, annotations, comparisons)
    plotIDs: Any = None
    rowHeightsColumn: Any = None
    labelsColumn: Any = None
    getCommonLegendColumn: Any = None
    plotIDsFullRow: Any = None
    relWidthsFullRow: Any = None
    labelsFullRow: Any = None
    getCommonLegendRows: Any = None
    originalXLabel: Any = None
    newXLabel: Any = None
    originalYLabel: Any = None
    newYLabel: Any = None
    originalColorLabel: Any = None
    newColorLabel: Any = None
    annotationText: Any = None
    annotationX: Any = None
    annotationY: Any = None
    annotationSize: Any = None
    colorText: Any = None
    ColumnAnnotation: Any = None
    RowAnnotation: Any = None
    GridAnnotation: Any = None
    RMColumnAnnotation: Any = None
    RMRowAnnotation: Any = None
    RMGridAnnotation: Any = None
    group1: Any = None
    group2: Any = None
    pAdj: Any = None
    tipLengthPValue: Any = None
    bracketSizePValue: Any = None
    GroupPValue: Any = None
    RMGroupPValue: Any = None
    ColumnPValue: Any = None
    RMColumnPValue: Any = None
    RowPValue: Any = None
    RMRowPValue: Any = None
    GridPValue: Any = None
    RMGridPValue: Any = None
    textAnnotationline: Any = None
    xAnnotation: Any = None
    xendAnnotation: Any = None
    yAnnotation: Any = None
    yendAnnotation: Any = None
    colorAnnotationLine: Any = None
    textSizeAnnotationLine: Any = None
    textDistanceAnnotationLine: Any = None
    ColumnAnnotationCompLine: Any = None
    RowAnnotationCompLine: Any = None
    GridAnnotationCompLine: Any = None
    RMColumnCompLine: Any = None
    RMRowCompLine: Any = None
    RMGridCompLine: Any = None


class PlotBuilderOptions(PlotBuilderTabSpec, _PlotBuilderNestedQmlFields):
    """Top-level `jaspPlotBuilder` options model covering `PlotBuilderTab` + Plot Layout controls."""

    model_config = ConfigDict(populate_by_name=True, extra="ignore")

    plot_builder_tab: list[PlotBuilderTabSpec] = Field(
        default_factory=lambda: [PlotBuilderTabSpec()], alias="PlotBuilderTab"
    )
    column_width_input: str = Field(default="", alias="columnWidthInput")
    row_specifications: list[dict[str, Any]] = Field(default_factory=list, alias="rowSpecifications")
    rel_height_within_row_layout: str = Field(default="", alias="relHeightWithinRowLayout")
    full_row_specifications: list[dict[str, Any]] = Field(default_factory=list, alias="fullRowSpecifications")
    label_size: float = Field(default=18.0, alias="labelSize")
    label_distance1: float = Field(default=0.05, alias="labelDistance1")
    label_distance2: float = Field(default=0.95, alias="labelDistance2")
    relative_height: str = Field(default="", alias="relativeHeight")
    layout_width: float = Field(default=500.0, alias="layoutWidth")
    layout_height: float = Field(default=500.0, alias="layoutHeight")
    plot_spacing: float = Field(default=10.0, alias="plotSpacing")
    get_common_legend: bool = Field(default=False, alias="getCommonLegend")
    plot_width: int = Field(default=480, ge=100, le=2400, alias="plotWidth")
    plot_height: int = Field(default=320, ge=100, le=2400, alias="plotHeight")

    @model_validator(mode="before")
    @classmethod
    def _coerce_root(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return {}
        out = unwrap_jasp_float(dict(data))
        # Support `plots` shorthand alias in addition to canonical `PlotBuilderTab`
        if "plots" in out and "PlotBuilderTab" not in out and "plot_builder_tab" not in out:
            out["PlotBuilderTab"] = out["plots"]
        if "PlotBuilderTab" in out:
            raw_tabs = out["PlotBuilderTab"]
            if isinstance(raw_tabs, dict):
                out["PlotBuilderTab"] = [raw_tabs]
            elif not isinstance(raw_tabs, list):
                out["PlotBuilderTab"] = []
        for lk in ("rowSpecifications", "fullRowSpecifications"):
            if lk in out:
                out[lk] = _coerce_component_rows(out[lk])
        for sk in ("columnWidthInput", "relHeightWithinRowLayout", "relativeHeight"):
            if sk in out:
                out[sk] = coerce_single_str(out[sk], "")
        return out


# ── Mathematical & Statistical Helpers for Plot Builder Geometries ───────────


def _compute_stat_ellipse(
    x: np.ndarray,
    y: np.ndarray,
    *,
    ellipse_type: str = "t",
    level: float = 0.95,
    n_pts: int = 64,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Compute closed confidence ellipse polygon `(ex, ey)` matching ggplot2 `stat_ellipse`."""
    mask = np.isfinite(x) & np.isfinite(y)
    xv, yv = x[mask], y[mask]
    n = len(xv)
    if n < 3:
        return None
    mu = np.array([float(np.mean(xv)), float(np.mean(yv))], dtype=np.float64)
    theta = np.linspace(0.0, 2.0 * math.pi, n_pts + 1)
    unit = np.vstack([np.cos(theta), np.sin(theta)])

    if ellipse_type == "euclid":
        r = max(1e-6, float(level))
        pts = mu[:, None] + r * unit
        return (pts[0], pts[1])

    dx = xv - mu[0]
    dy = yv - mu[1]
    sx = float(np.max(np.abs(dx)))
    sy = float(np.max(np.abs(dy)))
    if sx == 0.0 or sy == 0.0 or not (math.isfinite(sx) and math.isfinite(sy)):
        return None
    cov_s = np.cov(dx / sx, dy / sy, ddof=1)
    if cov_s.shape != (2, 2) or not bool(np.all(np.isfinite(cov_s))):
        return None
    eigvals, eigvecs = np.linalg.eigh(cov_s)
    eigvals = np.maximum(eigvals, 0.0)
    if float(np.max(eigvals)) <= 0.0:
        return None

    lvl = max(1e-4, min(0.9999, float(level)))
    if ellipse_type == "norm":
        radius = math.sqrt(float(sp_stats.chi2.ppf(lvl, df=2)))
    else:
        # Multivariate t-distribution (ggplot2 default): sqrt(2 * F_{2, n-2}(level))
        dfn, dfd = 2.0, max(1.0, float(n - 2))
        radius = math.sqrt(2.0 * float(sp_stats.f.ppf(lvl, dfn, dfd)))

    transform = eigvecs @ np.diag(np.sqrt(eigvals))
    scaled_pts = radius * (transform @ unit)
    pts = mu[:, None] + np.vstack([scaled_pts[0] * sx, scaled_pts[1] * sy])
    return (pts[0], pts[1])


def _format_accuracy(val: float, accuracy: float) -> str:
    if not math.isfinite(val):
        return ""
    acc = abs(float(accuracy)) if (math.isfinite(accuracy) and accuracy > 0.0) else 0.1
    if acc >= 1.0:
        return f"{round(val / acc) * acc:.0f}"
    decimals = max(0, min(6, int(math.ceil(-math.log10(acc) - 1e-9))))
    rounded = round(val / acc) * acc
    return f"{rounded:.{decimals}f}"


def _build_rm_long_frame(
    sub: jasp.DatasetView,
    tab: PlotBuilderTabSpec,
) -> tuple[pl.DataFrame | None, dict[str, list[str]], str | None]:
    """Pivot wide repeated-measures dataset into long format matching Classic `.shortToLong`."""
    df_wide = sub.to_polars(include_row_id=True)
    rm_factors = tab.repeatedMeasuresFactors
    rm_cells = [c for c in tab.repeatedMeasuresCells if c]

    if not rm_factors or not rm_cells:
        return (None, {}, "Please assign Repeated Measures Factors and Repeated Measures Cells.")

    factor_names: list[str] = []
    factor_level_lists: list[list[str]] = []
    for f in rm_factors:
        fn = str(f.get("name") or "").strip()
        lvls = [str(lv) for lv in (f.get("levels") or []) if str(lv).strip()]
        if fn and lvls:
            factor_names.append(fn)
            factor_level_lists.append(lvls)

    if not factor_names:
        return (None, {}, "Please define at least one Repeated Measures Factor with levels.")

    combos = list(itertools.product(*factor_level_lists))
    if len(rm_cells) != len(combos):
        return (
            None,
            {},
            "Please assign a variable to every RM factor level within Repeated Measures Cells.",
        )

    keep_id_cols = list(
        dict.fromkeys(
            [
                c
                for c in (
                    list(tab.betweenSubjectFactors)
                    + list(tab.covariates)
                    + [tab.sizeVariablePlotBuilder, tab.pointShapeVariable, tab.labelVariablePlotBuilder]
                )
                if c and c in df_wide.schema
            ]
        )
    )

    if tab.deleteNAListwise:
        check_cols = list(
            dict.fromkeys(
                rm_cells
                + [c for c in list(tab.betweenSubjectFactors) + list(tab.covariates) if c in df_wide.schema]
            )
        )
        mask = pl.lit(True)
        for c in check_cols:
            expr = pl.col(c).is_not_null()
            if df_wide.schema[c].is_float():
                expr = expr & pl.col(c).is_finite()
            mask = mask & expr
        df_wide = df_wide.filter(mask)

    if df_wide.height == 0:
        return (None, {}, "No complete repeated-measures cases available.")

    # Preserve factor levels for between-subject and aesthetic columns
    level_orders: dict[str, list[str]] = {fn: lvls for fn, lvls in zip(factor_names, factor_level_lists)}
    for c in keep_id_cols:
        if not (df_wide.schema[c].is_float() or df_wide.schema[c].is_integer()):
            level_orders[c] = ordered_levels_for_col(sub, c)

    long_parts: list[pl.DataFrame] = []
    for cell_col, combo in zip(rm_cells, combos):
        if cell_col not in df_wide.schema:
            return (None, {}, f"Missing repeated-measures cell column '{sub.display_name(cell_col)}'.")
        part = df_wide.select(
            [pl.col("__row_id"), pl.col("__row_id").cast(pl.String).alias("ID")]
            + [pl.col(c) for c in keep_id_cols]
            + [pl.col(cell_col).cast(pl.Float64, strict=False).alias("Value")]
        )
        for fn, lvl in zip(factor_names, combo):
            part = part.with_columns(pl.lit(lvl).alias(fn))
        long_parts.append(part)

    df_long = pl.concat(long_parts, how="vertical")
    df_long = df_long.filter(pl.col("Value").is_not_null() & pl.col("Value").is_finite())
    if df_long.height == 0:
        return (None, {}, "No finite observations in repeated-measures cells.")
    return (df_long, level_orders, None)


# ── Single-Tab Vega-Lite v6 Renderer (Wrapped in @jasp.step) ─────────────────


def _apply_label_map(values: list[str], level_order: list[str], renamer_rows: list[dict[str, Any]], orig_k: str, new_k: str) -> tuple[list[str], list[str]]:
    mapping: dict[str, str] = {}
    for r in renamer_rows:
        o = coerce_single_str(r.get(orig_k), "").strip()
        n = coerce_single_str(r.get(new_k), "").strip()
        if o and n:
            mapping[o] = n
    if not mapping:
        return (values, level_order)
    new_vals = [mapping.get(v, v) for v in values]
    new_order: list[str] = []
    for lv in level_order:
        mapped = mapping.get(lv, lv)
        if mapped not in new_order:
            new_order.append(mapped)
    return (new_vals, new_order)


def _has_rich_axis_meta(meta: jasp.ColumnMeta | None) -> bool:
    if meta is None:
        return False
    return bool(
        meta.semantic in ("currency", "percent", "unit", "fixed", "scientific")
        or meta.data_type in ("date", "datetime", "time", "duration")
        or meta.decimals is not None
    )


def _render_single_panel(
    panel_df: pl.DataFrame,
    tab: PlotBuilderTabSpec,
    *,
    x_var: str,
    y_var: str,
    color_var: str,
    size_var: str,
    shape_var: str,
    label_var: str,
    x_is_num: bool,
    y_is_num: bool,
    color_is_num: bool,
    x_levels: list[str],
    y_levels: list[str],
    color_levels: list[str],
    shape_levels: list[str],
    x_title: str,
    y_title: str,
    color_title: str,
    size_title: str,
    shape_title: str,
    x_domain_num: tuple[float, float] | None,
    y_domain_num: tuple[float, float] | None,
    panel_title: str,
    panel_width: int,
    panel_height: int,
    allow_selection: bool,
    panel_facet_vals: dict[str, str],
    x_meta: jasp.ColumnMeta | None = None,
    y_meta: jasp.ColumnMeta | None = None,
    x_is_temporal: bool = False,
    y_is_temporal: bool = False,
) -> alt.Chart | alt.LayerChart:
    """Build all requested Plot Builder geometry layers for one panel (or the full unsplit chart)."""
    has_x = bool(x_var and x_var in panel_df.schema)
    has_y = bool(y_var and y_var in panel_df.schema)
    has_color = bool(color_var and color_var in panel_df.schema)
    has_size = bool(tab.sizeByVariable and size_var and size_var in panel_df.schema)
    has_shape = bool(tab.shapebyVariable and shape_var and shape_var in panel_df.schema)
    has_label = bool(label_var and label_var in panel_df.schema)
    flip = bool(tab.flipPlot)

    # Active color palette / legend configuration
    custom_cols = parse_csv_str_list(tab.customColors) if tab.customColors.strip() else []
    legend_pos = tab.legendPosistionPlotBuilder if (has_color or has_size or has_shape) else "none"
    show_legend = legend_pos != "none"
    leg_orient = legend_pos if legend_pos in ("right", "left", "top", "bottom") else "right"

    def _make_legend(title_txt: str) -> Any:
        if not show_legend:
            return None
        return alt.Legend(title=None if tab.removeLegendTitle else title_txt, orient=leg_orient)

    color_scale_disc = (
        discrete_color_scale(color_levels, tab.colorsAll, custom_colors=custom_cols or None)
        if (has_color and not color_is_num)
        else alt.Undefined
    )
    default_single_color = resolve_discrete_palette(tab.colorsAll, 1, custom_colors=custom_cols or None)[0]

    def _color_enc(*, force_black: bool = False, show_leg: bool = True) -> Any:
        # Always pass identical legend config across layers sharing the color scale (VL6 forbids mixing null/non-null)
        _ = show_leg
        if force_black:
            return alt.value("#222222")
        if not has_color:
            return alt.value(default_single_color)
        leg = _make_legend(color_title)
        if color_is_num:
            return alt.Color(
                "__color:Q",
                title=color_title,
                scale=alt.Scale(scheme=resolve_continuous_scheme(tab.colorsAll)),
                legend=leg,
            )
        return alt.Color(
            "__color:N",
            title=color_title,
            sort=color_levels,
            scale=color_scale_disc,
            legend=leg,
        )

    def _fill_enc(*, force_black: bool = False, show_leg: bool = True) -> Any:
        # Always pass identical legend config across layers sharing the fill/color scale (VL6 forbids mixing null/non-null)
        _ = show_leg
        if force_black:
            return alt.value("#222222")
        if not has_color:
            return alt.value(default_single_color)
        leg = _make_legend(color_title)
        if color_is_num:
            return alt.Fill(
                "__color:Q",
                title=color_title,
                scale=alt.Scale(scheme=resolve_continuous_scheme(tab.colorsAll)),
                legend=leg,
            )
        return alt.Fill(
            "__color:N",
            title=color_title,
            sort=color_levels,
            scale=color_scale_disc,
            legend=leg,
        )

    # Axis configuration helpers (with custom limits, breaks, rotation, percentage format, semantic/temporal meta, flip)
    x_breaks = _parse_breaks(tab.breakFromX, tab.breakToX, tab.breakByX)
    y_breaks = _parse_breaks(tab.breakFromY, tab.breakToY, tab.breakByY)
    x_lim = _parse_limits(tab.limitFromX, tab.limitToX) or x_domain_num
    y_lim = _parse_limits(tab.limitFromY, tab.limitToY) or y_domain_num

    def _axis_obj_and_title(
        title: str,
        *,
        is_num: bool,
        is_temporal: bool = False,
        meta: jasp.ColumnMeta | None = None,
        breaks: list[float] | None,
        rotate: bool,
        pct: bool,
        tick_labels: list[str] | None = None,
    ) -> tuple[alt.Axis, str]:
        kw: dict[str, Any] = {}
        eff_title = title
        if (is_num or is_temporal) and _has_rich_axis_meta(meta):
            meta_kw = jg.vl_axis_format_for_meta(meta, title=title)
            if "title" in meta_kw and meta_kw["title"]:
                eff_title = str(meta_kw["title"])
            kw.update(meta_kw)
        kw["title"] = eff_title
        if rotate:
            kw["labelAngle"] = -45
        if is_num and not is_temporal:
            if breaks:
                kw["values"] = breaks
            if pct:
                kw.pop("labelExpr", None)
                kw["format"] = "%"
        elif not is_temporal and tick_labels is not None:
            expr = " || ".join(f"(datum.value == {i} ? {json.dumps(lb)} : '')" for i, lb in enumerate(tick_labels))
            kw["values"] = list(range(len(tick_labels)))
            kw["labelExpr"] = expr
            kw["grid"] = False
        return (alt.Axis(**kw), eff_title)

    # Determine whether we are in univariate (histogram/density/count) or bivariate coordinate mode
    univariate_only = (has_x != has_y)
    only_y_univar = has_y and not has_x

    # ── Univariate Mode (Histogram / Density / Count / BarStack) ─────────────
    if univariate_only:
        u_var = y_var if only_y_univar else x_var
        u_is_num = y_is_num if only_y_univar else x_is_num
        u_is_temporal = y_is_temporal if only_y_univar else x_is_temporal
        u_meta = y_meta if only_y_univar else x_meta
        u_title = y_title if only_y_univar else x_title
        u_levels = y_levels if only_y_univar else x_levels
        u_lim = y_lim if only_y_univar else x_lim
        u_breaks = y_breaks if only_y_univar else x_breaks
        u_rot = tab.rotateYLabel if only_y_univar else tab.rotateXLabel
        horiz_u = only_y_univar ^ flip  # XOR flip swaps orientation

        layers_u: list[alt.Chart] = []
        active_any_u = False

        if u_is_num or u_is_temporal:
            u_arr = panel_df.get_column("__u_num").to_numpy()
            if len(u_arr) > 0:
                n_bins = max(2, min(200, int(round(tab.binsPlotBuilder))))
                edges, _ = jg.histogram_bin_edges(u_arr, bin_width_type="manual", manual_bins=n_bins)
                bw = float(edges[1] - edges[0]) if len(edges) > 1 else 1.0
                val_axis, u_eff_title = _axis_obj_and_title(
                    u_title,
                    is_num=u_is_num,
                    is_temporal=u_is_temporal,
                    meta=u_meta,
                    breaks=u_breaks,
                    rotate=u_rot,
                    pct=tab.asPercentage,
                )
                val_scale = (
                    alt.Undefined
                    if u_is_temporal
                    else (alt.Scale(domain=list(u_lim), zero=False) if u_lim else alt.Scale(zero=False))
                )
                cnt_title = (
                    (tab.titleXPlotBuilder if only_y_univar else tab.titleYPlotBuilder)
                    or ("Scaled density" if (tab.addDensity and not tab.addHistogram and tab.densityOverlayMode == "scaled") else "Count")
                )

                def _u_fmt(v: float) -> Any:
                    return epoch_seconds_to_iso_utc(v) if u_is_temporal else float(v)

                want_hist = tab.addHistogram or (not tab.addDensity and not tab.addCountBar and not tab.addBarStack)
                if want_hist:
                    active_any_u = True
                    h_rows: list[dict[str, Any]] = []
                    if has_color and not color_is_num:
                        c_col = panel_df.get_column("__color").to_list()
                        for cl in color_levels:
                            ga = u_arr[np.array([c == cl for c in c_col], dtype=bool)]
                            cnts, _ = np.histogram(ga, bins=edges)
                            for bi in range(len(edges) - 1):
                                h_rows.append({"b0": _u_fmt(float(edges[bi])), "b1": _u_fmt(float(edges[bi + 1])), "count": int(cnts[bi]), "__color": cl})
                    else:
                        cnts, _ = np.histogram(u_arr, bins=edges)
                        for bi in range(len(edges) - 1):
                            h_rows.append({"b0": _u_fmt(float(edges[bi])), "b1": _u_fmt(float(edges[bi + 1])), "count": int(cnts[bi])})
                    hdf = pl.DataFrame(h_rows)
                    stroke_h = "#222222" if tab.blackHistogramOutline else None
                    u_vl_t = jg.vl_type_for_column(u_meta) if u_is_temporal else "quantitative"
                    b_ch_kw: dict[str, Any] = {"type": u_vl_t, "axis": val_axis, "title": u_eff_title}
                    if not u_is_temporal:
                        b_ch_kw["bin"] = alt.Bin(binned=True)
                        b_ch_kw["scale"] = val_scale
                    if horiz_u:
                        h_enc: dict[str, Any] = {
                            "y": alt.Y("b0", **b_ch_kw),
                            "y2": "b1",
                            "x": alt.X("count:Q", title=cnt_title, stack=None),
                            "color": _color_enc(),
                        }
                    else:
                        h_enc = {
                            "x": alt.X("b0", **b_ch_kw),
                            "x2": "b1",
                            "y": alt.Y("count:Q", title=cnt_title, stack=None),
                            "color": _color_enc(),
                        }
                    layers_u.append(
                        alt.Chart(hdf)
                        .mark_bar(opacity=tab.alphaHistogramPlotBuilder, stroke=stroke_h, clip=True)
                        .encode(**h_enc)
                    )

                if tab.addDensity and len(u_arr) >= 2 and float(np.ptp(u_arr)) > 0.0:
                    active_any_u = True
                    d_rows: list[dict[str, Any]] = []
                    groups_d = color_levels if (has_color and not color_is_num) else [None]
                    c_col = panel_df.get_column("__color").to_list() if (has_color and not color_is_num) else []
                    for cl in groups_d:
                        ga = u_arr if cl is None else u_arr[np.array([c == cl for c in c_col], dtype=bool)]
                        if len(ga) < 2 or float(np.ptp(ga)) == 0.0:
                            continue
                        xg, dg, _ = fft_gaussian_kde(ga, n_grid=160)
                        if tab.densityOverlayMode == "scaled":
                            pk = float(np.max(dg))
                            yv = dg / pk if pk > 0.0 else dg
                        else:
                            yv = dg * len(ga) * bw
                        for x_pt, y_pt in zip(xg.tolist(), yv.tolist()):
                            r_d: dict[str, Any] = {"u": _u_fmt(x_pt), "d": y_pt}
                            if cl is not None:
                                r_d["__color"] = cl
                            d_rows.append(r_d)
                    if d_rows:
                        ddf = pl.DataFrame(d_rows)
                        d_lw = max(0.5, tab.lineWidthDensity * 1.4)
                        u_vl_t = jg.vl_type_for_column(u_meta) if u_is_temporal else "quantitative"
                        d_ch_kw: dict[str, Any] = {"type": u_vl_t, "axis": val_axis, "title": u_eff_title}
                        if not u_is_temporal:
                            d_ch_kw["scale"] = val_scale
                        if horiz_u:
                            layers_u.append(
                                alt.Chart(ddf)
                                .mark_area(orient="horizontal", opacity=tab.alphaDensityPlotBuilder * 0.55, clip=True)
                                .encode(
                                    y=alt.Y("u", **d_ch_kw),
                                    x=alt.X("d:Q", title=cnt_title, stack=None),
                                    fill=_fill_enc(),
                                )
                            )
                            layers_u.append(
                                alt.Chart(ddf)
                                .mark_line(strokeWidth=d_lw, clip=True)
                                .encode(
                                    y=alt.Y("u", **d_ch_kw),
                                    x=alt.X("d:Q", title=cnt_title),
                                    order=alt.Order("u", type=u_vl_t),
                                    color=_color_enc(force_black=tab.blackDensityOutline, show_leg=False),
                                )
                            )
                        else:
                            layers_u.append(
                                alt.Chart(ddf)
                                .mark_area(opacity=tab.alphaDensityPlotBuilder * 0.55, clip=True)
                                .encode(
                                    x=alt.X("u", **d_ch_kw),
                                    y=alt.Y("d:Q", title=cnt_title, stack=None),
                                    fill=_fill_enc(),
                                )
                            )
                            layers_u.append(
                                alt.Chart(ddf)
                                .mark_line(strokeWidth=d_lw, clip=True)
                                .encode(
                                    x=alt.X("u", **d_ch_kw),
                                    y=alt.Y("d:Q", title=cnt_title),
                                    color=_color_enc(force_black=tab.blackDensityOutline, show_leg=False),
                                )
                            )
        else:
            # Categorical univariate (count bar / dot / line / area / value / barstack)
            u_str = panel_df.get_column("__u_str").to_list()
            cnt_title = (tab.titleXPlotBuilder if only_y_univar else tab.titleYPlotBuilder) or (
                "Proportion" if (tab.addBarStack and tab.propMode == "relative") else "Count"
            )
            cat_axis, u_eff_title = _axis_obj_and_title(u_title, is_num=False, breaks=None, rotate=u_rot, pct=False)

            if tab.addBarStack and has_color and not color_is_num:
                active_any_u = True
                c_col = panel_df.get_column("__color").to_list()
                b_rows: list[dict[str, Any]] = []
                for ul in u_levels:
                    sub_c = [c for u, c in zip(u_str, c_col) if u == ul]
                    tot = max(1, len(sub_c))
                    cl_iter = list(reversed(color_levels)) if tab.reverseBarStack else list(color_levels)
                    for cl in cl_iter:
                        cnt = sum(1 for c in sub_c if c == cl)
                        val_y = cnt / tot if tab.propMode == "relative" else float(cnt)
                        b_rows.append({"cat": ul, "__color": cl, "val": val_y})
                bdf = pl.DataFrame(b_rows)
                if horiz_u:
                    layers_u.append(
                        alt.Chart(bdf)
                        .mark_bar(opacity=tab.alphaBarStack, clip=True)
                        .encode(
                            y=alt.Y("cat:N", sort=u_levels, axis=cat_axis, title=u_title),
                            x=alt.X("val:Q", title=cnt_title, stack="zero"),
                            color=_color_enc(),
                        )
                    )
                else:
                    layers_u.append(
                        alt.Chart(bdf)
                        .mark_bar(opacity=tab.alphaBarStack, clip=True)
                        .encode(
                            x=alt.X("cat:N", sort=u_levels, axis=cat_axis, title=u_title),
                            y=alt.Y("val:Q", title=cnt_title, stack="zero"),
                            color=_color_enc(),
                        )
                    )
            else:
                active_any_u = True
                c_col = panel_df.get_column("__color").to_list() if (has_color and not color_is_num) else []
                agg_rows: list[dict[str, Any]] = []
                if has_color and not color_is_num:
                    for ul in u_levels:
                        for cl in color_levels:
                            cnt = sum(1 for u, c in zip(u_str, c_col) if u == ul and c == cl)
                            agg_rows.append({"cat": ul, "__color": cl, "val": float(cnt), "lbl": _format_accuracy(float(cnt), tab.accuracyCountValue)})
                else:
                    for ul in u_levels:
                        cnt = sum(1 for u in u_str if u == ul)
                        agg_rows.append({"cat": ul, "val": float(cnt), "lbl": _format_accuracy(float(cnt), tab.accuracyCountValue)})
                adf = pl.DataFrame(agg_rows)

                def _u_cat_enc(y_field: str = "val:Q") -> dict[str, Any]:
                    if horiz_u:
                        e: dict[str, Any] = {
                            "y": alt.Y("cat:N", sort=u_levels, axis=cat_axis, title=u_title),
                            "x": alt.X(y_field, title=cnt_title),
                            "color": _color_enc(),
                        }
                        if has_color and not color_is_num:
                            e["yOffset"] = alt.YOffset("__color:N", sort=color_levels)
                        return e
                    e = {
                        "x": alt.X("cat:N", sort=u_levels, axis=cat_axis, title=u_title),
                        "y": alt.Y(y_field, title=cnt_title),
                        "color": _color_enc(),
                    }
                    if has_color and not color_is_num:
                        e["xOffset"] = alt.XOffset("__color:N", sort=color_levels)
                    return e

                want_bar = tab.addCountBar or not (tab.addCountDot or tab.addCountLine or tab.addCountArea or tab.addCountDash or tab.addCountValue)
                if want_bar:
                    layers_u.append(alt.Chart(adf).mark_bar(opacity=tab.alphaCountBar, clip=True).encode(**_u_cat_enc()))
                if tab.addCountArea:
                    enc_a = _u_cat_enc()
                    enc_a.pop("xOffset", None)
                    enc_a.pop("yOffset", None)
                    layers_u.append(alt.Chart(adf).mark_area(opacity=tab.alphaCountArea * 0.45, clip=True).encode(**enc_a))
                if tab.addCountLine:
                    enc_l = _u_cat_enc()
                    enc_l.pop("xOffset", None)
                    enc_l.pop("yOffset", None)
                    enc_l["color"] = _color_enc(force_black=tab.blackOutlineCountLine)
                    layers_u.append(alt.Chart(adf).mark_line(strokeWidth=max(1.0, tab.linewidthCountLine * 1.5), opacity=tab.alphaCountLine, clip=True).encode(**enc_l))
                if tab.addCountDash:
                    enc_d = _u_cat_enc()
                    enc_d["color"] = _color_enc(force_black=tab.blackOutlineCountDash)
                    layers_u.append(alt.Chart(adf).mark_tick(thickness=max(1.5, tab.linewidthCountDash * 2.0), opacity=tab.alphaCountDash, clip=True).encode(**enc_d))
                if tab.addCountDot:
                    enc_p = _u_cat_enc()
                    layers_u.append(alt.Chart(adf).mark_circle(size=max(20.0, tab.sizeCountDot ** 2 * 3.0), opacity=tab.alphaCountDot, clip=True).encode(**enc_p))
                if tab.addCountValue:
                    enc_v = _u_cat_enc()
                    enc_v["text"] = "lbl:N"
                    enc_v["color"] = _color_enc(force_black=tab.blackOutlineCountValue)
                    layers_u.append(alt.Chart(adf).mark_text(dy=-8 if not horiz_u else 0, dx=10 if horiz_u else 0, fontSize=max(8, min(20, int(tab.fontsizeCountValue * 0.75))), clip=True).encode(**enc_v))

        if not layers_u or not active_any_u:
            layers_u = [alt.Chart(pl.DataFrame({"t": ["No geometry selected"]})).mark_text(size=11).encode(text="t:N")]
        chart_u: alt.Chart | alt.LayerChart = (
            alt.layer(*layers_u).properties(width=panel_width, height=panel_height, title=panel_title)
            if len(layers_u) > 1
            else layers_u[0].properties(width=panel_width, height=panel_height, title=panel_title)
        )
        if has_color and isinstance(chart_u, alt.LayerChart):
            chart_u = chart_u.resolve_scale(color="shared", fill="shared").resolve_legend(color="shared", fill="shared")
        return chart_u

    # ── Bivariate Mode (Both X and Y mapped) ─────────────────────────────────
    # Use a unified numeric X coordinate (`x_pos`: continuous X values, epoch seconds for temporal,
    # or 0..K-1 category indices) so jitter, dodging, boxplots, violins, errorbars, RM connecting
    # lines, and p-value brackets compose cleanly on one exact shared axis!
    rng = np.random.default_rng(42)
    x_is_cont = x_is_num or x_is_temporal
    y_is_cont = y_is_num or y_is_temporal

    if x_is_cont:
        x_num_raw = panel_df.get_column("__x_num").to_numpy()
        x_axis_obj, x_eff_title = _axis_obj_and_title(
            x_title,
            is_num=x_is_num,
            is_temporal=x_is_temporal,
            meta=x_meta,
            breaks=x_breaks,
            rotate=tab.rotateXLabel,
            pct=tab.asPercentage,
        )
        x_scale = (
            alt.Undefined
            if x_is_temporal
            else (alt.Scale(domain=list(x_lim), zero=False) if x_lim else alt.Scale(zero=False))
        )
        x_span = (
            (x_lim[1] - x_lim[0])
            if (x_lim and not x_is_temporal)
            else (float(np.ptp(x_num_raw)) if len(x_num_raw) > 1 else 1.0)
        )
        if x_span <= 0.0:
            x_span = 1.0
    else:
        x_str_raw = panel_df.get_column("__x_str").to_list()
        x_to_idx = {lv: i for i, lv in enumerate(x_levels)}
        x_num_raw = np.array([float(x_to_idx.get(s, 0)) for s in x_str_raw], dtype=np.float64)
        x_axis_obj, x_eff_title = _axis_obj_and_title(
            x_title, is_num=False, breaks=None, rotate=tab.rotateXLabel, pct=False, tick_labels=x_levels
        )
        x_scale = alt.Scale(domain=[-0.5, max(0.5, len(x_levels) - 0.5)])
        x_span = 1.0

    if y_is_cont:
        y_num_raw = panel_df.get_column("__y_num").to_numpy()
        y_axis_obj, y_eff_title = _axis_obj_and_title(
            y_title,
            is_num=y_is_num,
            is_temporal=y_is_temporal,
            meta=y_meta,
            breaks=y_breaks,
            rotate=tab.rotateYLabel,
            pct=tab.asPercentage,
        )
        y_scale = (
            alt.Undefined
            if y_is_temporal
            else (alt.Scale(domain=list(y_lim), zero=False) if y_lim else alt.Scale(zero=False))
        )
        y_span = (
            (y_lim[1] - y_lim[0])
            if (y_lim and not y_is_temporal)
            else (float(np.ptp(y_num_raw)) if len(y_num_raw) > 1 else 1.0)
        )
        if y_span <= 0.0:
            y_span = 1.0
    else:
        y_str_raw = panel_df.get_column("__y_str").to_list()
        y_to_idx = {lv: i for i, lv in enumerate(y_levels)}
        y_num_raw = np.array([float(y_to_idx.get(s, 0)) for s in y_str_raw], dtype=np.float64)
        y_axis_obj, y_eff_title = _axis_obj_and_title(
            y_title, is_num=False, breaks=None, rotate=tab.rotateYLabel, pct=False, tick_labels=y_levels
        )
        y_scale = alt.Scale(domain=[-0.5, max(0.5, len(y_levels) - 0.5)])
        y_span = 1.0

    x_vl_type = jg.vl_type_for_column(x_meta) if x_is_temporal else "quantitative"
    y_vl_type = jg.vl_type_for_column(y_meta) if y_is_temporal else "quantitative"

    def _x_val(v: float) -> Any:
        return epoch_seconds_to_iso_utc(v) if x_is_temporal else float(v)

    def _y_val(v: float) -> Any:
        return epoch_seconds_to_iso_utc(v) if y_is_temporal else float(v)

    def _strip_shorthand(f: str) -> str:
        return f.split(":", 1)[0]

    def _x_channel(field_s: str, *, as_y: bool = False) -> Any:
        fname = _strip_shorthand(field_s)
        kw_ch: dict[str, Any] = {"type": x_vl_type, "axis": x_axis_obj, "title": x_eff_title}
        if x_scale is not alt.Undefined:
            kw_ch["scale"] = x_scale
        return alt.Y(fname, **kw_ch) if as_y else alt.X(fname, **kw_ch)

    def _y_channel(field_s: str, *, as_x: bool = False) -> Any:
        fname = _strip_shorthand(field_s)
        kw_ch: dict[str, Any] = {"type": y_vl_type, "axis": y_axis_obj, "title": y_eff_title}
        if y_scale is not alt.Undefined:
            kw_ch["scale"] = y_scale
        return alt.X(fname, **kw_ch) if as_x else alt.Y(fname, **kw_ch)

    def _xy_enc(xf: str, yf: str) -> dict[str, Any]:
        if flip:
            return {"x": _y_channel(yf, as_x=True), "y": _x_channel(xf, as_y=True)}
        return {"x": _x_channel(xf, as_y=False), "y": _y_channel(yf, as_x=False)}

    # Precompute discrete group dodging offsets for categorical X + discrete Color
    use_dodge = (not x_is_cont) and has_color and (not color_is_num) and len(color_levels) > 1
    n_c_lvls = max(1, len(color_levels))
    color_to_idx = {lv: i for i, lv in enumerate(color_levels)}

    def _dodge_offset(c_lbl: str, dodge_w: float) -> float:
        if not use_dodge:
            return 0.0
        ci = color_to_idx.get(c_lbl, 0)
        eff_w = max(0.0, min(0.8, dodge_w)) * 0.65
        return (ci - 0.5 * (n_c_lvls - 1)) * (eff_w / max(1, n_c_lvls))

    c_vals_list = panel_df.get_column("__color").to_list() if has_color else ["__all__"] * panel_df.height
    rids_list = panel_df.get_column("__row_id").to_list()

    # Precompute jittered point coordinates once so `point`, `rm_lines`, and `point_labels` align identically!
    jx_amp = (min(0.35, tab.jitterwPlotBuilder * 0.45) / n_c_lvls) if not x_is_cont else (0.015 * tab.jitterwPlotBuilder * x_span)
    jy_amp = (0.015 * tab.jitterhPlotBuilder * y_span) if y_is_cont else min(0.25, tab.jitterhPlotBuilder * 0.3)
    # In pure numeric/temporal scatter plots with default jitterw=0.3, apply jitter only to categorical axes
    jit_x = rng.uniform(-jx_amp, jx_amp, size=panel_df.height) if (tab.jitterwPlotBuilder > 0.0 and not x_is_cont) else np.zeros(panel_df.height)
    jit_y = rng.uniform(-jy_amp, jy_amp, size=panel_df.height) if (tab.jitterhPlotBuilder > 0.0 and not y_is_cont) else np.zeros(panel_df.height)

    pt_x_coords = np.array(
        [
            float(x_num_raw[i]) + (_dodge_offset(str(c_vals_list[i]), tab.pointDodgePlotBuilder) if use_dodge else 0.0) + float(jit_x[i])
            for i in range(panel_df.height)
        ],
        dtype=np.float64,
    )
    pt_y_coords = y_num_raw + jit_y

    # Helper: aggregate summary rows per `(x_group, color_group)` for categorical X or discrete X bins
    def _summary_groups(dodge_w: float) -> list[dict[str, Any]]:
        grp_keys: list[tuple[float, str, str | None]] = []
        buckets: dict[tuple[float, str, str | None], list[float]] = {}
        x_iter = panel_df.get_column("__x_str").to_list() if not x_is_cont else [str(v) for v in x_num_raw.tolist()]
        for i in range(panel_df.height):
            xv_num = float(x_num_raw[i])
            xl = str(x_iter[i])
            cl = str(c_vals_list[i]) if (has_color and not color_is_num) else None
            k = (xv_num, xl, cl)
            if k not in buckets:
                buckets[k] = []
                grp_keys.append(k)
            if math.isfinite(y_num_raw[i]):
                buckets[k].append(float(y_num_raw[i]))

        # Preserve canonical ordering by (x_num, color_idx)
        grp_keys.sort(key=lambda item: (item[0], color_to_idx.get(item[2], 0) if item[2] is not None else 0))

        out_rows: list[dict[str, Any]] = []
        for xv_num, xl, cl in grp_keys:
            arr = np.asarray(buckets[(xv_num, xl, cl)], dtype=np.float64)
            n = len(arr)
            if n == 0:
                continue
            mu = safe_mean(arr)
            med = float(r_quantile(arr, [0.5], qtype=7)[0])
            sd_v = safe_std(arr, ddof=1) if n > 1 else 0.0
            se_v = sd_v / math.sqrt(n) if n > 1 else 0.0
            ci95 = float(sp_stats.t.ppf(0.975, df=n - 1)) * se_v if n > 1 else 0.0
            pos_x = xv_num + (_dodge_offset(cl, dodge_w) if cl is not None else 0.0)
            row_s: dict[str, Any] = {
                "x_pos": _x_val(pos_x),
                "x_pos_num": pos_x,
                "x_ord": xv_num,
                "x_lbl": xl,
                "count": float(n),
                "sum": float(np.sum(arr)),
                "mean": _y_val(mu) if y_is_temporal else mu,
                "median": _y_val(med) if y_is_temporal else med,
                "min": _y_val(float(np.min(arr))) if y_is_temporal else float(np.min(arr)),
                "max": _y_val(float(np.max(arr))) if y_is_temporal else float(np.max(arr)),
                "sd_lo": mu - sd_v,
                "sd_hi": mu + sd_v,
                "se_lo": mu - se_v,
                "se_hi": mu + se_v,
                "ci_lo": mu - ci95,
                "ci_hi": mu + ci95,
            }
            if cl is not None:
                row_s["__color"] = cl
            out_rows.append(row_s)
        return out_rows

    # Build individual named layer functions so `layerOrder` works identically to Classic!
    layer_builders: dict[str, list[alt.Chart]] = {}

    # 1. Individual data points
    if tab.addDataPoint:
        pt_rows: list[dict[str, Any]] = []
        size_col_vals = panel_df.get_column("__size").to_list() if has_size else None
        shape_col_vals = panel_df.get_column("__shape").to_list() if has_shape else None
        for i in range(panel_df.height):
            r_pt: dict[str, Any] = {
                "_row_id": int(rids_list[i]),
                "px": _x_val(float(pt_x_coords[i])),
                "py": _y_val(float(pt_y_coords[i])),
                "raw_y": float(y_num_raw[i]),
            }
            if has_color:
                r_pt["__color"] = c_vals_list[i]
            if size_col_vals is not None:
                r_pt["__size"] = size_col_vals[i]
            if shape_col_vals is not None:
                r_pt["__shape"] = str(shape_col_vals[i])
            pt_rows.append(r_pt)

        pdf = pl.DataFrame(pt_rows)
        pt_area = max(12.0, min(260.0, float(tab.pointsizePlotBuilder) ** 2 * 5.0))
        mark_kw: dict[str, Any] = {"filled": not tab.emptyCircles, "clip": True}
        if not has_size:
            mark_kw["size"] = pt_area
        if tab.blackOutlineDataPoint and not has_shape:
            mark_kw["stroke"] = "#222222"
            mark_kw["strokeWidth"] = 0.8
        elif tab.whiteBorder and not has_shape:
            mark_kw["stroke"] = "#FFFFFF"
            mark_kw["strokeWidth"] = 0.8

        pt_tooltips: list[alt.Tooltip] = [alt.Tooltip("_row_id:Q", title="Row")]
        if x_is_temporal:
            pt_tooltips.append(jg.temporal_tooltip("px", title=x_eff_title, meta=x_meta))
        if y_is_temporal:
            pt_tooltips.append(jg.temporal_tooltip("py", title=y_eff_title, meta=y_meta))
        else:
            pt_tooltips.append(alt.Tooltip("raw_y:Q", format=".3f", title=y_eff_title))
        p_enc: dict[str, Any] = {
            **_xy_enc("px:Q", "py:Q"),
            "color": _color_enc(),
            "tooltip": pt_tooltips,
        }
        if has_color:
            p_enc["tooltip"].append(
                alt.Tooltip("__color:Q", format=".3f", title=color_title)
                if color_is_num
                else alt.Tooltip("__color:N", title=color_title)
            )
        if has_size:
            s_lo = max(10.0, tab.pointSizeMin ** 2 * 6.0)
            s_hi = max(s_lo + 10.0, tab.pointSizeMax ** 2 * 12.0)
            p_enc["size"] = alt.Size(
                "__size:Q",
                title=size_title,
                scale=alt.Scale(range=[s_lo, s_hi]),
                legend=_make_legend(size_title),
            )
        if has_shape:
            p_enc["shape"] = alt.Shape(
                "__shape:N",
                title=shape_title,
                sort=shape_levels,
                legend=_make_legend(shape_title),
            )
        if allow_selection:
            sel = alt.selection_point(name="jasp_select", fields=["_row_id"], toggle=True)
            p_enc["opacity"] = alt.when(sel).then(alt.value(max(0.08, tab.alphaPlotBuilder))).otherwise(
                alt.value(max(0.04, tab.alphaPlotBuilder * 0.25))
            )
            layer_builders["point"] = [alt.Chart(pdf).mark_point(**mark_kw).encode(**p_enc).add_params(sel)]
        else:
            mark_kw["opacity"] = max(0.08, tab.alphaPlotBuilder)
            layer_builders["point"] = [alt.Chart(pdf).mark_point(**mark_kw).encode(**p_enc)]

    # 2. RM connecting lines
    if tab.connectRMPlotBuilder and tab.isRM == "RM" and "ID" in panel_df.schema:
        ids = panel_df.get_column("ID").cast(pl.String).to_list()
        rm_rows = []
        for i in range(panel_df.height):
            r_rm: dict[str, Any] = {"ID": ids[i], "px": float(pt_x_coords[i]), "py": float(pt_y_coords[i]), "x_ord": float(x_num_raw[i])}
            if has_color:
                r_rm["__color"] = c_vals_list[i]
            rm_rows.append(r_rm)
        rdf = pl.DataFrame(rm_rows).sort(["ID", "x_ord"])
        rm_enc: dict[str, Any] = {
            **_xy_enc("px:Q", "py:Q"),
            "detail": alt.Detail("ID:N"),
            "order": alt.Order("x_ord:Q"),
            "color": _color_enc(show_leg=False) if has_color else alt.value("#555555"),
        }
        layer_builders["rm_lines"] = [
            alt.Chart(rdf)
            .mark_line(opacity=max(0.05, tab.lineRMtransparency), strokeWidth=max(0.5, tab.lineRMsize * 1.6), clip=True)
            .encode(**rm_enc)
        ]

    # 3. Boxplot
    if tab.addBoxplot and y_is_num:
        b_rows_g: list[dict[str, Any]] = []
        wh_rows_g: list[dict[str, Any]] = []
        cap_rows_g: list[dict[str, Any]] = []
        out_rows_g: list[dict[str, Any]] = []
        bw_half = max(0.04, min(0.35, 0.35 * tab.widthBoxplotPlotBuilder / n_c_lvls))
        groups_b = color_levels if (has_color and not color_is_num) else [None]
        x_unique = sorted(set(x_num_raw.tolist()))
        for xv in x_unique:
            for cl in groups_b:
                idx_c = [
                    i
                    for i in range(panel_df.height)
                    if x_num_raw[i] == xv and (cl is None or str(c_vals_list[i]) == cl) and math.isfinite(y_num_raw[i])
                ]
                if not idx_c:
                    continue
                vals = y_num_raw[idx_c]
                q1, med, q3 = r_quantile(vals, [0.25, 0.5, 0.75], qtype=7).tolist()
                iqr = q3 - q1
                coef = max(0.0, tab.outlierCoefBoxplotPlotBuilder)
                lo_f, hi_f = q1 - coef * iqr, q3 + coef * iqr
                inliers = vals[(vals >= lo_f) & (vals <= hi_f)]
                w_lo = min(float(q1), float(inliers.min())) if len(inliers) > 0 else float(q1)
                w_hi = max(float(q3), float(inliers.max())) if len(inliers) > 0 else float(q3)
                cx = float(xv) + (_dodge_offset(cl, tab.dodgeBoxplotPlotBuilder) if cl is not None else 0.0)
                cap_h = bw_half * max(0.2, min(1.0, tab.widthWhiskersPlotBuilder / max(0.1, tab.widthBoxplotPlotBuilder)))
                rb: dict[str, Any] = {"cx": cx, "x_lo": cx - bw_half, "x_hi": cx + bw_half, "q1": q1, "med": med, "q3": q3, "w_lo": w_lo, "w_hi": w_hi}
                if cl is not None:
                    rb["__color"] = cl
                b_rows_g.append(rb)
                rw1 = {"cx": cx, "v0": w_lo, "v1": q1}
                rw2 = {"cx": cx, "v0": q3, "v1": w_hi}
                rc1 = {"x0": cx - cap_h, "x1": cx + cap_h, "v": w_lo}
                rc2 = {"x0": cx - cap_h, "x1": cx + cap_h, "v": w_hi}
                if cl is not None:
                    rw1["__color"] = rw2["__color"] = rc1["__color"] = rc2["__color"] = cl
                wh_rows_g.extend([rw1, rw2])
                cap_rows_g.extend([rc1, rc2])
                if tab.outlierBoxplotPlotBuilder:
                    for ov in vals[(vals < lo_f) | (vals > hi_f)].tolist():
                        ro: dict[str, Any] = {"cx": cx, "v": float(ov)}
                        if cl is not None:
                            ro["__color"] = cl
                        out_rows_g.append(ro)
        if b_rows_g:
            bdf = pl.DataFrame(b_rows_g)
            wdf = pl.DataFrame(wh_rows_g)
            cdf = pl.DataFrame(cap_rows_g)
            lw_b = max(0.6, tab.widthLineBoxplotPlotBuilder * 1.4)
            ol_col: Any = (
                alt.value("#222222")
                if tab.blackOutlineBoxplot
                else (alt.value("#FFFFFF") if tab.whiteOutlineBoxplot else _color_enc(show_leg=False))
            )
            box_layers: list[alt.Chart] = []
            if flip:
                box_layers.append(alt.Chart(wdf).mark_rule(strokeWidth=lw_b, clip=True).encode(x=_y_channel("v0:Q", as_x=True), x2="v1:Q", y=_x_channel("cx:Q", as_y=True), color=ol_col))
                box_layers.append(alt.Chart(cdf).mark_rule(strokeWidth=lw_b, clip=True).encode(x=_y_channel("v:Q", as_x=True), y=_x_channel("x0:Q", as_y=True), y2="x1:Q", color=ol_col))
                box_layers.append(alt.Chart(bdf).mark_rect(opacity=tab.alphaBoxplotPlotBuilder, stroke="#222222" if tab.blackOutlineBoxplot else ("#FFFFFF" if tab.whiteOutlineBoxplot else None), strokeWidth=lw_b, clip=True).encode(x=_y_channel("q1:Q", as_x=True), x2="q3:Q", y=_x_channel("x_lo:Q", as_y=True), y2="x_hi:Q", fill=_fill_enc()))
                box_layers.append(alt.Chart(bdf).mark_rule(strokeWidth=lw_b + 0.8, clip=True).encode(x=_y_channel("med:Q", as_x=True), y=_x_channel("x_lo:Q", as_y=True), y2="x_hi:Q", color=ol_col))
            else:
                box_layers.append(alt.Chart(wdf).mark_rule(strokeWidth=lw_b, clip=True).encode(x=_x_channel("cx:Q", as_y=False), y=_y_channel("v0:Q", as_x=False), y2="v1:Q", color=ol_col))
                box_layers.append(alt.Chart(cdf).mark_rule(strokeWidth=lw_b, clip=True).encode(x=_x_channel("x0:Q", as_y=False), x2="x1:Q", y=_y_channel("v:Q", as_x=False), color=ol_col))
                box_layers.append(alt.Chart(bdf).mark_rect(opacity=tab.alphaBoxplotPlotBuilder, stroke="#222222" if tab.blackOutlineBoxplot else ("#FFFFFF" if tab.whiteOutlineBoxplot else None), strokeWidth=lw_b, clip=True).encode(x=_x_channel("x_lo:Q", as_y=False), x2="x_hi:Q", y=_y_channel("q1:Q", as_x=False), y2="q3:Q", fill=_fill_enc()))
                box_layers.append(alt.Chart(bdf).mark_rule(strokeWidth=lw_b + 0.8, clip=True).encode(x=_x_channel("x_lo:Q", as_y=False), x2="x_hi:Q", y=_y_channel("med:Q", as_x=False), color=ol_col))
            if out_rows_g:
                odf = pl.DataFrame(out_rows_g)
                box_layers.append(alt.Chart(odf).mark_circle(size=max(16.0, tab.outlierSizeBoxplotPlotBuilder ** 2 * 24.0), clip=True).encode(**_xy_enc("cx:Q", "v:Q"), color=ol_col))
            layer_builders["boxplot"] = box_layers

    # 4. Violin
    if tab.addViolin and y_is_num:
        v_rows_g: list[dict[str, Any]] = []
        vq_rows_g: list[dict[str, Any]] = []
        q_probs = [p for p in parse_r_numeric_vec(tab.drawQuantilesViolinPlotBuilder) if 0.0 < p < 1.0]
        v_half_max = max(0.08, min(0.38, 0.36 / n_c_lvls))
        groups_v = color_levels if (has_color and not color_is_num) else [None]
        x_unique = sorted(set(x_num_raw.tolist()))
        for xi_k, xv in enumerate(x_unique):
            for ci_k, cl in enumerate(groups_v):
                idx_c = [
                    i
                    for i in range(panel_df.height)
                    if x_num_raw[i] == xv and (cl is None or str(c_vals_list[i]) == cl) and math.isfinite(y_num_raw[i])
                ]
                if len(idx_c) < 2:
                    continue
                vals = y_num_raw[idx_c]
                if float(np.ptp(vals)) == 0.0:
                    continue
                xg, dg, _ = fft_gaussian_kde(vals, n_grid=96, cut=1.5)
                if tab.trimViolinPlotBuilder:
                    in_r = (xg >= float(vals.min())) & (xg <= float(vals.max()))
                    if int(np.sum(in_r)) >= 4:
                        xg, dg = xg[in_r], dg[in_r]
                pk = float(np.max(dg))
                if pk <= 0.0:
                    continue
                cx = float(xv) + (_dodge_offset(cl, tab.dodgeViolinPlotBuilder) if cl is not None else 0.0)
                vid = f"v_{xi_k}_{ci_k}"
                for y_pt, d_pt in zip(xg.tolist(), dg.tolist()):
                    w_pt = (d_pt / pk) * v_half_max
                    rv: dict[str, Any] = {"vid": vid, "x0": cx - w_pt, "x1": cx + w_pt, "y": y_pt}
                    if cl is not None:
                        rv["__color"] = cl
                    v_rows_g.append(rv)
                if q_probs:
                    q_vals = r_quantile(vals, q_probs, qtype=7).tolist()
                    for qv in q_vals:
                        d_at_q = float(np.interp(qv, xg, dg))
                        wq = (d_at_q / pk) * v_half_max
                        vq_rows_g.append({"x0": cx - wq, "x1": cx + wq, "y": float(qv)})
        if v_rows_g:
            vdf = pl.DataFrame(v_rows_g)
            v_layers: list[alt.Chart] = []
            if flip:
                v_layers.append(
                    alt.Chart(vdf)
                    .mark_area(opacity=tab.alphaViolinPlotBuilder * 0.65, clip=True)
                    .encode(
                        x=_y_channel("y:Q", as_x=True),
                        y=_x_channel("x0:Q", as_y=True),
                        y2="x1:Q",
                        detail=alt.Detail("vid:N"),
                        fill=_fill_enc(),
                    )
                )
            else:
                v_layers.append(
                    alt.Chart(vdf)
                    .mark_area(orient="horizontal", opacity=tab.alphaViolinPlotBuilder * 0.65, clip=True)
                    .encode(
                        x=_x_channel("x0:Q", as_y=False),
                        x2="x1:Q",
                        y=_y_channel("y:Q", as_x=False),
                        detail=alt.Detail("vid:N"),
                        fill=_fill_enc(),
                    )
                )
            if vq_rows_g:
                qdf = pl.DataFrame(vq_rows_g)
                if flip:
                    v_layers.append(alt.Chart(qdf).mark_rule(color="#222222", strokeWidth=1.0, clip=True).encode(x=_y_channel("y:Q", as_x=True), y=_x_channel("x0:Q", as_y=True), y2="x1:Q"))
                else:
                    v_layers.append(alt.Chart(qdf).mark_rule(color="#222222", strokeWidth=1.0, clip=True).encode(x=_x_channel("x0:Q", as_y=False), x2="x1:Q", y=_y_channel("y:Q", as_x=False)))
            layer_builders["violin"] = v_layers

    # 5. Summary geometries (Count, Sum, Mean, Median: bar, dash, dot, line, area, value)
    def _add_summary_family(
        stat_key: str,
        field_name: str,
        *,
        want_bar: bool,
        dodge_bar: float,
        w_bar: float,
        a_bar: float,
        want_dash: bool,
        dodge_dash: float,
        w_dash: float,
        lw_dash: float,
        a_dash: float,
        blk_dash: bool,
        want_line: bool,
        dodge_line: float,
        lw_line: float,
        a_line: float,
        blk_line: bool,
        want_area: bool,
        dodge_area: float,
        a_area: float,
        want_dot: bool,
        dodge_dot: float,
        sz_dot: float,
        a_dot: float,
        blk_dot: bool,
        wht_dot: bool,
        want_val: bool,
        fs_val: float,
        acc_val: float,
        a_val: float,
        blk_val: bool,
    ) -> None:
        if not (want_bar or want_dash or want_line or want_area or want_dot or want_val):
            return
        s_rows = _summary_groups(dodge_bar if want_bar else (dodge_dot if want_dot else dodge_line))
        if not s_rows:
            return
        sdf = pl.DataFrame(s_rows)
        if x_is_temporal:
            xs_u = sorted({float(r["x_pos_num"]) for r in s_rows})
            step_t = min((xs_u[j + 1] - xs_u[j] for j in range(len(xs_u) - 1)), default=86400.0)
            bw_h = max(1.0, 0.35 * step_t * w_bar / n_c_lvls)
        else:
            bw_h = max(0.05, min(0.4, 0.4 * w_bar / n_c_lvls))
        if want_bar:
            b_data = [
                {
                    **r,
                    "x0": _x_val(float(r["x_pos_num"]) - bw_h),
                    "x1": _x_val(float(r["x_pos_num"]) + bw_h),
                    "y0": 0.0,
                    "y1": r[field_name],
                }
                for r in s_rows
            ]
            bdf_s = pl.DataFrame(b_data)
            if flip:
                layer_builders[f"{stat_key}_bar"] = [
                    alt.Chart(bdf_s)
                    .mark_rect(opacity=a_bar, clip=True)
                    .encode(
                        x=_y_channel("y0:Q", as_x=True),
                        x2="y1:Q",
                        y=_x_channel("x0:Q", as_y=True),
                        y2="x1",
                        fill=_fill_enc(),
                    )
                ]
            else:
                layer_builders[f"{stat_key}_bar"] = [
                    alt.Chart(bdf_s)
                    .mark_rect(opacity=a_bar, clip=True)
                    .encode(
                        x=_x_channel("x0:Q", as_y=False),
                        x2="x1",
                        y=_y_channel("y0:Q", as_x=False),
                        y2="y1:Q",
                        fill=_fill_enc(),
                    )
                ]
        if want_area:
            layer_builders[f"{stat_key}_area"] = [
                alt.Chart(sdf)
                .mark_area(opacity=a_area * 0.4, clip=True)
                .encode(**_xy_enc("x_pos:Q", f"{field_name}:Q"), fill=_fill_enc())
            ]
        if want_line:
            l_enc: dict[str, Any] = {
                **_xy_enc("x_pos:Q", f"{field_name}:Q"),
                "order": alt.Order("x_ord:Q"),
                "color": _color_enc(force_black=blk_line),
            }
            layer_builders[f"{stat_key}_line"] = [
                alt.Chart(sdf).mark_line(strokeWidth=max(1.0, lw_line * 1.8), opacity=a_line, clip=True).encode(**l_enc)
            ]
        if want_dash:
            if x_is_temporal:
                xs_u = sorted({float(r["x_pos_num"]) for r in s_rows})
                step_t = min((xs_u[j + 1] - xs_u[j] for j in range(len(xs_u) - 1)), default=86400.0)
                dh = max(1.0, 0.30 * step_t * w_dash / n_c_lvls)
            else:
                dh = max(0.05, min(0.4, 0.35 * w_dash / n_c_lvls))
            d_data = [
                {**r, "x0": _x_val(float(r["x_pos_num"]) - dh), "x1": _x_val(float(r["x_pos_num"]) + dh)}
                for r in s_rows
            ]
            ddf_s = pl.DataFrame(d_data)
            if flip:
                layer_builders[f"{stat_key}_dash"] = [
                    alt.Chart(ddf_s)
                    .mark_rule(strokeWidth=max(1.5, lw_dash * 2.2), opacity=a_dash, clip=True)
                    .encode(
                        x=_y_channel(f"{field_name}:Q", as_x=True),
                        y=_x_channel("x0:Q", as_y=True),
                        y2="x1",
                        color=_color_enc(force_black=blk_dash),
                    )
                ]
            else:
                layer_builders[f"{stat_key}_dash"] = [
                    alt.Chart(ddf_s)
                    .mark_rule(strokeWidth=max(1.5, lw_dash * 2.2), opacity=a_dash, clip=True)
                    .encode(
                        x=_x_channel("x0:Q", as_y=False),
                        x2="x1",
                        y=_y_channel(f"{field_name}:Q", as_x=False),
                        color=_color_enc(force_black=blk_dash),
                    )
                ]
        if want_dot:
            stroke_d = "#222222" if blk_dot else ("#FFFFFF" if wht_dot else None)
            layer_builders[f"{stat_key}_dot"] = [
                alt.Chart(sdf)
                .mark_circle(size=max(24.0, sz_dot ** 2 * 3.5), opacity=a_dot, stroke=stroke_d, clip=True)
                .encode(**_xy_enc("x_pos:Q", f"{field_name}:Q"), color=_color_enc())
            ]
        if want_val:
            v_data = [{**r, "lbl": _format_accuracy(r[field_name], acc_val)} for r in s_rows]
            vdf_s = pl.DataFrame(v_data)
            layer_builders[f"{stat_key}_value"] = [
                alt.Chart(vdf_s)
                .mark_text(dy=-10 if not flip else 0, dx=12 if flip else 0, opacity=a_val, fontSize=max(8, min(20, int(fs_val * 0.75))), clip=True)
                .encode(**_xy_enc("x_pos:Q", f"{field_name}:Q"), text="lbl:N", color=_color_enc(force_black=blk_val, show_leg=False))
            ]

    _add_summary_family(
        "count", "count",
        want_bar=tab.addCountBar, dodge_bar=tab.dodgeCountBar, w_bar=tab.barwidthCountBar, a_bar=tab.alphaCountBar,
        want_dash=tab.addCountDash, dodge_dash=tab.dodgeCountDash, w_dash=tab.dashwidthCountDash, lw_dash=tab.linewidthCountDash, a_dash=tab.alphaCountDash, blk_dash=tab.blackOutlineCountDash,
        want_line=tab.addCountLine, dodge_line=tab.dodgeCountLine, lw_line=tab.linewidthCountLine, a_line=tab.alphaCountLine, blk_line=tab.blackOutlineCountLine,
        want_area=tab.addCountArea, dodge_area=tab.dodgeCountArea, a_area=tab.alphaCountArea,
        want_dot=tab.addCountDot, dodge_dot=tab.dodgeCountDot, sz_dot=tab.sizeCountDot, a_dot=tab.alphaCountDot, blk_dot=tab.blackOutlineCountDot, wht_dot=tab.whiteOutlineCountDot,
        want_val=tab.addCountValue, fs_val=tab.fontsizeCountValue, acc_val=tab.accuracyCountValue, a_val=tab.alphaCountValue, blk_val=tab.blackOutlineCountValue,
    )
    _add_summary_family(
        "sum", "sum",
        want_bar=tab.addSumBar, dodge_bar=tab.dodgeSumBar, w_bar=tab.widthSumBar, a_bar=tab.alphaSumBar,
        want_dash=tab.addSumDash, dodge_dash=tab.dodgeSumDash, w_dash=tab.widthSumDash, lw_dash=tab.linewidthSumDash, a_dash=tab.alphaSumDash, blk_dash=tab.blackOutlineSumDash,
        want_line=tab.addSumLine, dodge_line=tab.dodgeSumLine, lw_line=tab.linewidthSumLine, a_line=tab.alphaSumLine, blk_line=tab.blackOutlineSumLine,
        want_area=tab.addSumArea, dodge_area=tab.dodgeSumArea, a_area=tab.alphaSumArea,
        want_dot=tab.addSumDot, dodge_dot=tab.dodgeSumDot, sz_dot=tab.sizeSumDot, a_dot=tab.alphaSumDot, blk_dot=tab.blackOutlineSumDot, wht_dot=tab.whiteOutlineSumDot,
        want_val=tab.addSumValue, fs_val=tab.fontsizeSumValue, acc_val=tab.accuracySumValue, a_val=tab.alphaSumValue, blk_val=tab.blackOutlineSumValue,
    )
    _add_summary_family(
        "mean", "mean",
        want_bar=tab.addMeanBar, dodge_bar=tab.dodgeMeanBar, w_bar=tab.widthMeanBar, a_bar=tab.alphaMeanBar,
        want_dash=tab.addMeanDash, dodge_dash=tab.dodgeMeanDash, w_dash=tab.dashwidthMeanDash, lw_dash=tab.linewidthMeanDash, a_dash=tab.alphaMeanDash, blk_dash=tab.blackOutlineMeanDash,
        want_line=tab.addMeanLine, dodge_line=tab.dodgeMeanLine, lw_line=tab.linewidthMeanLine, a_line=tab.alphaMeanLine, blk_line=tab.blackOutlineMeanLine,
        want_area=tab.addMeanArea, dodge_area=tab.dodgeMeanArea, a_area=tab.alphaMeanArea,
        want_dot=tab.addMeanDot, dodge_dot=tab.dodgeMeanDot, sz_dot=tab.sizeMeanDot, a_dot=tab.alphaMeanDot, blk_dot=tab.blackOutlineMeanDot, wht_dot=tab.whiteOutlineMeanDot,
        want_val=tab.addMeanValue, fs_val=tab.fontsizeMeanValue, acc_val=tab.accuracyMeanValue, a_val=tab.alphaMeanValue, blk_val=tab.blackOutlineMeanValue,
    )
    _add_summary_family(
        "median", "median",
        want_bar=tab.addMedianBar, dodge_bar=tab.dodgeMedianBar, w_bar=tab.widthMedianBar, a_bar=tab.alphaMedianBar,
        want_dash=tab.addMedianDash, dodge_dash=tab.dodgeMedianDash, w_dash=tab.dashwidthMedianDash, lw_dash=tab.linewidthMedianDash, a_dash=tab.alphaMedianDash, blk_dash=tab.blackOutlineMedianDash,
        want_line=tab.addMedianLine, dodge_line=tab.dodgeMedianLine, lw_line=tab.linewidthMedianLine, a_line=tab.alphaMedianLine, blk_line=tab.blackOutlineMedianLine,
        want_area=tab.addMedianArea, dodge_area=tab.dodgeMedianArea, a_area=tab.alphaMedianArea,
        want_dot=tab.addMedianDot, dodge_dot=tab.dodgeMedianDot, sz_dot=tab.sizeMedianDot, a_dot=tab.alphaMedianDot, blk_dot=tab.blackOutlineMedianDot, wht_dot=tab.whiteOutlineMedianDot,
        want_val=tab.addMedianValue, fs_val=tab.fontsizeMedianValue, acc_val=tab.accuracyMedianValue, a_val=tab.alphaMedianValue, blk_val=tab.blackOutlineMedianValue,
    )

    # 6. Stacked proportions (BarStack / AreaStack in bivariate mode)
    if (tab.addBarStack or tab.addAreaStack) and has_color and not color_is_num:
        s_rows_p = _summary_groups(0.0)
        if s_rows_p:
            # Normalize per x_pos if propMode == "relative"
            x_totals: dict[float, float] = {}
            for r in s_rows_p:
                x_totals[r["x_ord"]] = x_totals.get(r["x_ord"], 0.0) + abs(r["sum"])
            p_rows = []
            for r in s_rows_p:
                tot = x_totals.get(r["x_ord"], 1.0) or 1.0
                val_p = (r["sum"] / tot) if tab.propMode == "relative" else r["sum"]
                p_rows.append({"x_pos": _x_val(float(r["x_ord"])), "__color": r["__color"], "val": val_p})
            pdf_st = pl.DataFrame(p_rows)
            if tab.addBarStack:
                layer_builders["barstack"] = [
                    alt.Chart(pdf_st)
                    .mark_bar(opacity=tab.alphaBarStack, clip=True)
                    .encode(**_xy_enc("x_pos:Q", "val:Q"), color=_color_enc())
                ]
            if tab.addAreaStack:
                layer_builders["areastack"] = [
                    alt.Chart(pdf_st)
                    .mark_area(opacity=tab.alphaAreaStack, clip=True)
                    .encode(**_xy_enc("x_pos:Q", "val:Q"), color=_color_enc())
                ]

    # 7. Error bars & Ribbons (Range, SD, SEM, 95% CI)
    for key_eb, enabled_eb, lo_f, hi_f, dodge_eb, w_eb, lw_eb, a_eb, blk_eb in (
        ("range_errorbar", tab.addRangeErrorBar, "min", "max", tab.dodgeRangeErrorBar, tab.widthRangeErrorBar, tab.linewidthRangeErrorBar, tab.transparencyRangeErrorBar, tab.blackOutlineRangeErrorBar),
        ("sd_errorbar", tab.addSDErrorBar, "sd_lo", "sd_hi", tab.dodgeSDErrorBar, tab.widthSDErrorBar, tab.linewidthSDErrorBar, tab.transparencySDErrorBar, tab.blackOutlineSDErrorBar),
        ("sem_errorbar", tab.addSEMErrorBar, "se_lo", "se_hi", tab.dodgeSEMErrorBar, tab.widthSEMErrorBar, tab.linewidthSEMErrorBar, tab.transparencySEMErrorBar, tab.blackOutlineSEMErrorBar),
        ("ci95_errorbar", tab.addCI95ErrorBar, "ci_lo", "ci_hi", tab.dodgeCI95ErrorBar, tab.widthCI95ErrorBar, tab.linewidthCI95ErrorBar, tab.transparencyCI95ErrorBar, tab.blackOutlineCI95ErrorBar),
    ):
        if enabled_eb:
            erows = _summary_groups(dodge_eb)
            if erows:
                edf = pl.DataFrame(erows)
                if x_is_temporal:
                    xs_u = sorted({float(r["x_pos_num"]) for r in erows})
                    step_t = min((xs_u[j + 1] - xs_u[j] for j in range(len(xs_u) - 1)), default=86400.0)
                    cap_h = max(1.0, 0.25 * step_t * w_eb / n_c_lvls)
                else:
                    cap_h = max(0.03, min(0.25, 0.3 * w_eb / n_c_lvls))
                caps = []
                for r in erows:
                    c_lo = {"x0": _x_val(float(r["x_pos_num"]) - cap_h), "x1": _x_val(float(r["x_pos_num"]) + cap_h), "v": r[lo_f]}
                    c_hi = {"x0": _x_val(float(r["x_pos_num"]) - cap_h), "x1": _x_val(float(r["x_pos_num"]) + cap_h), "v": r[hi_f]}
                    if "__color" in r:
                        c_lo["__color"] = c_hi["__color"] = r["__color"]
                    caps.extend([c_lo, c_hi])
                cdf_e = pl.DataFrame(caps)
                col_e = _color_enc(force_black=blk_eb, show_leg=False)
                lw_e = max(0.8, lw_eb * 1.5)
                if flip:
                    layer_builders[key_eb] = [
                        alt.Chart(edf).mark_rule(strokeWidth=lw_e, opacity=a_eb, clip=True).encode(x=_y_channel(f"{lo_f}:Q", as_x=True), x2=f"{hi_f}:Q", y=_x_channel("x_pos:Q", as_y=True), color=col_e),
                        alt.Chart(cdf_e).mark_rule(strokeWidth=lw_e, opacity=a_eb, clip=True).encode(x=_y_channel("v:Q", as_x=True), y=_x_channel("x0:Q", as_y=True), y2="x1", color=col_e),
                    ]
                else:
                    layer_builders[key_eb] = [
                        alt.Chart(edf).mark_rule(strokeWidth=lw_e, opacity=a_eb, clip=True).encode(x=_x_channel("x_pos:Q", as_y=False), y=_y_channel(f"{lo_f}:Q", as_x=False), y2=f"{hi_f}:Q", color=col_e),
                        alt.Chart(cdf_e).mark_rule(strokeWidth=lw_e, opacity=a_eb, clip=True).encode(x=_x_channel("x0:Q", as_y=False), x2="x1", y=_y_channel("v:Q", as_x=False), color=col_e),
                    ]

    for key_rb, enabled_rb, lo_f, hi_f, a_rb, blk_rb in (
        ("range_ribbon", tab.addRangeRibbon, "min", "max", tab.alphaRangeRibbon, tab.blackOutlineRangeRibbon),
        ("sd_ribbon", tab.addSdRibbon, "sd_lo", "sd_hi", tab.alphaSdRibbon, tab.blackOutlineSdRibbon),
        ("sem_ribbon", tab.addSemRibbon, "se_lo", "se_hi", tab.alphaSemRibbon, tab.blackOutlineSemRibbon),
        ("ci95_ribbon", tab.addCi95Ribbon, "ci_lo", "ci_hi", tab.alphaCi95Ribbon, tab.blackOutlineCi95Ribbon),
    ):
        if enabled_rb:
            rrows = _summary_groups(0.0)
            if len(rrows) >= 2:
                rdf_b = pl.DataFrame(rrows)
                if flip:
                    layer_builders[key_rb] = [
                        alt.Chart(rdf_b).mark_area(orient="horizontal", opacity=a_rb, clip=True).encode(x=_y_channel(f"{lo_f}:Q", as_x=True), x2=f"{hi_f}:Q", y=_x_channel("x_pos:Q", as_y=True), fill=_fill_enc(force_black=blk_rb, show_leg=False))
                    ]
                else:
                    layer_builders[key_rb] = [
                        alt.Chart(rdf_b).mark_area(opacity=a_rb, clip=True).encode(x=_x_channel("x_pos:Q", as_y=False), y=_y_channel(f"{lo_f}:Q", as_x=False), y2=f"{hi_f}:Q", fill=_fill_enc(force_black=blk_rb, show_leg=False))
                    ]

    # 8. Curve fit (`lm` / `loess`)
    if tab.addCurveFitPlotBuilder and y_is_num:
        cf_rows: list[dict[str, Any]] = []
        groups_cf = color_levels if (has_color and not color_is_num and tab.colorByGroup not in ("x", "y")) else [None]
        for cl in groups_cf:
            idx_c = [
                i
                for i in range(panel_df.height)
                if (cl is None or str(c_vals_list[i]) == cl) and math.isfinite(x_num_raw[i]) and math.isfinite(y_num_raw[i])
            ]
            if len(idx_c) < 2:
                continue
            fit = fit_smoother_1d(x_num_raw[idx_c], y_num_raw[idx_c], method=tab.curvaFitMethod, ci_level=0.95)
            if fit is None:
                continue
            xg, yh, clo, chi = fit
            for xv, yv, lv, hv in zip(xg.tolist(), yh.tolist(), clo.tolist(), chi.tolist()):
                r_cf: dict[str, Any] = {"x": _x_val(xv), "y": yv, "lo": lv, "hi": hv}
                if cl is not None:
                    r_cf["__color"] = cl
                cf_rows.append(r_cf)
        if cf_rows:
            cf_df = pl.DataFrame(cf_rows)
            cf_layers: list[alt.Chart] = []
            if tab.seCurveFit:
                if flip:
                    cf_layers.append(alt.Chart(cf_df).mark_area(orient="horizontal", opacity=max(0.05, tab.transparencyCurveFit), clip=True).encode(x=_y_channel("lo:Q", as_x=True), x2="hi:Q", y=_x_channel("x:Q", as_y=True), fill=_fill_enc(force_black=tab.blackOutlineCurveFit, show_leg=False)))
                else:
                    cf_layers.append(alt.Chart(cf_df).mark_area(opacity=max(0.05, tab.transparencyCurveFit), clip=True).encode(x=_x_channel("x:Q", as_y=False), y=_y_channel("lo:Q", as_x=False), y2="hi:Q", fill=_fill_enc(force_black=tab.blackOutlineCurveFit, show_leg=False)))
            cf_layers.append(
                alt.Chart(cf_df)
                .mark_line(strokeWidth=max(1.0, tab.linewidthCurveFit * 1.8), clip=True)
                .encode(**_xy_enc("x:Q", "y:Q"), color=_color_enc(force_black=tab.blackOutlineCurveFit, show_leg=False))
            )
            layer_builders["curve_fit"] = cf_layers

    # 9. Stat ellipse
    if tab.addStatEllipse and x_is_num and y_is_num:
        ell_rows: list[dict[str, Any]] = []
        groups_el = color_levels if (has_color and not color_is_num) else [None]
        for ci_k, cl in enumerate(groups_el):
            idx_c = [i for i in range(panel_df.height) if (cl is None or str(c_vals_list[i]) == cl)]
            if len(idx_c) < 3:
                continue
            ep = _compute_stat_ellipse(
                x_num_raw[idx_c],
                y_num_raw[idx_c],
                ellipse_type=tab.ellipseType,
                level=tab.levelEllipse,
            )
            if ep is None:
                continue
            ex, ey = ep
            for pt_i, (xv, yv) in enumerate(zip(ex.tolist(), ey.tolist())):
                r_el: dict[str, Any] = {"eid": f"e_{ci_k}", "ord": pt_i, "x": xv, "y": yv}
                if cl is not None:
                    r_el["__color"] = cl
                ell_rows.append(r_el)
        if ell_rows:
            edf_el = pl.DataFrame(ell_rows)
            layer_builders["stat_ellipse"] = [
                alt.Chart(edf_el)
                .mark_line(strokeWidth=1.8, fillOpacity=max(0.0, min(0.8, tab.fillEllipse)), clip=True)
                .encode(
                    **_xy_enc("x:Q", "y:Q"),
                    detail=alt.Detail("eid:N"),
                    order=alt.Order("ord:Q"),
                    color=_color_enc(show_leg=False),
                    fill=_fill_enc(show_leg=False),
                )
            ]

    # 10. Reference lines & Identity line
    if tab.addReferenceLinePlotBuilder:
        ref_layers: list[alt.Chart] = []
        ref_col = sanitize_css_color(tab.colorReferenceLine, "#A9A9A9")
        ref_lw = max(0.6, tab.linewidhtReferenceLines * 1.4)
        for xv in parse_r_numeric_vec(tab.xReferenceLine):
            rdf_x = pl.DataFrame({"v": [xv]})
            enc_rx = {"y": alt.Y("v:Q", axis=x_axis_obj, scale=x_scale, title=x_title)} if flip else {"x": alt.X("v:Q", axis=x_axis_obj, scale=x_scale, title=x_title)}
            ref_layers.append(alt.Chart(rdf_x).mark_rule(color=ref_col, strokeDash=[5, 4], strokeWidth=ref_lw, clip=True).encode(**enc_rx))
        for yv in parse_r_numeric_vec(tab.yReferenceLine):
            rdf_y = pl.DataFrame({"v": [yv]})
            enc_ry = {"x": alt.X("v:Q", axis=y_axis_obj, scale=y_scale, title=y_title)} if flip else {"y": alt.Y("v:Q", axis=y_axis_obj, scale=y_scale, title=y_title)}
            ref_layers.append(alt.Chart(rdf_y).mark_rule(color=ref_col, strokeDash=[5, 4], strokeWidth=ref_lw, clip=True).encode(**enc_ry))
        if ref_layers:
            layer_builders["reference_lines"] = ref_layers

    if tab.addIdentityLinePlotBuilder and x_is_num and y_is_num and len(x_num_raw) > 0:
        x0, x1 = float(np.min(x_num_raw)), float(np.max(x_num_raw))
        y0, y1 = float(np.min(y_num_raw)), float(np.max(y_num_raw))
        idf = (
            pl.DataFrame({"x": [x0, x1], "y": [y1, y0]})
            if tab.reversedirectionIdentityLine
            else pl.DataFrame({"x": [x0, x1], "y": [y0, y1]})
        )
        layer_builders["identity_line"] = [
            alt.Chart(idf)
            .mark_line(color=sanitize_css_color(tab.colorIdentityLine, "#A9A9A9"), strokeWidth=1.5, strokeDash=[4, 3], clip=True)
            .encode(**_xy_enc("x:Q", "y:Q"))
        ]

    # 11. Point data labels
    if has_label:
        lbl_vals = panel_df.get_column("__label").cast(pl.String).to_list()
        l_rows = []
        for i in range(panel_df.height):
            lv = str(lbl_vals[i] or "").strip()
            if not lv:
                continue
            r_l: dict[str, Any] = {"px": _x_val(float(pt_x_coords[i])), "py": _y_val(float(pt_y_coords[i])), "lbl": lv}
            if has_color:
                r_l["__color"] = c_vals_list[i]
            l_rows.append(r_l)
        if l_rows:
            ldf = pl.DataFrame(l_rows)
            layer_builders["point_labels"] = [
                alt.Chart(ldf)
                .mark_text(dy=-8, fontSize=max(7, min(18, int(tab.fontsizeDataLabels * 2.5))), clip=True)
                .encode(**_xy_enc("px:Q", "py:Q"), text="lbl:N", color=_color_enc(show_leg=False))
            ]

    # Assemble layers in requested `layerOrder`
    desired = [tok.strip() for tok in tab.layerOrder.split(",") if tok.strip()] if tab.layerOrder.strip() else []
    ordered_keys = [k for k in desired if k in layer_builders] + [k for k in layer_builders if k not in desired]
    layers: list[alt.Chart] = []
    for k in ordered_keys:
        layers.extend(layer_builders[k])

    # Fallback if user assigned X & Y without ticking a geometry checkbox yet
    if not layers and panel_df.height > 0:
        fallback_df = pl.DataFrame(
            {
                "px": [_x_val(float(v)) for v in pt_x_coords.tolist()],
                "py": [_y_val(float(v)) for v in pt_y_coords.tolist()],
            }
        )
        layers.append(alt.Chart(fallback_df).mark_circle(size=36, opacity=0.6, clip=True).encode(**_xy_enc("px:Q", "py:Q")))

    # 12. Custom text annotations (`annotationPlotBuilder`)
    def _matches_panel(row: dict[str, Any], c_keys: tuple[str, ...], r_keys: tuple[str, ...], g_keys: tuple[str, ...]) -> bool:
        for role, keys in (("col", c_keys), ("row", r_keys), ("grid", g_keys)):
            req = ""
            for k in keys:
                val = coerce_single_str(row.get(k), "").strip()
                if val:
                    req = val
                    break
            if req and panel_facet_vals.get(role) not in ("", req):
                return False
        return True

    for ann in tab.annotationPlotBuilder:
        txt = coerce_single_str(ann.get("annotationText"), "").strip()
        if not txt:
            continue
        if not _matches_panel(ann, ("ColumnAnnotation", "RMColumnAnnotation"), ("RowAnnotation", "RMRowAnnotation"), ("GridAnnotation", "RMGridAnnotation")):
            continue
        ax = coerce_optional_float(ann.get("annotationX"))
        ay = coerce_optional_float(ann.get("annotationY"))
        if ax is None or ay is None or not (math.isfinite(ax) and math.isfinite(ay)):
            continue
        # R categorical axis positions are 1-based -> convert to 0-based when X is categorical
        ax_eff = ax - 1.0 if not x_is_num else ax
        ay_eff = ay - 1.0 if not y_is_num else ay
        adf_t = pl.DataFrame({"x": [ax_eff], "y": [ay_eff], "lbl": [txt]})
        fs_a = max(8, min(24, int(round(coerce_float(ann.get("annotationSize"), 4.5) * 2.5))))
        col_a = sanitize_css_color(coerce_single_str(ann.get("colorText"), "black"), "#000000")
        layers.append(alt.Chart(adf_t).mark_text(fontSize=fs_a, color=col_a, clip=True).encode(**_xy_enc("x:Q", "y:Q"), text="lbl:N"))

    # 13. Custom comparison lines (`annotationLineList`)
    for ln in tab.annotationLineList:
        if not _matches_panel(ln, ("ColumnAnnotationCompLine", "RMColumnCompLine"), ("RowAnnotationCompLine", "RMRowCompLine"), ("GridAnnotationCompLine", "RMGridCompLine")):
            continue
        x0_l = coerce_optional_float(ln.get("xAnnotation"))
        x1_l = coerce_optional_float(ln.get("xendAnnotation"))
        y0_l = coerce_optional_float(ln.get("yAnnotation"))
        y1_l = coerce_optional_float(ln.get("yendAnnotation"))
        if None in (x0_l, x1_l, y0_l, y1_l):
            continue
        assert x0_l is not None and x1_l is not None and y0_l is not None and y1_l is not None
        if not x_is_num:
            x0_l, x1_l = x0_l - 1.0, x1_l - 1.0
        seg_df = pl.DataFrame({"x": [x0_l, x1_l], "y": [y0_l, y1_l]})
        col_l = sanitize_css_color(coerce_single_str(ln.get("colorAnnotationLine"), "black"), "#000000")
        layers.append(alt.Chart(seg_df).mark_line(color=col_l, strokeWidth=1.6, clip=True).encode(**_xy_enc("x:Q", "y:Q")))
        lbl_l = coerce_single_str(ln.get("textAnnotationline"), "").strip()
        if lbl_l:
            dist_l = coerce_float(ln.get("textDistanceAnnotationLine"), 0.5)
            fs_l = max(8, min(22, int(round(coerce_float(ln.get("textSizeAnnotationLine"), 5.5) * 2.2))))
            tdf_l = pl.DataFrame({"x": [0.5 * (x0_l + x1_l)], "y": [0.5 * (y0_l + y1_l) + dist_l * (y_span * 0.08)], "lbl": [lbl_l]})
            layers.append(alt.Chart(tdf_l).mark_text(color=col_l, fontSize=fs_l, clip=True).encode(**_xy_enc("x:Q", "y:Q"), text="lbl:N"))

    # 14. Pairwise P-value brackets (`pairwiseComparisons`)
    if tab.pairwiseComparisons and not x_is_num and y_is_num:
        x_map = {lv: i for i, lv in enumerate(x_levels)}
        pv_col = sanitize_css_color(tab.labelcolor, "#000000")
        pv_fs = max(8, min(20, int(round(tab.labelSizePValue * 2.4))))
        bracket_idx = 0
        for cmp in tab.pairwiseComparisons:
            if not _matches_panel(cmp, ("ColumnPValue", "RMColumnPValue"), ("RowPValue", "RMRowPValue"), ("GridPValue", "RMGridPValue")):
                continue
            g1 = coerce_single_str(cmp.get("group1"), "").strip()
            g2 = coerce_single_str(cmp.get("group2"), "").strip()
            padj = coerce_single_str(cmp.get("pAdj"), "").strip()
            if g1 not in x_map or g2 not in x_map or not padj:
                continue
            x1_b, x2_b = float(x_map[g1]), float(x_map[g2])
            y_b = float(tab.yPositionPValue) + bracket_idx * float(tab.stepDistance) * y_span
            tip = max(0.01, coerce_float(cmp.get("tipLengthPValue"), 0.03)) * y_span
            lw_p = max(0.8, coerce_float(cmp.get("bracketSizePValue"), 0.3) * 3.0)
            bdf_p = pl.DataFrame({"x": [x1_b, x1_b, x2_b, x2_b], "y": [y_b - tip, y_b, y_b, y_b - tip], "o": [0, 1, 2, 3]})
            layers.append(alt.Chart(bdf_p).mark_line(color=pv_col, strokeWidth=lw_p, clip=True).encode(**_xy_enc("x:Q", "y:Q"), order=alt.Order("o:Q")))
            tdf_p = pl.DataFrame({"x": [0.5 * (x1_b + x2_b)], "y": [y_b + 0.03 * y_span], "lbl": [padj]})
            layers.append(alt.Chart(tdf_p).mark_text(color=pv_col, fontSize=pv_fs, clip=True).encode(**_xy_enc("x:Q", "y:Q"), text="lbl:N"))
            bracket_idx += 1

    chart_p: alt.Chart | alt.LayerChart = (
        alt.layer(*layers).properties(width=panel_width, height=panel_height, title=panel_title)
        if len(layers) > 1
        else layers[0].properties(width=panel_width, height=panel_height, title=panel_title)
    )
    if isinstance(chart_p, alt.LayerChart):
        res_kw: dict[str, str] = {}
        if has_color:
            res_kw["color"] = "shared"
            res_kw["fill"] = "shared"
        if has_size:
            res_kw["size"] = "shared"
        if has_shape:
            res_kw["shape"] = "shared"
        if res_kw:
            chart_p = chart_p.resolve_scale(**res_kw).resolve_legend(**res_kw)
    return chart_p


def _parse_limits(lo_s: str, hi_s: str) -> tuple[float, float] | None:
    lo = coerce_optional_float(lo_s)
    hi = coerce_optional_float(hi_s)
    if lo is not None and hi is not None and math.isfinite(lo) and math.isfinite(hi) and hi > lo:
        return (lo, hi)
    return None


def _parse_breaks(fr_s: str, to_s: str, by_s: str) -> list[float] | None:
    fr = coerce_optional_float(fr_s)
    to = coerce_optional_float(to_s)
    by = coerce_optional_float(by_s)
    if fr is None or to is None or by is None:
        return None
    if not (math.isfinite(fr) and math.isfinite(to) and math.isfinite(by) and by > 0.0 and to > fr):
        return None
    n_steps = int(math.floor((to - fr) / by)) + 1
    if n_steps < 2 or n_steps > 200:
        return None
    return [float(fr + i * by) for i in range(n_steps)]


# ── Per-Tab Cached @jasp.step Worker ─────────────────────────────────────────


@jasp.step(cache="auto")
def build_plot_builder_tab_step(
    sub: jasp.DatasetView,
    canonical_spec_json: str,
) -> dict[str, Any]:
    """Build ONE Plot Builder tab chart from its per-tab projected dataset & canonical spec (CAS-safe!)."""
    tab = PlotBuilderTabSpec.model_validate_json(canonical_spec_json)

    # 1. Load & prepare DataFrame (RM wide->long vs Non-RM)
    if tab.isRM == "RM":
        df_base, level_orders, err = _build_rm_long_frame(sub, tab)
        if err or df_base is None:
            return {"error": err or "Could not construct repeated-measures dataset."}
        x_var = tab.xVarRM
        y_var = "Value"
        cols_var = tab.colSplitRM
        rows_var = tab.rowSplitRM
        grid_var = tab.gridVarRM
        group_var = tab.groupVarRM
    else:
        df_base = sub.to_polars(include_row_id=True)
        level_orders = {}
        x_var = tab.variableXPlotBuilder
        y_var = tab.variableYPlotBuilder
        cols_var = tab.columnsvariableSplitPlotBuilder
        rows_var = tab.rowsvariableSplitPlotBuilder
        grid_var = tab.gridVariablePlotBuilder
        group_var = tab.variableColorPlotBuilder

    if not x_var and not y_var:
        return {"empty": True}

    # Resolve active color variable according to `colorByGroup`
    color_by = tab.colorByGroup
    if color_by == "grouping":
        color_var = group_var
    elif color_by == "x":
        color_var = x_var
    elif color_by == "y":
        color_var = y_var
    elif color_by == "splitColumn":
        color_var = cols_var
    elif color_by == "splitRow":
        color_var = rows_var
    else:
        color_var = ""

    size_var = tab.sizeVariablePlotBuilder if tab.sizeByVariable else ""
    shape_var = tab.pointShapeVariable if tab.shapebyVariable else ""
    label_var = tab.labelVariablePlotBuilder

    # Drop NAs on active plotting columns (excluding optional labelVar, matching Classic lines 147-151)
    active_non_label = [
        c
        for c in dict.fromkeys([x_var, y_var, color_var, cols_var, rows_var, grid_var, size_var, shape_var])
        if c and c in df_base.schema
    ]
    if active_non_label:
        mask = pl.lit(True)
        for c in active_non_label:
            expr = pl.col(c).is_not_null()
            if df_base.schema[c].is_float():
                expr = expr & pl.col(c).is_finite()
            mask = mask & expr
        df = df_base.filter(mask)
    else:
        df = df_base

    if df.height == 0:
        return {"error": "No complete observations available after filtering missing values."}

    def _disp(col: str) -> str:
        if not col:
            return ""
        if col == "Value":
            return "Value"
        if col in sub.columns:
            return sub.display_name(col)
        return jasp.decode(col)

    def _levels_of(col: str) -> list[str]:
        str_vals = series_to_str_list(df.get_column(col))
        if col in level_orders:
            raw_set = set(str_vals)
            return [lv for lv in level_orders[col] if lv in raw_set]
        if col in sub.columns:
            ord_lvls = ordered_levels_for_col(sub, col)
            raw_set = set(str_vals)
            present = [lv for lv in ord_lvls if lv in raw_set]
            for v in str_vals:
                if v not in present:
                    present.append(v)
            return present
        seen: list[str] = []
        for v in str_vals:
            if v not in seen:
                seen.append(v)
        return seen

    def _meta_of(col: str) -> jasp.ColumnMeta | None:
        if col and col != "Value" and col in sub.columns:
            try:
                return sub.column_meta(col)
            except Exception:
                return None
        return None

    x_type_decl = tab.variableXPlotBuilder_types[0] if tab.variableXPlotBuilder_types else ""
    y_type_decl = tab.variableYPlotBuilder_types[0] if tab.variableYPlotBuilder_types else ""
    c_type_decl = tab.variableColorPlotBuilder_types[0] if tab.variableColorPlotBuilder_types else ""

    x_meta = _meta_of(x_var)
    y_meta = _meta_of(y_var)
    color_meta = _meta_of(color_var)
    size_meta = _meta_of(size_var)

    x_is_temporal = bool(x_var and x_var in df.schema and is_temporal_column(df.get_column(x_var), x_meta, x_type_decl))
    y_is_temporal = bool(y_var and y_var in df.schema and y_var != "Value" and is_temporal_column(df.get_column(y_var), y_meta, y_type_decl))
    x_is_num = False if x_is_temporal else bool(x_var and x_var in df.schema and is_numeric_column(df.get_column(x_var), x_type_decl))
    y_is_num = False if y_is_temporal else bool(y_var and y_var in df.schema and (y_var == "Value" or is_numeric_column(df.get_column(y_var), y_type_decl)))
    color_is_num = bool(color_var and color_var in df.schema and is_numeric_column(df.get_column(color_var), c_type_decl))

    # Build standardized working columns `__x_num`/`__x_str`, `__y_num`/`__y_str`, `__color`, etc.
    extra_cols: list[pl.Series] = []
    x_levels: list[str] = []
    y_levels: list[str] = []
    color_levels: list[str] = []
    shape_levels: list[str] = []

    if x_var and x_var in df.schema:
        if x_is_temporal:
            extra_cols.append(pl.Series("__x_num", series_to_epoch_seconds(df.get_column(x_var)), dtype=pl.Float64))
        elif x_is_num:
            extra_cols.append(series_to_numeric_float(df.get_column(x_var), x_meta, name="__x_num"))
        else:
            x_lvls_raw = _levels_of(x_var)
            x_strs = series_to_str_list(df.get_column(x_var))
            x_strs, x_levels = _apply_label_map(x_strs, x_lvls_raw, tab.xAxisLabelRenamer, "originalXLabel", "newXLabel")
            extra_cols.append(pl.Series("__x_str", x_strs))
    if y_var and y_var in df.schema:
        if y_is_temporal:
            extra_cols.append(pl.Series("__y_num", series_to_epoch_seconds(df.get_column(y_var)), dtype=pl.Float64))
        elif y_is_num:
            extra_cols.append(series_to_numeric_float(df.get_column(y_var), y_meta, name="__y_num"))
        else:
            y_lvls_raw = _levels_of(y_var)
            y_strs = series_to_str_list(df.get_column(y_var))
            y_strs, y_levels = _apply_label_map(y_strs, y_lvls_raw, tab.yAxisLabelRenamer, "originalYLabel", "newYLabel")
            extra_cols.append(pl.Series("__y_str", y_strs))

    # Optional X/Y category sorting by mean/median
    if tab.enableSort and not x_is_num and not x_is_temporal and y_is_num and x_levels:
        x_s_col = next(s for s in extra_cols if s.name == "__x_str").to_list()
        y_n_col = next(s for s in extra_cols if s.name == "__y_num").to_numpy()
        agg_fn = np.median if tab.aggregationFun == "median" else np.mean
        scores = {
            lv: float(agg_fn(y_n_col[np.array([v == lv for v in x_s_col], dtype=bool)]))
            for lv in x_levels
            if any(v == lv for v in x_s_col)
        }
        x_levels = sorted(x_levels, key=lambda lv: scores.get(lv, 0.0), reverse=(tab.sortXLabelsOrder == "Decreasing"))

    if tab.enableSortY and not y_is_num and not y_is_temporal and x_is_num and y_levels:
        y_s_col = next(s for s in extra_cols if s.name == "__y_str").to_list()
        x_n_col = next(s for s in extra_cols if s.name == "__x_num").to_numpy()
        agg_fn = np.median if tab.aggregationFunY == "median" else np.mean
        scores_y = {
            lv: float(agg_fn(x_n_col[np.array([v == lv for v in y_s_col], dtype=bool)]))
            for lv in y_levels
            if any(v == lv for v in y_s_col)
        }
        y_levels = sorted(y_levels, key=lambda lv: scores_y.get(lv, 0.0), reverse=(tab.sortYLabelsOrder == "Decreasing"))

    # Univariate convenience columns
    if bool(x_var) != bool(y_var):
        u_col = y_var if (y_var and not x_var) else x_var
        u_is_num = y_is_num if (y_var and not x_var) else x_is_num
        u_is_temp = y_is_temporal if (y_var and not x_var) else x_is_temporal
        u_meta = y_meta if (y_var and not x_var) else x_meta
        if u_is_temp:
            extra_cols.append(pl.Series("__u_num", series_to_epoch_seconds(df.get_column(u_col)), dtype=pl.Float64))
        elif u_is_num:
            extra_cols.append(series_to_numeric_float(df.get_column(u_col), u_meta, name="__u_num"))
        else:
            u_src = next(s for s in extra_cols if s.name in ("__x_str", "__y_str"))
            extra_cols.append(u_src.alias("__u_str"))

    if color_var and color_var in df.schema:
        if color_is_num:
            extra_cols.append(series_to_numeric_float(df.get_column(color_var), color_meta, name="__color"))
        else:
            c_lvls_raw = _levels_of(color_var)
            c_strs = series_to_str_list(df.get_column(color_var))
            c_strs, color_levels = _apply_label_map(c_strs, c_lvls_raw, tab.colorLabelRenamer, "originalColorLabel", "newColorLabel")
            extra_cols.append(pl.Series("__color", c_strs))

    if size_var and size_var in df.schema:
        extra_cols.append(series_to_numeric_float(df.get_column(size_var), size_meta, name="__size"))
    if shape_var and shape_var in df.schema:
        shape_levels = _levels_of(shape_var)
        extra_cols.append(pl.Series("__shape", series_to_str_list(df.get_column(shape_var))))
    if label_var and label_var in df.schema:
        extra_cols.append(pl.Series("__label", series_to_str_list(df.get_column(label_var))))
    if cols_var and cols_var in df.schema:
        extra_cols.append(pl.Series("__facet_col", series_to_str_list(df.get_column(cols_var))))
    if rows_var and rows_var in df.schema:
        extra_cols.append(pl.Series("__facet_row", series_to_str_list(df.get_column(rows_var))))
    if grid_var and grid_var in df.schema:
        extra_cols.append(pl.Series("__facet_grid", series_to_str_list(df.get_column(grid_var))))

    work_df = df.with_columns(extra_cols)

    # Shared numeric domains across panels (when `scales == "fixed"`)
    x_dom_global: tuple[float, float] | None = None
    y_dom_global: tuple[float, float] | None = None
    if x_is_num and "__x_num" in work_df.schema:
        xa = work_df.get_column("__x_num").to_numpy()
        x_lo, x_hi = float(np.min(xa)), float(np.max(xa))
        xr = x_hi - x_lo if x_hi > x_lo else 1.0
        x_dom_global = (x_lo - max(0.0, tab.XPaddingFirst) * xr, x_hi + max(0.0, tab.XPaddingSecond) * xr)
    if y_is_num and "__y_num" in work_df.schema:
        ya = work_df.get_column("__y_num").to_numpy()
        y_lo, y_hi = float(np.min(ya)), float(np.max(ya))
        # Expand upper Y limit automatically if P-value brackets sit above data
        if tab.pairwiseComparisons:
            y_top_pv = float(tab.yPositionPValue) + max(0, len(tab.pairwiseComparisons) - 1) * float(tab.stepDistance) * max(1.0, y_hi - y_lo)
            y_hi = max(y_hi, y_top_pv * 1.05)
        yr = y_hi - y_lo if y_hi > y_lo else 1.0
        y_dom_global = (y_lo - max(0.0, tab.YPaddingFirst) * yr, y_hi + max(0.0, tab.YPaddingSecond) * yr)

    x_title = tab.titleXPlotBuilder.strip() or _disp(x_var)
    y_title = tab.titleYPlotBuilder.strip() or _disp(y_var)
    color_title = _disp(color_var)
    size_title = _disp(size_var)
    shape_title = _disp(shape_var)

    w_px = max(180, min(1400, int(round(tab.widthPlotBuilder))))
    h_px = max(160, min(1200, int(round(tab.heightPlotBuilder))))

    has_cols = bool(cols_var and cols_var in work_df.schema)
    has_rows = bool(rows_var and rows_var in work_df.schema)
    has_grid = bool(grid_var and grid_var in work_df.schema)

    # ── Faceting Dispatch ────────────────────────────────────────────────────
    if has_grid:
        g_levels = _levels_of(grid_var)
        g_disp = _disp(grid_var)
        ncol = max(1, coerce_int(tab.ncolFacetWrap, 0))
        if ncol <= 1 and len(g_levels) > 1:
            ncol = min(3, len(g_levels))
        free_x = tab.scalesFacetWrap in ("free", "free_x")
        free_y = tab.scalesFacetWrap in ("free", "free_y")
        cw = max(160, min(360, int(w_px // max(1, min(ncol, len(g_levels)))) + 60))
        ch = max(150, min(300, h_px))

        panels_g: list[alt.Chart | alt.LayerChart] = []
        for gl in g_levels:
            p_df = work_df.filter(pl.col("__facet_grid") == gl)
            if p_df.height == 0:
                continue
            panels_g.append(
                _render_single_panel(
                    p_df,
                    tab,
                    x_var=x_var,
                    y_var=y_var,
                    color_var=color_var,
                    size_var=size_var,
                    shape_var=shape_var,
                    label_var=label_var,
                    x_is_num=x_is_num,
                    y_is_num=y_is_num,
                    color_is_num=color_is_num,
                    x_levels=x_levels,
                    y_levels=y_levels,
                    color_levels=color_levels,
                    shape_levels=shape_levels,
                    x_title=x_title,
                    y_title=y_title,
                    color_title=color_title,
                    size_title=size_title,
                    shape_title=shape_title,
                    x_domain_num=None if free_x else x_dom_global,
                    y_domain_num=None if free_y else y_dom_global,
                    panel_title=f"{g_disp}: {gl}",
                    panel_width=cw,
                    panel_height=ch,
                    allow_selection=False,
                    panel_facet_vals={"grid": gl},
                    x_meta=x_meta,
                    y_meta=y_meta,
                    x_is_temporal=x_is_temporal,
                    y_is_temporal=y_is_temporal,
                )
            )
        rows_v = []
        for i in range(0, len(panels_g), ncol):
            chunk = panels_g[i : i + ncol]
            rows_v.append(alt.hconcat(*chunk, spacing=10) if len(chunk) > 1 else chunk[0])
        chart: Any = alt.vconcat(*rows_v, spacing=10) if len(rows_v) > 1 else rows_v[0]
        if color_var:
            chart = chart.resolve_scale(color="shared", fill="shared").resolve_legend(color="shared", fill="shared")
        if tab.titlePlotBuilder.strip():
            chart = chart.properties(title=tab.titlePlotBuilder.strip())
        return {
            "chart": chart,
            "caption": tab.captionPlotBuilder.strip() or None,
            "width": min(1200, cw * min(ncol, max(1, len(panels_g))) + 80),
            "height": min(1200, ch * max(1, len(rows_v)) + 60),
        }

    if has_cols or has_rows:
        c_lvls = _levels_of(cols_var) if has_cols else ["__all__"]
        r_lvls = _levels_of(rows_var) if has_rows else ["__all__"]
        c_hdr = tab.xAxisTitleSplit.strip() or _disp(cols_var)
        r_hdr = tab.yAxisTitleSplit.strip() or _disp(rows_var)
        free_x = tab.scales in ("free", "free_x")
        free_y = tab.scales in ("free", "free_y")
        cw = max(170, min(360, int(w_px // max(1, len(c_lvls))) + 60))
        ch = max(150, min(300, int(h_px // max(1, len(r_lvls))) + 40))

        vrows_s: list[Any] = []
        for rl in r_lvls:
            hcells_s: list[Any] = []
            for cl in c_lvls:
                p_df = work_df
                if has_cols:
                    p_df = p_df.filter(pl.col("__facet_col") == cl)
                if has_rows:
                    p_df = p_df.filter(pl.col("__facet_row") == rl)
                t_parts = []
                if has_cols:
                    t_parts.append(f"{c_hdr}: {cl}")
                if has_rows:
                    t_parts.append(f"{r_hdr}: {rl}")
                if p_df.height == 0:
                    hcells_s.append(
                        alt.Chart(pl.DataFrame({"t": ["No data"]}))
                        .mark_text(size=11)
                        .encode(text="t:N")
                        .properties(width=cw, height=ch, title=" | ".join(t_parts))
                    )
                    continue
                hcells_s.append(
                    _render_single_panel(
                        p_df,
                        tab,
                        x_var=x_var,
                        y_var=y_var,
                        color_var=color_var,
                        size_var=size_var,
                        shape_var=shape_var,
                        label_var=label_var,
                        x_is_num=x_is_num,
                        y_is_num=y_is_num,
                        color_is_num=color_is_num,
                        x_levels=x_levels,
                        y_levels=y_levels,
                        color_levels=color_levels,
                        shape_levels=shape_levels,
                        x_title=x_title,
                        y_title=y_title,
                        color_title=color_title,
                        size_title=size_title,
                        shape_title=shape_title,
                        x_domain_num=None if free_x else x_dom_global,
                        y_domain_num=None if free_y else y_dom_global,
                        panel_title=" | ".join(t_parts),
                        panel_width=cw,
                        panel_height=ch,
                        allow_selection=False,
                        panel_facet_vals={"col": cl if has_cols else "", "row": rl if has_rows else ""},
                        x_meta=x_meta,
                        y_meta=y_meta,
                        x_is_temporal=x_is_temporal,
                        y_is_temporal=y_is_temporal,
                    )
                )
            vrows_s.append(alt.hconcat(*hcells_s, spacing=10) if len(hcells_s) > 1 else hcells_s[0])
        chart = alt.vconcat(*vrows_s, spacing=10) if len(vrows_s) > 1 else vrows_s[0]
        if color_var:
            chart = chart.resolve_scale(color="shared", fill="shared").resolve_legend(color="shared", fill="shared")
        if tab.titlePlotBuilder.strip():
            chart = chart.properties(title=tab.titlePlotBuilder.strip())
        return {
            "chart": chart,
            "caption": tab.captionPlotBuilder.strip() or None,
            "width": min(1200, cw * len(c_lvls) + 80),
            "height": min(1200, ch * len(r_lvls) + 60),
        }

    # Unsplit single chart (supports full interactive `_row_id` + `jasp_select` brushing!)
    chart_single = _render_single_panel(
        work_df,
        tab,
        x_var=x_var,
        y_var=y_var,
        color_var=color_var,
        size_var=size_var,
        shape_var=shape_var,
        label_var=label_var,
        x_is_num=x_is_num,
        y_is_num=y_is_num,
        color_is_num=color_is_num,
        x_levels=x_levels,
        y_levels=y_levels,
        color_levels=color_levels,
        shape_levels=shape_levels,
        x_title=x_title,
        y_title=y_title,
        color_title=color_title,
        size_title=size_title,
        shape_title=shape_title,
        x_domain_num=x_dom_global,
        y_domain_num=y_dom_global,
        panel_title=tab.titlePlotBuilder.strip(),
        panel_width=w_px,
        panel_height=h_px,
        allow_selection=True,
        panel_facet_vals={},
        x_meta=x_meta,
        y_meta=y_meta,
        x_is_temporal=x_is_temporal,
        y_is_temporal=y_is_temporal,
    )
    return {
        "chart": chart_single,
        "caption": tab.captionPlotBuilder.strip() or None,
        "width": w_px,
        "height": h_px,
    }


# ── Combined Plot Grid Composer (rowSpecifications + fullRowSpecifications) ──


def _spec_with_tag(spec: dict[str, Any], tag: str, hoisted_datasets: dict[str, Any]) -> dict[str, Any]:
    """Return a clean selection-free copy of a Vega-Lite spec with optional subplot label tag.

    Hoists top-level `datasets` into `hoisted_datasets` and removes `$schema`/`config` so embedded
    sub-views inside `hconcat`/`vconcat` compile cleanly under strict Vega-Lite v6.
    """
    clean = strip_selection_params(spec)
    clean.pop("$schema", None)
    clean.pop("config", None)
    sub_datasets = clean.pop("datasets", None)
    if isinstance(sub_datasets, dict):
        hoisted_datasets.update(sub_datasets)
    if tag:
        existing = clean.get("title")
        if isinstance(existing, str) and existing.strip():
            clean["title"] = f"{tag}. {existing}"
        elif isinstance(existing, dict) and existing.get("text"):
            clean["title"] = f"{tag}. {existing['text']}"
        else:
            clean["title"] = tag
    return clean


def _build_combined_grid_spec(
    charts_by_id: dict[str, alt.Chart | alt.LayerChart | alt.HConcatChart | alt.VConcatChart],
    opts: PlotBuilderOptions,
) -> dict[str, Any] | None:
    """Compose multi-tab Plot Grid Vega-Lite v6 spec from `rowSpecifications` and `fullRowSpecifications`."""
    spacing = max(4, min(60, int(round(opts.plot_spacing))))
    specs_by_id = {pid: ch.to_dict(validate=False) for pid, ch in charts_by_id.items()}
    hoisted_datasets: dict[str, Any] = {}

    col_grid: dict[str, Any] | None = None
    valid_cols = [
        r for r in opts.row_specifications if coerce_single_str(r.get("plotIDs"), "").strip()
    ]
    if valid_cols:
        col_blocks: list[dict[str, Any]] = []
        for cspec in valid_cols:
            pids = parse_csv_str_list(cspec.get("plotIDs"))
            lbls = parse_csv_str_list(cspec.get("labelsColumn"))
            sub_specs: list[dict[str, Any]] = []
            for idx, pid in enumerate(pids):
                if pid in specs_by_id:
                    tag = lbls[idx] if (len(lbls) == len(pids) and lbls[idx]) else ""
                    sub_specs.append(_spec_with_tag(specs_by_id[pid], tag, hoisted_datasets))
            if len(sub_specs) == 1:
                col_blocks.append(sub_specs[0])
            elif len(sub_specs) > 1:
                col_blocks.append({"vconcat": sub_specs, "spacing": spacing})
        if len(col_blocks) == 1:
            col_grid = col_blocks[0]
        elif len(col_blocks) > 1:
            col_grid = {"hconcat": col_blocks, "spacing": spacing}

    row_grid: dict[str, Any] | None = None
    valid_rows = [
        r for r in opts.full_row_specifications if coerce_single_str(r.get("plotIDsFullRow"), "").strip()
    ]
    if valid_rows:
        row_blocks: list[dict[str, Any]] = []
        for rspec in valid_rows:
            pids = parse_csv_str_list(rspec.get("plotIDsFullRow"))
            lbls = parse_csv_str_list(rspec.get("labelsFullRow"))
            sub_specs = []
            for idx, pid in enumerate(pids):
                if pid in specs_by_id:
                    tag = lbls[idx] if (len(lbls) == len(pids) and lbls[idx]) else ""
                    sub_specs.append(_spec_with_tag(specs_by_id[pid], tag, hoisted_datasets))
            if len(sub_specs) == 1:
                row_blocks.append(sub_specs[0])
            elif len(sub_specs) > 1:
                row_blocks.append({"hconcat": sub_specs, "spacing": spacing})
        if len(row_blocks) == 1:
            row_grid = row_blocks[0]
        elif len(row_blocks) > 1:
            row_grid = {"vconcat": row_blocks, "spacing": spacing}

    if col_grid is None and row_grid is None:
        return None
    if col_grid is not None and row_grid is not None:
        combined: dict[str, Any] = {"vconcat": [col_grid, row_grid], "spacing": spacing}
    else:
        combined = col_grid if col_grid is not None else row_grid  # type: ignore[assignment]

    combined["$schema"] = "https://vega.github.io/schema/vega-lite/v6.json"
    if hoisted_datasets:
        combined["datasets"] = hoisted_datasets
    if opts.get_common_legend:
        # Inspect embedded color/fill encodings: if all sub-views share the same discrete domain,
        # harmonize scale.range and legend to the first palette so a true common legend merges
        # cleanly with 0 Vega-Lite scale/legend conflict warnings.
        color_domains: set[tuple[str, ...]] = set()
        has_continuous_color = False
        canonical_range: list[str] | None = None
        canonical_legend: Any = None

        def _collect_color_meta(node: Any) -> None:
            nonlocal has_continuous_color, canonical_range, canonical_legend
            if isinstance(node, dict):
                enc = node.get("encoding")
                if isinstance(enc, dict):
                    for ch_name in ("color", "fill"):
                        ch_enc = enc.get(ch_name)
                        if isinstance(ch_enc, dict) and "field" in ch_enc:
                            if ch_enc.get("type") == "quantitative":
                                has_continuous_color = True
                            sc = ch_enc.get("scale")
                            if isinstance(sc, dict) and isinstance(sc.get("domain"), list):
                                dom = tuple(str(x) for x in sc["domain"])
                                color_domains.add(dom)
                                if canonical_range is None and isinstance(sc.get("range"), list):
                                    canonical_range = list(sc["range"])
                                if canonical_legend is None and "legend" in ch_enc and ch_enc["legend"] is not None:
                                    canonical_legend = ch_enc["legend"]
                for val in node.values():
                    _collect_color_meta(val)
            elif isinstance(node, list):
                for item in node:
                    _collect_color_meta(item)

        def _apply_common_palette(node: Any) -> None:
            if isinstance(node, dict):
                enc = node.get("encoding")
                if isinstance(enc, dict):
                    for ch_name in ("color", "fill"):
                        ch_enc = enc.get(ch_name)
                        if isinstance(ch_enc, dict) and "field" in ch_enc:
                            sc = ch_enc.get("scale")
                            if isinstance(sc, dict) and canonical_range is not None:
                                sc["range"] = list(canonical_range)
                            if canonical_legend is not None:
                                ch_enc["legend"] = dict(canonical_legend) if isinstance(canonical_legend, dict) else canonical_legend
                for val in node.values():
                    _apply_common_palette(val)
            elif isinstance(node, list):
                for item in node:
                    _apply_common_palette(item)

        _collect_color_meta(combined)
        if not has_continuous_color and len(color_domains) == 1:
            _apply_common_palette(combined)
            combined["resolve"] = {
                "scale": {"color": "shared", "fill": "shared"},
                "legend": {"color": "shared", "fill": "shared"},
            }
    return combined


# ── Main @jasp.analysis Entry Point ──────────────────────────────────────────


@jasp.analysis("jaspPlotBuilder")
def jasp_plot_builder(data: jasp.Dataset, opts: PlotBuilderOptions) -> jasp.Report:
    """Complete NEO Python port of Official `jaspDescriptives::jaspPlotBuilder`."""
    report = jasp.Report()

    tabs = opts.plot_builder_tab
    if not tabs:
        report.callout(
            "plot_builder_empty",
            "Add at least one plot tab and assign X or Y variables to build a plot.",
            level="info",
            title="Plot Builder",
        )
        return report

    charts_by_id: dict[str, Any] = {}
    available_ids: list[str] = []

    # CRITICAL CAS INVARIANT (AGENTS.md §4.1):
    # Loop over PlotBuilderTab OUTSIDE @jasp.step, project ONLY each tab's columns,
    # and strip UI-only tab label (`value`) before calling `build_plot_builder_tab_step`!
    for t_idx, tab in enumerate(tabs):
        jasp.check_cancelled()
        tab_id_label = tab.value.strip() or f"Plot {t_idx + 1}"
        tab_cols = tab.referenced_columns()

        if not tab_cols:
            continue

        missing_cols = [c for c in tab_cols if c not in data.columns]
        if missing_cols:
            report.callout(
                safe_slug_id("plot_builder_err", tab_id_label, t_idx),
                f"Column(s) not found in dataset: {', '.join(data.display_name(c) for c in missing_cols)}.",
                level="warning",
                title=tab_id_label,
            )
            continue

        sub = data.select(tab_cols)
        canonical_json = tab.canonical_render_spec_json()
        out = build_plot_builder_tab_step(sub, canonical_json)

        node_id = safe_slug_id("plot_builder_tab", tab_id_label, t_idx)
        if out.get("empty"):
            continue
        if "error" in out:
            report.callout(f"{node_id}_err", out["error"], level="warning", title=tab_id_label)
            continue

        charts_by_id[tab_id_label] = out["chart"]
        available_ids.append(tab_id_label)
        report.plot(
            node_id,
            tab_id_label,
            out["chart"],
            caption=out.get("caption"),
            width=out["width"],
            height=out["height"],
        )

    if available_ids:
        report.callout(
            "plot_builder_available_ids",
            f"Available Plot IDs: {', '.join(available_ids)}",
            level="info",
            title="Available Plot IDs",
        )

        # Combined Plot Grid if rowSpecifications or fullRowSpecifications are specified
        grid_spec = _build_combined_grid_spec(charts_by_id, opts)
        if grid_spec is not None:
            report.plot(
                "plot_builder_grid",
                "Combined Plot Grid",
                grid_spec,
                width=max(240, min(1600, int(round(opts.layout_width)))),
                height=max(200, min(1400, int(round(opts.layout_height)))),
            )
    else:
        report.callout(
            "plot_builder_no_vars",
            "Assign X-Axis and/or Y-Axis variables in a plot tab to display a figure.",
            level="info",
            title="Plot Builder",
        )

    return report
