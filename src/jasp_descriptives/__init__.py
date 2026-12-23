"""NEO JASP Python Descriptives module (`jaspDescriptivesNeo`)."""

from importlib.resources import files
from pathlib import Path

import jasp

from .descriptives import DescriptivesOptions, descriptives
from .flexplot import FlexplotOptions, flexplot
from .plot_builder import PlotBuilderOptions, PlotBuilderTabSpec, jasp_plot_builder
from .raincloud_plots import RaincloudPlotsOptions, raincloud_plots
from .time_series import DescriptivesTimeSeriesOptions, descriptives_time_series

_UI_DIR = Path(str(files("jasp_descriptives") / "jaspDescriptivesNeo"))

MODULE = jasp.JaspModule(
    name="jaspDescriptivesNeo",
    version="0.1.0",
    analyses={
        "Descriptives": descriptives,
        "raincloudPlots": raincloud_plots,
        "DescriptivesTimeSeries": descriptives_time_series,
        "flexplot": flexplot,
        "jaspPlotBuilder": jasp_plot_builder,
    },
    isolation="shared",
    ui_dir=_UI_DIR if _UI_DIR.is_dir() else None,
)

__all__ = [
    "MODULE",
    "DescriptivesOptions",
    "DescriptivesTimeSeriesOptions",
    "FlexplotOptions",
    "PlotBuilderOptions",
    "PlotBuilderTabSpec",
    "RaincloudPlotsOptions",
    "descriptives",
    "descriptives_time_series",
    "flexplot",
    "jasp_plot_builder",
    "raincloud_plots",
]
