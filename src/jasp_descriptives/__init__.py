"""NEO JASP Python Descriptives module (`jaspDescriptivesNeo`)."""

from importlib.resources import files
from pathlib import Path

import jasp

from .descriptives import DescriptivesOptions, descriptives

_UI_DIR = Path(str(files("jasp_descriptives") / "jaspDescriptivesNeo"))

MODULE = jasp.JaspModule(
    name="jaspDescriptivesNeo",
    version="0.1.0",
    analyses={
        "Descriptives": descriptives,
    },
    isolation="shared",
    ui_dir=_UI_DIR if _UI_DIR.is_dir() else None,
)

__all__ = [
    "MODULE",
    "DescriptivesOptions",
    "descriptives",
]
