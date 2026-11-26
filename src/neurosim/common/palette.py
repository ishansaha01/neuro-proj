"""Colours shared by every figure and by the interactive viewer.

One source of truth, so a saved PNG and the viewer draw the same tissue in the same colour.
"""

from __future__ import annotations

# One colour per `head.types.Tissue` value: a neutral for the coupling medium, then seven
# categorical hues in a fixed order (checked for colour-vision-deficiency separation; every
# figure names each tissue in a legend, so colour is never the only cue).
TISSUE_COLORS: tuple[str, ...] = (
    "#e1e0d9",
    "#2a78d6",
    "#eb6834",
    "#1baf7a",
    "#eda100",
    "#e87ba4",
    "#008300",
    "#6250d6",
)
# Single-hue ramp, light to dark, for every magnitude map.
MAGNITUDE_COLORS: tuple[str, ...] = (
    "#f4f8fe",
    "#cde2fb",
    "#86b6ef",
    "#3987e5",
    "#1c5cab",
    "#0d366b",
)
INK = "#0b0b0b"
MUTED_INK = "#52514e"
TASK_BAND = "#e1e0d9"
# Categorical hues for line series, in order of use.
BLUE = "#2a78d6"
ORANGE = "#eb6834"
GREEN = "#1baf7a"
VIOLET = "#6250d6"
