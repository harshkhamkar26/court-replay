import pytest

from court_replay.colours import (
    COURT_COLOURS,
    PAINT_COLOUR,
    contrast,
    control_tints,
    delta_e,
    display_colours,
)


def test_contrast_and_separation():
    colours = display_colours({"home": "#120808", "away": "#1A0A0A"})
    for role in ("home", "away"):
        for bg in (*COURT_COLOURS, PAINT_COLOUR):
            assert contrast(colours[role], bg) >= 4.5
    assert delta_e(colours["home"], colours["away"]) >= 25.0


def test_control_tints_fallback_for_grey_white():
    tints = control_tints({"home": "#CCCCCC", "away": "#DDDDDD"})
    assert tints["home"] != tints["away"]
    assert delta_e(tints["home"], tints["away"]) >= 25.0
