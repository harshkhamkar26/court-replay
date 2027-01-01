"""Parametric NBA and FIBA basketball court geometry in centre-origin metres.

Coordinate convention:
- Origin (0, 0): centre of the midcourt jump-ball circle.
- +x: toward the right basket (+court_length / 2).
- +y: toward the near sideline / bottom (+court_width / 2).
"""

from dataclasses import dataclass
import math
import numpy as np


@dataclass(frozen=True)
class CourtSpec:
    league: str
    court_length: float
    court_width: float
    paint_width: float
    paint_depth: float
    ft_circle_radius: float
    centre_circle_radius: float
    three_arc_radius: float
    corner_three_y: float
    restricted_radius: float
    rim_offset_from_baseline: float
    backboard_offset_from_baseline: float
    backboard_width: float
    rim_radius: float = 0.2286

    @property
    def half_length(self) -> float:
        return self.court_length / 2

    @property
    def half_width(self) -> float:
        return self.court_width / 2

    @property
    def half_court_area(self) -> float:
        return self.half_length * self.court_width

    @property
    def three_break_dx(self) -> float:
        """Horizontal distance from rim centre to where the corner-3 meets the arc."""
        return math.sqrt(self.three_arc_radius**2 - self.corner_three_y**2)


COURT_PRESETS: dict[str, CourtSpec] = {
    "nba": CourtSpec(
        league="nba",
        court_length=28.65,
        court_width=15.24,
        paint_width=4.88,
        paint_depth=5.79,
        ft_circle_radius=1.83,
        centre_circle_radius=1.83,
        three_arc_radius=7.24,
        corner_three_y=6.71,
        restricted_radius=1.22,
        rim_offset_from_baseline=1.60,
        backboard_offset_from_baseline=1.22,
        backboard_width=1.83,
    ),
    "fiba": CourtSpec(
        league="fiba",
        court_length=28.00,
        court_width=15.00,
        paint_width=4.90,
        paint_depth=5.80,
        ft_circle_radius=1.80,
        centre_circle_radius=1.80,
        three_arc_radius=6.75,
        corner_three_y=6.60,
        restricted_radius=1.25,
        rim_offset_from_baseline=1.575,
        backboard_offset_from_baseline=1.20,
        backboard_width=1.80,
    ),
}


def get_court_spec(
    league: str = "nba",
    court_length: float | None = None,
    court_width: float | None = None,
) -> CourtSpec:
    key = league.lower()
    if key not in COURT_PRESETS:
        raise ValueError(f"unsupported league preset {league!r}; choose nba or fiba")
    base = COURT_PRESETS[key]
    if court_length is None and court_width is None:
        return base
    length = base.court_length if court_length is None else float(court_length)
    width = base.court_width if court_width is None else float(court_width)
    if not math.isfinite(length + width) or length < 16 or width < 10:
        raise ValueError("court too small for regulation markings")
    return CourtSpec(
        **{
            **base.__dict__,
            "court_length": length,
            "court_width": width,
        }
    )


def rim_position(side: str, spec: CourtSpec | None = None) -> tuple[float, float]:
    spec = spec or COURT_PRESETS["nba"]
    if side not in ("left", "right"):
        raise ValueError("side must be left or right")
    sign = -1.0 if side == "left" else 1.0
    return (sign * (spec.half_length - spec.rim_offset_from_baseline), 0.0)


def paint_polygon(side: str, spec: CourtSpec | None = None) -> np.ndarray:
    spec = spec or COURT_PRESETS["nba"]
    if side not in ("left", "right"):
        raise ValueError("side must be left or right")
    sign = -1.0 if side == "left" else 1.0
    base_x = sign * spec.half_length
    ft_x = base_x - sign * spec.paint_depth
    x0, x1 = sorted((base_x, ft_x))
    hy = spec.paint_width / 2
    return np.array([[x0, -hy], [x1, -hy], [x1, hy], [x0, hy]], dtype=float)


def landmarks(
    length: float = 28.65,
    width: float = 15.24,
    league: str = "nba",
) -> dict[str, tuple[float, float]]:
    spec = get_court_spec(league, length, width)
    hl, hw = spec.half_length, spec.half_width
    hp = spec.paint_width / 2
    cr = spec.centre_circle_radius
    p: dict[str, tuple[float, float]] = {
        "centre_spot": (0.0, 0.0),
        "halfcourt_far": (0.0, -hw),
        "halfcourt_near": (0.0, hw),
        "centre_circle_top": (0.0, -cr),
        "centre_circle_bottom": (0.0, cr),
        "centre_circle_left": (-cr, 0.0),
        "centre_circle_right": (cr, 0.0),
    }
    break_dx = spec.three_break_dx
    for side, sign in (("left", -1.0), ("right", 1.0)):
        base_x = sign * hl
        ft_x = base_x - sign * spec.paint_depth
        rx = base_x - sign * spec.rim_offset_from_baseline
        x0, x1 = sorted((base_x, ft_x))
        p[f"{side}_corner_far"] = (base_x, -hw)
        p[f"{side}_corner_near"] = (base_x, hw)
        p[f"{side}_paint_top_left"] = (x0, -hp)
        p[f"{side}_paint_top_right"] = (x1, -hp)
        p[f"{side}_paint_bottom_left"] = (x0, hp)
        p[f"{side}_paint_bottom_right"] = (x1, hp)
        p[f"{side}_ft_line_center"] = (ft_x, 0.0)
        p[f"{side}_ft_circle_top"] = (ft_x, -spec.ft_circle_radius)
        p[f"{side}_ft_circle_bottom"] = (ft_x, spec.ft_circle_radius)
        p[f"{side}_ft_circle_apex"] = (ft_x - sign * spec.ft_circle_radius, 0.0)
        p[f"{side}_three_corner_far"] = (base_x, -spec.corner_three_y)
        p[f"{side}_three_corner_near"] = (base_x, spec.corner_three_y)
        break_x = rx - sign * break_dx
        p[f"{side}_three_break_far"] = (break_x, -spec.corner_three_y)
        p[f"{side}_three_break_near"] = (break_x, spec.corner_three_y)
        p[f"{side}_three_top_of_key"] = (rx - sign * spec.three_arc_radius, 0.0)
        p[f"{side}_rim_ground_proj"] = (rx, 0.0)
    return p


LANDMARKS = landmarks()
