"""Display-only jersey adjustments enforcing WCAG contrast against hardwood."""

import colorsys
import numpy as np

# Dark-slate broadcast hardwood palette keeps markers & telemetry crisp.
COURT_COLOURS = ("#2B241E", "#332A22")
PAINT_COLOUR = "#1E2D3B"
UNKNOWN_COLOUR = "#8F9CA3"


def _rgb(colour: str) -> np.ndarray:
    return np.array([int(colour[i : i + 2], 16) / 255 for i in (1, 3, 5)])


def _linear(rgb: np.ndarray) -> np.ndarray:
    return np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)


def contrast(a: str, b: str) -> float:
    la, lb = [float(_linear(_rgb(c)) @ [0.2126, 0.7152, 0.0722]) for c in (a, b)]
    return (max(la, lb) + 0.05) / (min(la, lb) + 0.05)


def _lab(colour: str) -> np.ndarray:
    xyz = _linear(_rgb(colour)) @ np.array(
        [
            [0.4124564, 0.2126729, 0.0193339],
            [0.3575761, 0.7151522, 0.1191920],
            [0.1804375, 0.0721750, 0.9503041],
        ]
    )
    xyz /= np.array([0.95047, 1.0, 1.08883])
    f = np.where(xyz > (6 / 29) ** 3, np.cbrt(xyz), xyz / (3 * (6 / 29) ** 2) + 4 / 29)
    return np.array([116 * f[1] - 16, 500 * (f[0] - f[1]), 200 * (f[1] - f[2])])


def delta_e(a: str, b: str) -> float:
    return float(np.linalg.norm(_lab(a) - _lab(b)))


def _hex(rgb) -> str:
    return "#" + "".join(
        f"{v:02X}" for v in np.clip(np.rint(np.array(rgb) * 255), 0, 255).astype(int)
    )


def _lift(colour: str) -> str:
    surfaces = (*COURT_COLOURS, PAINT_COLOUR)
    h, l, s = colorsys.rgb_to_hls(*_rgb(colour))
    while min(contrast(colour, c) for c in surfaces) < 4.5 and l < 1.0:
        l = min(1.0, l + 0.005)
        colour = _hex(colorsys.hls_to_rgb(h, l, s))
    return colour


def display_colours(kits: dict[str, str]) -> dict[str, str]:
    result = {
        "home": "#F04E5C",
        "away": "#4C9BFF",
        "referee": "#F7C948",
        "ball": "#FF8C32",
        **kits,
    }
    result["home"] = _lift(result["home"])
    result["away"] = _lift(result["away"])
    if delta_e(result["home"], result["away"]) < 25:
        h, _, s = colorsys.rgb_to_hls(*_rgb(result["away"]))
        for offset in (0.15, 0.3, 0.5, 0.65, 0.8, 0.0):
            candidate = _lift(
                _hex(colorsys.hls_to_rgb((h + offset) % 1, 0.55, max(0.7, s)))
            )
            if delta_e(result["home"], candidate) >= 25:
                result["away"] = candidate
                break
    result["unknown"] = UNKNOWN_COLOUR
    return result


def control_tints(colours: dict[str, str]) -> dict[str, str]:
    """Distinguishable translucent regions on dark hardwood and paint."""
    pair = {role: colours[role] for role in ("home", "away")}
    for bg in (*COURT_COLOURS, PAINT_COLOUR):
        tinted = [
            _hex(0.30 * _rgb(pair[role]) + 0.70 * _rgb(bg))
            for role in ("home", "away")
        ]
        if delta_e(*tinted) < 20:
            return {"home": "#FF6B5E", "away": "#56B4FF"}
    return pair
