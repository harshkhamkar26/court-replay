"""Anti-aliased Skia hardwood basketball court renderer shared by viewer & MP4 export."""

from dataclasses import dataclass
import math

import numpy as np
import skia

from . import stats
from .colours import COURT_COLOURS, PAINT_COLOUR, control_tints, display_colours
from .extract.court_model import get_court_spec, rim_position
from .tracking import Clip


@dataclass
class RenderOptions:
    width: int = 1920
    height: int = 1080
    labels: str | bool = True
    trails: bool = False
    trail_seconds: float = 3.0
    heatmap: str | None = None
    shape: bool = False
    hud: bool = True
    selected_track: int | None = None
    playback_speed: float = 1.0
    compact_hud: bool = False
    control: bool = False
    lines: bool = False
    pressure: bool = False

    @property
    def label_mode(self) -> str:
        return (
            "id"
            if self.labels is True
            else "off"
            if self.labels is False
            else str(self.labels)
        )

    def __post_init__(self):
        if self.label_mode not in ("id", "speed", "off"):
            raise ValueError("labels must be id, speed or off")
        if self.heatmap not in (None, "home", "away", "selected"):
            raise ValueError("heatmap must be None, home, away, or selected")


def _colour(hex_colour: str, alpha: float = 1.0):
    return skia.ColorSetARGB(
        round(255 * alpha), *[int(hex_colour[i : i + 2], 16) for i in (1, 3, 5)]
    )


def _paint(colour, width: float = 0):
    p = skia.Paint(Color=colour, AntiAlias=True)
    if width:
        p.setStyle(skia.Paint.kStroke_Style)
        p.setStrokeWidth(width)
    return p


def _typeface(families):
    for family in families:
        face = skia.Typeface.MakeFromName(family, skia.FontStyle())
        if face is not None:
            return face
    return skia.Typeface.MakeFromName(None, skia.FontStyle())


@dataclass
class _TrackSamples:
    role: str
    frames: np.ndarray
    points: np.ndarray
    eligible: np.ndarray
    first: int
    last: int


class Renderer:
    def __init__(self, clip: Clip):
        self.clip = clip
        self.spec = get_court_spec(
            clip.meta.league, clip.meta.court_length, clip.meta.court_width
        )
        self.colours = display_colours(
            {"home": clip.meta.home.colour, "away": clip.meta.away.colour}
        )
        self.control_colours = control_tints(self.colours)
        self._font = _typeface(
            ("Helvetica Neue", "Arial", "DejaVu Sans", "Liberation Sans", "sans-serif")
        )
        self._mono = _typeface(
            ("Menlo", "Consolas", "DejaVu Sans Mono", "Liberation Mono", "monospace")
        )
        self._static = {}
        self._surfaces = {}
        self._fonts = {}
        self._heats = {r: stats.heatmap(clip, r) for r in ("home", "away")}
        self._heat_images = {}
        self._summary = stats.summary(clip)
        self._positions = stats.position_series(clip).to_dict("records")
        self._smooth = {
            (r.frame, r.track_id): r.speed_mps
            for r in stats.smoothed_speed(clip).itertuples(index=False)
        }
        self._shares, self._passes = stats.cumulative_team_stats(clip)
        self._kin = {
            (r.frame, r.track_id): (r.speed_mps, r.cum_distance_m)
            for r in stats.track_kinematics(clip).itertuples(index=False)
        }
        self._active_screens: dict[int, list[tuple[int, int]]] = {}
        for ev in self._summary["screen_events"]:
            for f in range(ev["start_frame"], ev["end_frame"] + 1):
                self._active_screens.setdefault(f, []).append(
                    (ev["screener_track_id"], ev["defender_track_id"])
                )
        self._trails: dict[int, _TrackSamples] = {}
        for track, group in clip.frames.groupby("track_id", sort=False):
            frames = group.frame.to_numpy()
            eligible = group.observed.to_numpy() & clip._usable[frames]
            self._trails[int(track)] = _TrackSamples(
                str(group.role.iloc[0]),
                frames,
                group[["x", "y"]].to_numpy(),
                eligible,
                int(frames[0]),
                int(frames[-1]),
            )
        self._court_layer(RenderOptions())

    def _geometry(self, opts: RenderOptions):
        if opts.width <= 0 or opts.height <= 0:
            raise ValueError("image dimensions must be positive")
        available = opts.width * (0.74 if opts.hud and not opts.compact_hud else 1.0)
        height = opts.height * (0.90 if opts.hud and opts.compact_hud else 1.0)
        margin = (
            min(available * 0.025, height * 0.03)
            if opts.compact_hud
            else min(available * 0.05, height * 0.09)
        )
        scale = min(
            (available - 2 * margin) / self.clip.meta.court_length,
            (height - 2 * margin) / self.clip.meta.court_width,
        )
        return available / 2, height / 2, scale, available

    def court_to_px(
        self, x: float, y: float, opts: RenderOptions
    ) -> tuple[float, float]:
        cx, cy, scale, _ = self._geometry(opts)
        return cx + x * scale, cy + y * scale

    # Alias for parity with pitch-replay consumers.
    pitch_to_px = court_to_px

    def _get_font(self, size: float, mono: bool = False):
        key = (mono, round(float(size), 1))
        font = self._fonts.get(key)
        if font is None:
            font = skia.Font(self._mono if mono else self._font, key[1])
            self._fonts[key] = font
        return font

    def _get_surface(self, width: int, height: int):
        key = (width, height)
        entry = self._surfaces.get(key)
        if entry is None:
            buf = np.empty((height, width, 4), dtype=np.uint8)
            info = skia.ImageInfo.Make(
                width, height, skia.ColorType.kRGBA_8888_ColorType, skia.AlphaType.kPremul_AlphaType
            )
            surface = skia.Surface.MakeRasterDirect(info, buf)
            entry = (surface, buf)
            self._surfaces = {key: entry}
        return entry

    def _text(self, canvas, text, x, y, size, colour="#E9F0F2", mono=False):
        s = str(text)
        if s.endswith(" km/h"):
            number, unit = s.split(" ", 1)
            font = self._get_font(size, mono)
            canvas.drawString(number, x, y, font, _paint(_colour(colour)))
            canvas.drawString(
                " " + unit,
                x + font.measureText(number),
                y,
                self._get_font(size * 0.72, mono),
                _paint(_colour(colour)),
            )
            return
        canvas.drawString(
            s,
            x,
            y,
            self._get_font(size, mono),
            _paint(_colour(colour)),
        )

    def _hud_text(
        self, canvas, text, x, y, size, colour="#E9F0F2", mono=False, right=None
    ):
        right = self._hud_edge if right is None else min(right, self._hud_edge)
        font = self._get_font(size, mono)
        text = str(text)
        if x + font.measureText(text) > right:
            while text and x + font.measureText(text + "…") > right:
                text = text[:-1]
            text = text + "…" if text else ""
        self._text(canvas, text, x, y, size, colour, mono)

    def _court_layer(self, opts: RenderOptions):
        key = (opts.width, opts.height, opts.hud, opts.compact_hud)
        if key in self._static:
            return self._static[key]
        surface = skia.Surface(opts.width, opts.height)
        canvas = surface.getCanvas()
        canvas.clear(_colour("#0B1117"))

        cx, cy, scale, _ = self._geometry(opts)
        sp = self.spec
        hl, hw = sp.half_length, sp.half_width
        hp = sp.paint_width / 2
        lw = max(0.055, 1.5 / scale)

        canvas.save()
        canvas.translate(cx, cy)
        canvas.scale(scale, scale)

        # Apron border around the hardwood
        apron = skia.Rect.MakeLTRB(-hl - 0.8, -hw - 0.8, hl + 0.8, hw + 0.8)
        canvas.drawRect(apron, _paint(_colour("#141B22")))

        # Hardwood court planks
        court_rect = skia.Rect.MakeLTRB(-hl, -hw, hl, hw)
        canvas.drawRect(court_rect, _paint(_colour(COURT_COLOURS[0])))
        n_strips = 18
        strip_h = sp.court_width / n_strips
        for i in range(n_strips):
            if i % 2 == 0:
                canvas.drawRect(
                    skia.Rect.MakeXYWH(-hl, -hw + i * strip_h, sp.court_length, strip_h),
                    _paint(_colour(COURT_COLOURS[1])),
                )

        # Midcourt line & jump-ball circle
        line = _paint(_colour("#E2E8EE", 0.85), lw)
        canvas.drawLine(0, -hw, 0, hw, line)
        canvas.drawCircle(0, 0, sp.centre_circle_radius, _paint(_colour(PAINT_COLOUR, 0.55)))
        canvas.drawCircle(0, 0, sp.centre_circle_radius, line)
        canvas.drawCircle(0, 0, 0.55, line)

        dashed = _paint(_colour("#E2E8EE", 0.72), lw)
        dashed.setPathEffect(skia.DashPathEffect.Make([0.32, 0.24], 0))

        for side, sign in (("left", -1.0), ("right", 1.0)):
            base_x = sign * hl
            ft_x = base_x - sign * sp.paint_depth
            rx, ry = rim_position(side, sp)
            x0, x1 = sorted((base_x, ft_x))

            # Painted key / lane
            paint_rect = skia.Rect.MakeLTRB(x0, -hp, x1, hp)
            canvas.drawRect(paint_rect, _paint(_colour(PAINT_COLOUR, 0.90)))
            canvas.drawRect(paint_rect, line)

            # Free-throw circle (solid toward midcourt, dashed inside lane)
            ft_rect = skia.Rect.MakeLTRB(
                ft_x - sp.ft_circle_radius,
                -sp.ft_circle_radius,
                ft_x + sp.ft_circle_radius,
                sp.ft_circle_radius,
            )
            if sign < 0:
                canvas.drawArc(ft_rect, -90, 180, False, line)
                canvas.drawArc(ft_rect, 90, 180, False, dashed)
            else:
                canvas.drawArc(ft_rect, 90, 180, False, line)
                canvas.drawArc(ft_rect, -90, 180, False, dashed)

            # Restricted area arc
            ra_rect = skia.Rect.MakeLTRB(
                rx - sp.restricted_radius,
                -sp.restricted_radius,
                rx + sp.restricted_radius,
                sp.restricted_radius,
            )
            canvas.drawArc(ra_rect, -90 if sign < 0 else 90, 180, False, line)

            # Corner 3 straight segments + 3PT arc
            break_x = rx - sign * sp.three_break_dx
            canvas.drawLine(base_x, -sp.corner_three_y, break_x, -sp.corner_three_y, line)
            canvas.drawLine(base_x, sp.corner_three_y, break_x, sp.corner_three_y, line)
            arc_r = sp.three_arc_radius
            arc_angle = math.degrees(math.asin(sp.corner_three_y / arc_r))
            arc_rect = skia.Rect.MakeLTRB(rx - arc_r, -arc_r, rx + arc_r, arc_r)
            start_deg = -arc_angle if sign < 0 else 180 - arc_angle
            canvas.drawArc(arc_rect, start_deg, 2 * arc_angle, False, line)

            # Backboard & orange rim
            bb_x = base_x - sign * sp.backboard_offset_from_baseline
            canvas.drawLine(
                bb_x,
                -sp.backboard_width / 2,
                bb_x,
                sp.backboard_width / 2,
                _paint(_colour("#F4F7FA"), lw * 1.4),
            )
            canvas.drawCircle(rx, ry, sp.rim_radius, _paint(_colour("#FF6A2B"), lw * 1.3))

        # Outer court boundary last for crisp corners
        canvas.drawRect(court_rect, _paint(_colour("#E2E8EE", 0.92), lw * 1.15))
        canvas.restore()

        self._static = {key: surface.makeImageSnapshot()}
        return self._static[key]

    def _heat_layer(self, mode: str, track_id: int | None):
        key = (mode, track_id if mode == "selected" else None)
        if key not in self._heat_images:
            if mode == "selected":
                if track_id is None or track_id not in self._trails:
                    return None
                h = stats.player_heatmap(self.clip, track_id)
                role = self._trails[track_id].role
                base_hex = self.colours.get(role, "#FFCB69")
            else:
                h = self._heats[mode]
                base_hex = self.colours[mode]
            rgba = np.zeros((*h.shape, 4), dtype=np.uint8)
            rgba[:, :, :3] = [int(base_hex[i : i + 2], 16) for i in (1, 3, 5)]
            rgba[:, :, 3] = (np.sqrt(h / max(1, h.max())) * 145).astype("uint8")
            self._heat_images[key] = skia.Image.fromarray(
                rgba, colorType=skia.ColorType.kRGBA_8888_ColorType
            )
        return self._heat_images[key]

    def frame_image(self, frame: int, opts: RenderOptions) -> np.ndarray:
        surface, buf = self._get_surface(opts.width, opts.height)
        canvas = surface.getCanvas()
        canvas.drawImage(self._court_layer(opts), 0, 0)
        cx, cy, scale, available = self._geometry(opts)
        unit = min(opts.width / 1920, opts.height / 1080)
        radius = max(4.5, 13.5 * unit)

        court_rect = skia.Rect.MakeLTRB(
            *self.court_to_px(-self.spec.half_length, -self.spec.half_width, opts),
            *self.court_to_px(self.spec.half_length, self.spec.half_width, opts),
        )

        if opts.heatmap in ("home", "away", "selected"):
            heat = self._heat_layer(opts.heatmap, opts.selected_track)
            if heat is not None:
                canvas.drawImageRect(
                    heat, court_rect, skia.SamplingOptions(skia.FilterMode.kLinear)
                )

        if opts.control:
            self._draw_control(canvas, frame, opts, court_rect)

        if opts.lines:
            self._draw_lines(canvas, frame, opts)

        if opts.shape:
            for role in ("home", "away"):
                points = stats.team_shape_hull(self.clip, frame, role)
                if len(points):
                    path = skia.Path()
                    path.moveTo(*self.court_to_px(*points[0], opts))
                    for p in points[1:]:
                        path.lineTo(*self.court_to_px(*p, opts))
                    path.close()
                    canvas.drawPath(path, _paint(_colour(self.colours[role], 0.16)))
                    canvas.drawPath(
                        path,
                        _paint(_colour(self.colours[role], 0.72), max(1.2, unit * 2.2)),
                    )

        if opts.trails:
            start = frame - max(0.0, opts.trail_seconds) * self.clip.meta.fps
            for data in self._trails.values():
                if data.first > frame or data.last < start:
                    continue
                lo = np.searchsorted(data.frames, start, side="left")
                hi = np.searchsorted(data.frames, frame, side="right")
                indices = np.flatnonzero(data.eligible[lo:hi]) + lo
                if len(indices) < 2:
                    continue
                breaks = np.flatnonzero(np.diff(data.frames[indices]) != 1) + 1
                points = data.points[indices] * scale + (cx, cy)
                path = skia.Path()
                for run in np.split(points, breaks):
                    if len(run) >= 2:
                        path.addPoly(list(zip(run[:, 0], run[:, 1])), False)
                alpha = 0.55 if data.role == "ball" else 0.36
                w = max(1.2, unit * (2.6 if data.role == "ball" else 2.2))
                canvas.drawPath(path, _paint(_colour(self.colours[data.role], alpha), w))

        if opts.pressure:
            self._draw_pressure(canvas, frame, opts, unit)

        data = self.clip.at(frame)
        active_screeners = {
            sid for sid, _ in self._active_screens.get(frame, ())
        }
        objects = sorted(data.itertuples(index=False), key=lambda r: r.role == "ball")
        for row in objects:
            x, y = self.court_to_px(row.x, row.y, opts)
            r = radius * (0.58 if row.role == "ball" else 1.0)
            colour = self.colours[row.role]
            if row.role == "unknown":
                box = skia.Rect.MakeXYWH(x - r, y - r, 2 * r, 2 * r)
                canvas.drawRect(box, _paint(_colour("#091017"), max(3, 4 * unit)))
                canvas.drawRect(
                    box,
                    _paint(_colour(colour, 1.0 if row.observed else 0.35), max(1, 2 * unit)),
                )
            elif row.observed:
                canvas.drawCircle(
                    x, y, r + max(1.5, unit * 2.5), _paint(_colour("#091017", 0.92))
                )
                canvas.drawCircle(x, y, r, _paint(_colour(colour)))
                if row.role == "ball":
                    canvas.drawCircle(
                        x, y, r, _paint(_colour("#FFFFFF", 0.85), max(1, unit * 1.4))
                    )
            else:
                canvas.drawCircle(
                    x, y, r, _paint(_colour(colour, 0.35), max(1, 2 * unit))
                )
            if opts.pressure and row.track_id in active_screeners:
                canvas.drawCircle(
                    x,
                    y,
                    r + 8 * unit,
                    _paint(_colour("#FFCB69", 0.95), max(1.5, unit * 2.6)),
                )
            if row.track_id == opts.selected_track:
                canvas.drawCircle(
                    x,
                    y,
                    r + 7 * unit,
                    _paint(_colour("#F5F1D6", 0.92), max(1.5, unit * 2.6)),
                )

        if opts.label_mode != "off":
            for row in objects:
                if row.observed and row.role != "ball":
                    x, y = self.court_to_px(row.x, row.y, opts)
                    text, colour = str(row.track_id), "#F0F4F8"
                    if opts.label_mode == "speed":
                        spd = self._smooth.get((frame, row.track_id), float("nan"))
                        if not np.isfinite(spd):
                            continue
                        text = f"{spd * 3.6:.0f} km/h"
                        colour = (
                            "#FFCB69"
                            if spd >= stats.SPRINT_THRESHOLD_MPS
                            else "#9BE7FF"
                        )
                    self._text(
                        canvas,
                        text,
                        x + radius + 5 * unit,
                        y + 5 * unit,
                        max(9, 15 * unit),
                        colour,
                    )

        if self.clip.meta.n_frames and not self.clip.usable(frame):
            canvas.drawRect(
                skia.Rect.MakeXYWH(0, 0, available, opts.height),
                _paint(_colour("#050B10", 0.60)),
            )

        if opts.hud:
            self._hud_edge = opts.width - 1
            canvas.save()
            if opts.compact_hud:
                canvas.clipRect(
                    skia.Rect.MakeLTRB(
                        0, opts.height - 120 * unit, opts.width - 1, opts.height - 1
                    )
                )
                self._draw_compact_hud(canvas, frame, opts)
            else:
                canvas.clipRect(
                    skia.Rect.MakeLTRB(
                        available - max(1, unit), 1, opts.width - 1, opts.height - 1
                    )
                )
                self._draw_hud(canvas, frame, opts, available)
            canvas.restore()

        return np.ascontiguousarray(buf[:, :, :3])

    def _current(self, frame: int) -> dict:
        return self._positions[frame] if 0 <= frame < len(self._positions) else {}

    def _draw_control(self, canvas, frame, opts, rect):
        control = stats.space_control(self.clip, frame, cell_m=0.5)
        if control is None:
            return
        grid, _ = control
        rgba = np.zeros((*grid.shape, 4), dtype=np.uint8)
        for i, role in enumerate(("home", "away")):
            rgba[grid == i, :3] = [
                int(self.control_colours[role][j : j + 2], 16) for j in (1, 3, 5)
            ]
            rgba[grid == i, 3] = round(255 * 0.24)
        image = skia.Image.fromarray(
            rgba, colorType=skia.ColorType.kRGBA_8888_ColorType
        )
        canvas.save()
        polygon = self.clip.visible_polygon(frame)
        path = skia.Path()
        path.addPoly([self.court_to_px(*p, opts) for p in polygon], True)
        canvas.clipPath(path, doAntiAlias=False)
        canvas.drawImageRect(image, rect, skia.SamplingOptions(skia.FilterMode.kLinear))
        canvas.restore()
        if self.clip.view is not None:
            p = _paint(_colour("#ADC4BF", 0.72), 1.2)
            p.setPathEffect(skia.DashPathEffect.Make([6.0, 4.0], 0))
            canvas.drawPath(path, p)

    def _draw_lines(self, canvas, frame, opts):
        current = self._current(frame)
        u = min(opts.width / 1920, opts.height / 1080)
        for role in ("home", "away"):
            x = current.get(f"{role}_shell_x", float("nan"))
            depth = current.get(f"{role}_shell", float("nan"))
            if not np.isfinite(x):
                continue
            colour = self.colours[role]
            p = _paint(_colour(colour, 0.90), max(1.2, 2.2 * u))
            p.setPathEffect(skia.DashPathEffect.Make([8.0, 6.0], 0))
            p0 = self.court_to_px(x, -self.spec.half_width, opts)
            p1 = self.court_to_px(x, self.spec.half_width, opts)
            canvas.drawLine(*p0, *p1, p)
            self._text(
                canvas,
                f"shell {depth:.1f} m",
                p1[0] + 6 * u,
                p1[1] - 8 * u,
                max(8, 15 * u),
                colour,
            )

    def _draw_pressure(self, canvas, frame, opts, u):
        bp = stats.ball_pressure(self.clip, frame)
        if bp is None:
            return
        p0 = self.court_to_px(*bp["owner_xy"], opts)
        p1 = self.court_to_px(*bp["defender_xy"], opts)
        paint = _paint(_colour("#FFCB69", 0.92), max(1.5, 2.5 * u))
        paint.setPathEffect(skia.DashPathEffect.Make([6.0, 4.0], 0))
        canvas.drawLine(*p0, *p1, paint)
        mx, my = (p0[0] + p1[0]) / 2, (p0[1] + p1[1]) / 2 - 8 * u
        self._text(canvas, f"{bp['distance_m']:.1f} m", mx, my, max(9, 14 * u), "#FFCB69", mono=True)

    def _draw_hud(self, canvas, frame, opts, left):
        u = min(opts.width / 1920, opts.height / 1080)
        x, y = left + 34 * u, 74 * u
        width = opts.width - x - 34 * u
        canvas.drawLine(
            left, 40 * u, left, opts.height - 40 * u, _paint(_colour("#23323C"), max(1, u))
        )
        self._hud_text(canvas, f"COURT REPLAY · {self.spec.league.upper()}", x, y, 20 * u, "#8BA4B4")
        t = max(0, min(frame, max(0, self.clip.meta.n_frames - 1))) / self.clip.meta.fps
        tenths = round(t * 10)
        minutes, remainder = divmod(tenths, 600)
        self._hud_text(
            canvas, f"{minutes:02d}:{remainder / 10:04.1f}", x, y + 76 * u, 50 * u, mono=True
        )
        self._hud_text(
            canvas,
            f"{opts.playback_speed:g}x  /  {self._status_text(frame)}",
            x,
            y + 112 * u,
            17 * u,
            "#8BA4B4",
        )
        for i, (role, team) in enumerate(
            (("home", self.clip.meta.home), ("away", self.clip.meta.away))
        ):
            ty = y + (168 + i * 42) * u
            canvas.drawCircle(
                x + 6 * u, ty - 6 * u, 6 * u, _paint(_colour(self.colours[role]))
            )
            self._hud_text(canvas, team.name, x + 24 * u, ty, 24 * u)

        idx = max(0, min(frame, max(0, self.clip.meta.n_frames - 1)))
        share = dict(
            zip(("home", "away"), self._shares[idx] if len(self._shares) else (0.0, 0.0))
        )
        self._hud_text(canvas, "POSSESSION", x, y + 278 * u, 16 * u, "#8BA4B4")
        if sum(share.values()):
            self._hud_text(
                canvas,
                f"{share['home']:.0%}   /   {share['away']:.0%}",
                x,
                y + 318 * u,
                28 * u,
                mono=True,
            )
            canvas.drawRect(
                skia.Rect.MakeXYWH(x, y + 334 * u, width, 7 * u),
                _paint(_colour(self.colours["away"])),
            )
            canvas.drawRect(
                skia.Rect.MakeXYWH(x, y + 334 * u, width * share["home"], 7 * u),
                _paint(_colour(self.colours["home"])),
            )
        else:
            self._hud_text(canvas, "—", x, y + 318 * u, 28 * u)

        passes = dict(
            zip(("home", "away"), self._passes[idx] if len(self._passes) else (0, 0))
        )
        self._hud_text(canvas, "PASSES", x, y + 392 * u, 16 * u, "#8BA4B4")
        self._hud_text(
            canvas,
            f"{passes['home']}   /   {passes['away']}",
            x,
            y + 430 * u,
            28 * u,
            mono=True,
        )

        current = self._current(frame)
        hs, aws = current.get("home_space", float("nan")), current.get("away_space", float("nan"))
        self._hud_text(canvas, "COURT CONTROL (visible)", x, y + 480 * u, 16 * u, "#8BA4B4")
        if np.isfinite(hs):
            self._hud_text(canvas, f"{hs:.0%} / {aws:.0%}", x, y + 514 * u, 25 * u, mono=True)
            canvas.drawRect(
                skia.Rect.MakeXYWH(x, y + 528 * u, width, 6 * u), _paint(_colour("#23323C"))
            )
            canvas.drawRect(
                skia.Rect.MakeXYWH(x, y + 528 * u, width * hs, 6 * u),
                _paint(_colour(self.control_colours["home"])),
            )
            canvas.drawRect(
                skia.Rect.MakeXYWH(x + width * (1 - aws), y + 528 * u, width * aws, 6 * u),
                _paint(_colour(self.control_colours["away"])),
            )
        else:
            self._hud_text(canvas, "—", x, y + 514 * u, 25 * u)

        self._hud_text(canvas, "SPACING (area / half-court)", x, y + 576 * u, 16 * u, "#8BA4B4")
        for i, role in enumerate(("home", "away")):
            area = current.get(f"{role}_area", float("nan"))
            idx_val = current.get(f"{role}_spacing_index", float("nan"))
            txt = f"{area:.0f} m²  ({idx_val:.0%})" if np.isfinite(area) else "—"
            self._hud_text(canvas, txt, x, y + (608 + i * 30) * u, 22 * u, self.colours[role], mono=True)

        pm = current.get("pressure_m", float("nan"))
        cv = current.get("closeout_mps", float("nan"))
        self._hud_text(canvas, "BALL PRESSURE / CLOSEOUT", x, y + 694 * u, 16 * u, "#8BA4B4")
        ptxt = f"{pm:.2f} m" if np.isfinite(pm) else "—"
        if np.isfinite(cv):
            ptxt += f"  ({cv:+.1f} m/s)"
        self._hud_text(canvas, ptxt, x, y + 728 * u, 22 * u, "#FFCB69", mono=True)

        if frame in self._active_screens:
            self._hud_text(canvas, "ACTIVE SCREEN DETECTED", x, y + 762 * u, 16 * u, "#FFCB69")

        if opts.selected_track is not None:
            track = self._summary["tracks"].get(str(opts.selected_track))
            if track is not None:
                spd = self._smooth.get((frame, opts.selected_track), float("nan"))
                _, dist = self._kin.get((frame, opts.selected_track), (float("nan"), None))
                if dist is None:
                    hist = self._trails[opts.selected_track]
                    prev = np.searchsorted(hist.frames, frame, side="right") - 1
                    dist = (
                        self._kin.get((int(hist.frames[prev]), opts.selected_track), (0, 0))[1]
                        if prev >= 0
                        else 0.0
                    )
                stxt = f"{spd * 3.6:.1f} km/h" if np.isfinite(spd) else "— km/h"
                self._hud_text(
                    canvas, f"TRACK {opts.selected_track} · {track['role']}", x, y + 812 * u, 17 * u
                )
                self._hud_text(canvas, f"{stxt} · {dist:.1f} m", x, y + 844 * u, 21 * u, mono=True)

        self._hud_text(
            canvas,
            f"labels: {opts.label_mode}  |  heatmap: {opts.heatmap or 'off'}",
            x,
            opts.height - 62 * u,
            15 * u,
            "#8BA4B4",
        )
        self._hud_text(
            canvas,
            "C ctrl  D shell  S hull  P press  L lbl",
            x,
            opts.height - 28 * u,
            14 * u,
            "#6B8292",
        )

    def _draw_compact_hud(self, canvas, frame, opts):
        u = min(opts.width / 1920, opts.height / 1080)
        y = opts.height - 52 * u
        t = max(0, frame) / self.clip.meta.fps
        tenths = round(t * 10)
        minutes, remainder = divmod(tenths, 600)
        self._hud_text(
            canvas, f"{minutes:02d}:{remainder / 10:04.1f}", 32 * u, y, 32 * u, mono=True
        )
        self._hud_text(
            canvas, f"{self.spec.league.upper()} · {self._status_text(frame)}", 32 * u, y + 26 * u, 16 * u, "#8BA4B4"
        )
        idx = max(0, min(frame, max(0, self.clip.meta.n_frames - 1)))
        shares = self._shares[idx] if len(self._shares) else (0.0, 0.0)
        passes = self._passes[idx] if len(self._passes) else (0, 0)
        x, w = opts.width * 0.28, opts.width * 0.42
        self._hud_text(
            canvas,
            f"{self.clip.meta.home.name} {shares[0]:.0%}  /  {shares[1]:.0%} {self.clip.meta.away.name}",
            x,
            y - 14 * u,
            21 * u,
            right=x + w,
        )
        canvas.drawRect(
            skia.Rect.MakeXYWH(x, y, w, 7 * u), _paint(_colour(self.colours["away"]))
        )
        if sum(shares):
            canvas.drawRect(
                skia.Rect.MakeXYWH(x, y, w * shares[0], 7 * u),
                _paint(_colour(self.colours["home"])),
            )
        self._hud_text(
            canvas, f"PASSES {passes[0]}/{passes[1]}", opts.width * 0.74, y, 22 * u, mono=True
        )

    def _status_text(self, frame: int) -> str:
        if not self.clip.meta.n_frames or self.clip.usable(frame):
            return "tactical replay"
        reason = next(
            (s.reason for s in self.clip.meta.segments if s.start_frame <= frame <= s.end_frame),
            None,
        )
        return "no court mapping" if reason == "mapping" else "camera cut"

    def track_at_px(
        self, frame: int, px: float, py: float, opts: RenderOptions
    ) -> int | None:
        unit = min(opts.width / 1920, opts.height / 1080)
        closest, best = None, max(10, 20 * unit)
        for row in self.clip.at(frame).itertuples(index=False):
            x, y = self.court_to_px(row.x, row.y, opts)
            dist = math.hypot(px - x, py - y)
            if dist <= best:
                closest, best = int(row.track_id), dist
        return closest
