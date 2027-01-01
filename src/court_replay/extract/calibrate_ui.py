"""Interactive assisted calibration UI for NBA & FIBA broadcast basketball clips."""

from pathlib import Path

import numpy as np

from .calibration import Calibration, Keyframe, save_calibration
from .court_model import get_court_spec, landmarks
from .video import VideoReader


def _run_calibrate(
    reader: VideoReader,
    out_path: Path,
    every_s: float = 2.5,
    league: str = "nba",
) -> Calibration:
    """Open a 1360x820 pygame calibration tool for clicking confirmed court landmarks."""
    import cv2
    import pygame

    spec = get_court_spec(league)
    table = landmarks(spec.court_length, spec.court_width, spec.league)
    names = sorted(table.keys())
    step = max(1, round(every_s * reader.info.fps))
    frame_indices = list(range(0, reader.info.n_frames, step)) or [0]
    keyframes: dict[int, dict[str, tuple[float, float]]] = {}
    cursor = 0
    selected_idx = 0

    pygame.display.init()
    screen = pygame.display.set_mode((1360, 820))
    pygame.display.set_caption(f"court-replay calibrate ({spec.league.upper()})")
    font = pygame.font.SysFont("consolas", 18)
    clock = pygame.time.Clock()
    running = True
    try:
        while running:
            clock.tick(30)
            f = frame_indices[cursor]
            bgr = reader.read(f)
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            scale = min(1360 / rgb.shape[1], 760 / rgb.shape[0])
            w, h = int(rgb.shape[1] * scale), int(rgb.shape[0] * scale)
            resized = cv2.resize(rgb, (w, h))
            surf = pygame.surfarray.make_surface(np.transpose(resized, (1, 0, 2)))
            screen.fill((12, 18, 24))
            screen.blit(surf, (0, 0))

            pts = keyframes.setdefault(f, {})
            for name, (px, py) in pts.items():
                pygame.draw.circle(screen, (255, 203, 105), (int(px * scale), int(py * scale)), 6)
                lbl = font.render(name, True, (255, 203, 105))
                screen.blit(lbl, (int(px * scale) + 8, int(py * scale) - 8))

            status = (
                f"frame {f}/{reader.info.n_frames - 1} | landmark: {names[selected_idx]} | "
                f"confirmed: {len(pts)} | [N/P] landmark  [Left/Right] frame  [Enter] save  [Esc] quit"
            )
            screen.blit(font.render(status, True, (226, 232, 238)), (16, 778))
            pygame.display.flip()

            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False
                elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                    mx, my = event.pos
                    if mx < w and my < h:
                        pts[names[selected_idx]] = (mx / scale, my / scale)
                        selected_idx = (selected_idx + 1) % len(names)
                elif event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_ESCAPE:
                        running = False
                    elif event.key == pygame.K_n:
                        selected_idx = (selected_idx + 1) % len(names)
                    elif event.key == pygame.K_p:
                        selected_idx = (selected_idx - 1) % len(names)
                    elif event.key == pygame.K_RIGHT:
                        cursor = min(len(frame_indices) - 1, cursor + 1)
                    elif event.key == pygame.K_LEFT:
                        cursor = max(0, cursor - 1)
                    elif event.key == pygame.K_RETURN:
                        running = False
    finally:
        pygame.display.quit()

    cal = Calibration(
        video=str(reader.path.resolve()),
        fps=reader.info.fps,
        court_length=spec.court_length,
        court_width=spec.court_width,
        league=spec.league,
        keyframes=[
            Keyframe(frame=f, points=pts, confirmed=sorted(pts.keys()))
            for f, pts in sorted(keyframes.items())
            if pts
        ],
    )
    save_calibration(cal, out_path)
    return cal
