# court-replay

**High-Tech Basketball Tactical Replay, Spatial Analytics & Broadcast CV Engine**

![court-replay 1080p NBA tactical replay demo](docs/images/demo.png)

A basketball-native replica of [`Sujar-Henry/pitch-replay`](https://github.com/Sujar-Henry/pitch-replay) engineered for **NBA (`28.65 × 15.24 m`)** and **FIBA (`28.0 × 15.0 m`)** courts. Transform broadcast basketball footage, tracking feeds, or the deterministic offline 5v5 demo into an interactive 2D hardwood tactical replay with real-time spatial telemetry and H.264 MP4 export.

## Pipeline Overview

```
Broadcast Video / Tracking Data / Offline 5v5 Demo
        │
        ├─► RF-DETR Detection (Players · Refs · Basketball)
        ├─► ByteTrack Multi-Object Tracking (Persistent IDs)
        ├─► CIELAB Jersey Color Clustering (Home · Away · Ref · Unknown)
        ├─► Assisted Court Homography + Optical Flow Propagation
        │
        ▼
Versioned Tracking Contract (game.json + frames.parquet + view.parquet + boxes.parquet)
        │
        ▼
Pure Spatial Analytics Engine (stats.py)
  • Possession % & Pass Counts        • Offensive Spacing Index & Convex Hull
  • Smoothed Speed (0.5 s) & Bursts   • Voronoi Court Space Control
  • Paint Protection & Touches        • Defensive Shell Depth
  • Ball-Carrier Pressure & Closeout  • Pick-and-Roll Screen Heuristic
  • Shot-Zone Classification Grid     • Movement Trails & Density Heatmaps
        │
        ▼
Shared Anti-Aliased Skia Renderer (renderer.py)
  ├─► Interactive pygame-ce Viewer (court-replay view)
  └─► H.264 MP4 Exporter (1080p standalone / 3840×1080 side-by-side)
```

## Quick Start

```bash
# Install core + dev dependencies (license-clean: MIT / Apache-2.0 / LGPL)
pip install -e ".[dev]"

# Optional broadcast computer-vision extractor stack
pip install -e ".[extract]"

# Generate deterministic offline 5v5 NBA possession demo
court-replay demo --offline --no-view -o build/demo

# Export JSON spatial telemetry (strict RFC 8259 JSON, zero NaN)
court-replay stats build/demo

# Render 1080p H.264 MP4 with full tactical overlays
court-replay render build/demo -o build/demo.mp4 --trails --shape --control --lines --pressure --labels speed

# Launch interactive desktop viewer
court-replay view build/demo --trails --shape --control --lines --pressure --labels speed
```

## Basketball League Presets

| Preset | Court (`L × W`) | Paint (`W × D`) | 3PT Arc | Corner 3 | Restricted Area |
| --- | --- | --- | --- | --- | --- |
| `nba` (default) | `28.65 × 15.24 m` | `4.88 × 5.79 m` | `7.24 m` | `6.71 m` | `1.22 m` |
| `fiba` | `28.00 × 15.00 m` | `4.90 × 5.80 m` | `6.75 m` | `6.60 m` | `1.25 m` |

## Interactive Viewer Controls

| Key | Action |
| --- | --- |
| `Space` | Pause / resume |
| `Left` / `Right` | Seek `−2 s` / `+2 s` |
| `Up` / `Down` | Cycle playback speed (`0.25×` to `8×`) |
| `1` / `2` / `3` / `4` | Jump to `0.5×` / `1×` / `2×` / `4×` |
| `R` | Restart clip |
| `L` | Cycle labels (`id` / `speed` / `off`) |
| `C` | Toggle Voronoi court space control |
| `D` | Toggle defensive shell depth lines |
| `T` | Toggle player movement trails |
| `H` | Cycle heatmap (`off` / `home` / `away` / `selected`) |
| `S` | Toggle team spacing convex hull |
| `P` | Toggle ball-carrier pressure & screen vectors |
| `I` | Toggle telemetry HUD |
| `Left Click` | Select / deselect player track |
| `Esc` | Quit |

## Architecture & Development

See [`docs/COURT_REPLAY_BASKETBALL_GUIDE.md`](docs/COURT_REPLAY_BASKETBALL_GUIDE.md) for the complete technical blueprint and [`docs/tracking-format.md`](docs/tracking-format.md) for the versioned on-disk contract.

### Running Tests (Headless)

```bash
SDL_VIDEODRIVER=dummy pytest -q
```

## License

MIT License — zero GPL/AGPL imported Python dependencies. Inspired by [`Sujar-Henry/pitch-replay`](https://github.com/Sujar-Henry/pitch-replay).
