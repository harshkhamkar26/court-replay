# `court-replay`: High-Tech Basketball Tactical Replay & Computer Vision Analytics Blueprint

> **Replica Target:** [`Sujar-Henry/pitch-replay`](https://github.com/Sujar-Henry/pitch-replay) (featured in the uploaded `@sujar.tech` video)  
> **Local Reference Repo (Cloned):** [`C:/Users/Harsh/.gemini/antigravity/scratch/pitch-replay`](file:///C:/Users/Harsh/.gemini/antigravity/scratch/pitch-replay)  
> **Target Domain:** Basketball (NBA `28.65 m × 15.24 m` / FIBA `28.0 m × 15.0 m`) — 5v5 Spatial Tracking, Computer Vision Extraction, Tactical Replay & Live Telemetry  
> **Status:** Blueprint ready — **awaiting your call to scaffold and build**

---

## 1. Exact Breakdown of the Uploaded Video

The 64-second video by **`@sujar.tech`** showcases **`Sujar-Henry/pitch-replay`**, an open-source Python computer vision and sports analytics engine that transforms ordinary **broadcast football footage** (or open tracking feeds) into an **interactive 2D tactical replay with live telemetry overlays**.

### Core 5-Stage Pipeline Shown in the Video

```mermaid
flowchart LR
    A["Broadcast Video\n(MP4 / 1080p)"] --> B["Stage 1: Object Detection\nRF-DETR (Nano/S/M/L)\nPlayers · Refs · Ball"]
    B --> C["Stage 2: Multi-Object Tracking\nByteTrack (supervision)\nPersistent Track IDs"]
    C --> D["Stage 3: Team Assignment\nCIELAB Kit/Jersey Clustering\nHome · Away · Ref · Unknown"]
    D --> E["Stage 4: Planar Homography\nCamera-to-Court Matrix H\n+ Optical Flow Propagation"]
    E --> F["Stage 5: Interactive Replay Engine\nPython + pygame-ce + skia-python\n+ H.264 Side-by-Side Export"]
```

### Every Feature & Visual Highlight Demonstrated
| Video Timestamp | Feature Shown | Underlying Tech in `pitch-replay` |
| --- | --- | --- |
| `00:00–00:14` | Broadcast TV feed transformed into a live 2D tactical board with pieces | `pitch_replay.renderer` + `view.parquet` camera footprint |
| `00:15–00:22` | Bounding boxes on players, referees, and ball | `RF-DETR` (`rfdetr>=1.4,<2`, Apache-2.0 COCO weights) |
| `00:23–00:25` | Persistent IDs & curved motion paths across frames | `ByteTrack` via `supervision>=0.19,<0.31` (MIT) |
| `00:26–00:28` | Separating Team 1 vs Team 2 by uniform colors | `scikit-learn` CIELAB jersey clustering (`teams.py`) |
| `00:29–00:36` | Angled broadcast view projected flat onto a 2D pitch | Assisted keypoint homography + RANSAC + Lucas-Kanade/optical flow (`calibration.py`, `homography.py`) |
| `00:37–00:40` | Interactive viewer with timeline scrubber & play/pause | `pygame-ce` window + `skia-python` vector/anti-aliased canvas |
| `00:41–00:42` | Smooth player movement trails | Observed trail segments broken cleanly at gaps |
| `00:43` | Density heat maps | Gaussian/grid kernel density across clip |
| `00:44` | Team shape polygon | Convex hull (`scipy.spatial.ConvexHull`) + width/length/area |
| `00:45–00:46` | Space control / territory dominance | Nearest-player Voronoi grid clipped to visible camera polygon |
| `00:47–00:48` | Live HUD: Possession %, Pass Counts | Precomputed cumulative arrays for instant bidirectional seeking |
| `00:49` | Individual player speeds (`km/h`) | Centered 0.6 s displacement window with sprint threshold (`≥ 7 m/s` football) |

---

## 2. Reference Repository Architecture (`pitch-replay` → `court-replay`)

Every core module from the cloned repo maps directly to a basketball equivalent with **zero GPL/AGPL Python dependencies**:

| `pitch-replay` Module | `court-replay` Equivalent | Responsibility |
| --- | --- | --- |
| `tracking.py` | `tracking.py` | Versioned on-disk contract (`game.json`, `frames.parquet`, optional `boxes.parquet` & `view.parquet`), strict schema validation, `Segment` usability (`shot` / `mapping`), cache root (`COURT_REPLAY_CACHE`) |
| `synthetic.py` | `synthetic.py` | Deterministic **offline 5v5 half-court/full-court demo** (pick-and-roll, drive-and-kick, weak-side rotation, passes, ball-carrier transfers) — zero GPU or video required |
| `importers.py` | `importers.py` | Open basketball tracking adapters (e.g., SportVU-style JSON/CSV, StatsBomb-like event feeds, custom Parquet/JSON loaders) |
| `stats.py` | `stats.py` | Pure `numpy`/`pandas`/`scipy` spatial telemetry engine: possession, passes, speed/distance, sprints, court control, team spacing hull, defensive shell, paint protection, pressure & gravity |
| `colours.py` | `colours.py` | WCAG contrast enforcement (`≥ 4.5:1` against hardwood court paint/tones) and perceptual team separation (`ΔE ≥ 25`) |
| `renderer.py` | `renderer.py` | Anti-aliased **`skia-python`** 2D hardwood basketball court renderer (vector lines, key/paint, restricted area, 3PT arcs, dashed court markings, Voronoi control, heatmaps, convex hull, trails, speed labels, full & compact HUDs) |
| `viewer.py` | `viewer.py` | Interactive **`pygame-ce`** desktop replay app with scrubbing, variable speed (`0.25×`–`8×`), track selection, and hotkey toggles |
| `export.py` | `export.py` | Stock **`imageio-ffmpeg`** (`libx264`, CRF 16, `yuv420p`) pipe for standalone **1080p** and **3840×1080 side-by-side** broadcast MP4 export |
| `extract/pitch_model.py` | `extract/court_model.py` | Parametric **NBA (`28.65 × 15.24 m`)** and **FIBA (`28.0 × 15.0 m`)** landmark dictionary with centre-origin metre coordinates |
| `extract/calibration.py` | `extract/calibration.py` | RANSAC homography validation (reflection/degeneracy checks, leave-one-out RMS error, keyframe confirmation provenance) + optical-flow propagation across broadcast pans |
| `extract/calibrate_ui.py` | `extract/calibrate_ui.py` | Interactive 1360×820 zoom/pan/loupe calibration UI with hollow-blue (suggested) vs filled-yellow (confirmed) court landmarks |
| `extract/detect.py` | `extract/detect.py` | `RF-DETR` (`rfdetr>=1.4,<2`) batch inference on RGB frames with optional fine-tuned detector `class_map` (`player`, `referee`, `basketball`, `hoop`) |
| `extract/track.py` | `extract/track.py` | `ByteTrack` multi-object tracker tuned for dense 5v5 paint crossings & fast transitions |
| `extract/teams.py` | `extract/teams.py` | CIELAB jersey color clustering (tuned for 10 players + 3 officials, smaller cluster floor `≥ 3` per team / `≥ 6` total) |
| `extract/ball.py` | `extract/ball.py` | Confidence-maximizing basketball path solver with speed cap, stationary-hoop/rim false-positive suppression, and short-gap interpolation |
| `extract/cleanup.py` | `extract/cleanup.py` | Out-of-bounds court rejection, fragment stitching, jump rejection, Savitzky-Golay/moving-average smoothing, unobserved carry-forward |
| `extract/shots.py` | `extract/shots.py` | Broadcast cut detection (HSV histogram + structural edge diffs) so replays/close-ups/crowd shots never corrupt homography or track IDs |
| `extract/annotate.py` | `extract/annotate.py` | Post-resize broadcast footage annotation (bounding boxes, track IDs, jersey-matched colors, dark outlines, unknown hollow squares) |
| `extract/pipeline.py` | `extract/pipeline.py` | Content-keyed stage caching (`.cache/`), atomic staging + backup publication, `report.json` stage timing & error metrics |
| `cli.py` | `cli.py` | Unified CLI: `demo`, `import`, `calibrate`, `extract`, `view`, `stats`, `render` |

---

## 3. High-Tech Tech Stack (License-Clean)

Same disciplined engineering stack as `pitch-replay` (MIT project, **zero GPL/AGPL imported Python dependencies**):

- **Runtime & Packaging:** Python `3.11+` (`3.12` target), `uv`, `hatchling`, `pyproject.toml` with optional `[extract]` and `[dev]` extras
- **Core Data & Numerics:** `numpy>=2`, `pandas>=2.2`, `pyarrow>=18`
- **Rendering & Interactive UI:** `skia-python>=144.1` (GPU/CPU anti-aliased vector graphics), `pygame-ce>=2.5.8` (LGPL windowing & event loop)
- **Video Encoding:** `imageio-ffmpeg>=0.8.1` (piped `libx264`, CRF 16, `yuv420p`, positive even dimensions)
- **Computer Vision (`[extract]` extra):**
  - `torch>=2.6` (auto-selects `cuda` / `mps` / `cpu`)
  - `rfdetr>=1.4,<2` (Apache-2.0 real-time transformer detector — Nano / Small / Medium / Large)
  - `supervision>=0.19,<0.31` (MIT `ByteTrack` multi-object tracker)
  - `opencv-python>=4.10,<5` (homography, RANSAC, Lucas-Kanade optical flow, HSV shot-cut detection)
  - `scikit-learn>=1.6` (CIELAB K-Means / outlier team clustering)
  - `scipy>=1.15` (ConvexHull spacing, spatial distance matrices, Voronoi/nearest-player grid, smoothing)
- **Testing:** `pytest>=8` with headless `SDL_VIDEODRIVER=dummy`, strict contract tests, exact-value stat tests, and a 1080p frame render budget (`< 40 ms` per frame with all overlays on).

---

## 4. Basketball Court Geometry & Tracking Contract

### 4.1 Coordinate System (`extract/court_model.py`)
- **Origin `(0.0, 0.0)`:** Exact center of the midcourt jump-ball circle.
- **`+x` axis:** Points right (toward right basket).
- **`+y` axis:** Points down / **near sideline** (far sideline = `-width/2`, near sideline = `+width/2`).
- **Two Regulation Presets:**
  - **`nba` (default):** Length `28.65 m` (`94 ft`), Width `15.24 m` (`50 ft`), Paint width `4.88 m` (`16 ft`), Paint depth `5.79 m` (`19 ft`), 3PT arc radius `7.24 m` (`23 ft 9 in`), Corner 3 straight `6.71 m` (`22 ft`), Restricted area `1.22 m` (`4 ft`), Rim offset from baseline `1.60 m` (`5 ft 3 in`).
  - **`fiba`:** Length `28.00 m`, Width `15.00 m`, Paint width `4.90 m`, Paint depth `5.80 m`, 3PT arc radius `6.75 m`, Corner 3 straight `6.60 m`, Restricted area `1.25 m`, Rim offset from baseline `1.575 m`.

### 4.2 Canonical Calibration Landmarks
Replaced football landmarks with crisp, unambiguous court intersections for rapid assisted calibration:
- **Center / Midcourt:** `centre_spot`, `halfcourt_far`, `halfcourt_near`, `centre_circle_top`, `centre_circle_bottom`, `centre_circle_left`, `centre_circle_right`
- **For each side (`left`, `right`):**
  - `corner_far`, `corner_near` (baseline-sideline intersections)
  - `paint_top_left`, `paint_top_right`, `paint_bottom_left`, `paint_bottom_right` (key corners)
  - `ft_line_center` (free-throw spot / top of key)
  - `ft_circle_top`, `ft_circle_bottom`, `ft_circle_apex`
  - `three_corner_far`, `three_corner_near` (where corner-3 straight line meets baseline)
  - `three_break_far`, `three_break_near` (where straight corner-3 joins the arc)
  - `three_top_of_key` (arc apex along `y = 0`)
  - `rim_ground_proj` (vertical floor projection directly under basket center)

### 4.3 Versioned On-Disk Tracking Contract (`format_version = 1`)
Every clip folder contains:
- **`game.json`:** `format_version`, `fps`, `n_frames`, `league` (`nba` | `fiba`), `court_length`, `court_width`, `home` / `away` (`name`, `colour` `#RRGGBB`), `home_attacks` (`left` | `right` | `null`), `source`, `source_video`, `video_start_s`, `segments[]` (`start_frame`, `end_frame`, `usable`, `reason: "shot" | "mapping" | null`).
- **`frames.parquet`:** `frame` (`int32`), `t` (`float64`), `track_id` (`int32`), `role` (`home` | `away` | `referee` | `ball` | `unknown`), `x` (`float32`), `y` (`float32`), `observed` (`bool`), `confidence` (`float32`).
- **`view.parquet` (optional, always written by extractor):** `frame` (`int32`), `polygon` (`list[float32]`, flat `x0,y0,...`) representing the exact convex intersection of the broadcast camera frustum with the court plane.
- **`boxes.parquet` (optional, for side-by-side annotation):** `frame`, `track_id`, `x1`, `y1`, `x2`, `y2` (measured detections only; ball uses `track_id = 0`).

---

## 5. Basketball Tactical Analytics Engine (`stats.py`)

### 5.1 Direct 1:1 Replicas of `pitch-replay`
1. **Live Possession Share (`%`)** — cumulative known-ownership frames up to the current frame (supports instant forward/backward scrubbing).
2. **Live Pass Counter** — same-team track-to-track ownership transitions across observed ball frames.
3. **Smoothed Player Speed (`km/h`) & Distance (`m`)** — centered `0.5 s` window (tuned for basketball's explosive short bursts), blank at gaps/edges/implausible spikes (`> 10.5 m/s`).
4. **High-Intensity Burst / Sprint Counter** — basketball-calibrated threshold (`≥ 5.5 m/s` for `≥ 0.6 s`, merging brief unknown NaN gaps).
5. **Movement Trails** — polyline history per observed track, cleanly broken at gaps and unusable camera cuts.
6. **Spatial Density Heat Maps** — whole-clip home / away / selected-player kernel heat maps rendered directly on the hardwood.
7. **Team Shape (Convex Hull)** — spacing area (`m²`), court width (`Δy`), depth (`Δx`), calculated over observed players in frame (`n ≥ 3` noncollinear).
8. **Nearest-Player Space Control (Voronoi)** — `0.25 m` or `0.5 m` court grid assigned to nearest observed player (clipped strictly to `view.parquet` visible polygon when present).

### 5.2 High-Tech Basketball-Specific Telemetry Upgrades
9. **Offensive Spacing Index & Perimeter Gravity** — average pairwise teammate distance (`m`) + convex hull area ratio relative to the half-court (`m² / 217.8 m²`), highlighting cramped vs 5-out spacing.
10. **Paint Protection & Rim Proximity Index** — count and nearest defender distance inside the key (`paint_polygon`) and restricted area, plus live offensive paint touches.
11. **Defensive Shell / Ball-Line Anchor** — replaces football's defensive line with basketball's **shell depth** (deepest help defender relative to the attacked basket) when attacking direction is known and visibility margin holds.
12. **Ball-Carrier Pressure & Closeout Speed** — distance (`m`) and closing velocity (`m/s`) of the nearest defender to the ball handler (explicitly marked `null` if ball or defenders are unobserved).
13. **Pick-and-Roll Screen Proximity (Heuristic)** — flags potential on-ball screen events when an offensive teammate enters `< 1.6 m` of the ball handler's nearest defender for `≥ 0.35 s`.
14. **Shot-Zone Classification Grid** — real-time zone tagging (`Restricted Area`, `Paint Non-RA`, `Mid-Range`, `Corner 3`, `Above-the-Break 3`) for heatmaps & HUD telemetry.

---

## 6. Interactive Viewer & Broadcast Exporter Controls

| Key | Action |
| --- | --- |
| `Space` | Pause / resume |
| `Left` / `Right` | Seek `−2 s` / `+2 s` (tighter for fast basketball possessions) |
| `Up` / `Down` | Playback speed: `0.25×`, `0.5×`, `1×`, `2×`, `4×`, `8×` |
| `1` / `2` / `3` / `4` | Set `0.5×` / `1×` / `2×` / `4×` |
| `R` | Restart clip |
| `L` | Cycle labels: `track ID` / `smoothed speed (km/h)` / `off` |
| `C` | Toggle court space control (Voronoi) |
| `D` | Toggle defensive shell / rim protection line |
| `T` | Toggle player movement trails |
| `H` | Cycle heat map: `off` / `home` / `away` / `selected player` |
| `S` | Toggle team spacing convex hull |
| `P` | Toggle ball-carrier pressure & screen vectors |
| `I` | Toggle telemetry HUD |
| `Left Click` | Select track (empty court clears selection) |
| `Esc` | Quit |

**Side-by-Side Broadcast Export (`render --side-by-side`):**
- Default resolution: **`3840×1080`** (left `1920×1080` annotated broadcast footage, right `1920×1080` anti-aliased 2D hardwood tactical replay + compact telemetry strip).
- Also supports standalone **`1920×1080`** or **`1280×720`** pitch/court-only MP4 export.

---

## 7. Master Build Prompt (Copy-Paste Ready)

> Use the prompt below as-is (or simply reply **"build it"**) to generate the complete `court-replay` project in `C:\Users\Harsh\.gemini\antigravity\scratch\court-replay`:

```markdown
You are a senior computer vision engineer and sports analytics architect.
Build `court-replay` — a high-tech, production-grade **basketball** replica of
`Sujar-Henry/pitch-replay` (cloned locally at
`C:\Users\Harsh\.gemini\antigravity\scratch\pitch-replay`), located in
`C:\Users\Harsh\.gemini\antigravity\scratch\court-replay`.

### Objective
Transform ordinary basketball broadcast footage (or tracking data / deterministic
offline 5v5 demo) into an interactive 2D tactical replay viewer and H.264 MP4
exporter with real-time spatial telemetry — matching the architecture, code
quality, license cleanliness, and visual polish of `pitch-replay`.

### Non-Negotiable Architecture & Licensing Rules
1. License: MIT project. **No imported Python dependency under GPL or AGPL.**
   Use the exact `pitch-replay` dependency stack:
   - Core: `numpy>=2`, `pandas>=2.2`, `pyarrow>=18`, `scipy>=1.15`,
     `skia-python>=144.1`, `pygame-ce>=2.5.8`, `imageio-ffmpeg>=0.8.1`.
   - `[dev]`: `pytest>=8`.
   - `[extract]`: `torch>=2.6`, `rfdetr>=1.4,<2`, `supervision>=0.19,<0.31`,
     `opencv-python>=4.10,<5`, `scikit-learn>=1.6`.
2. Reuse the exact modular separation:
   `tracking.py` (versioned JSON/Parquet contract) → `stats.py` (pure numpy/
   pandas/scipy, zero CV imports) → `renderer.py` (shared skia-python renderer)
   → `viewer.py` (pygame-ce) & `export.py` (imageio-ffmpeg libx264 pipe).
   Optional CV pipeline lives exclusively under `src/court_replay/extract/`.
3. Centre-origin metre coordinates (`+x` right basket, `+y` near sideline /
   bottom). Support `--league nba` (28.65 × 15.24 m) and `--league fiba`
   (28.0 × 15.0 m).
4. Strict visibility & provenance semantics:
   - Never treat carried/unobserved rows as measured positions.
   - Never fill unknown metrics with zero (`None` / `NaN` / JSON `null`).
   - Clip spatial control & shell stats to `view.parquet` visible camera
     polygon; unknown camera coverage hides regional stats.
   - Never allow tracking IDs or optical flow to cross broadcast shot cuts.
   - All calibration anchors require explicit confirmation provenance.

### Required Modules
- `src/court_replay/tracking.py` (`game.json`, `frames.parquet`, `view.parquet`, `boxes.parquet`, `Segment`, `MatchMeta`/`GameMeta`, `Clip`)
- `src/court_replay/colours.py` (WCAG ≥ 4.5:1 hardwood contrast, ΔE ≥ 25 team separation)
- `src/court_replay/synthetic.py` (deterministic 10-second 5v5 basketball possession: horn/high pick-and-roll, drive-and-kick, weak-side rotation, passes, ball-carrier transfers)
- `src/court_replay/importers.py` (generic JSON/Parquet + SportVU-style importer)
- `src/court_replay/stats.py` (possession %, pass counts, speed/distance with 0.5 s centered window, burst/sprint counts, heatmaps, convex hull spacing, nearest-player Voronoi court control, defensive shell depth, ball-carrier pressure & closeout speed, paint touches, heuristic screen proximity, shot-zone classification)
- `src/court_replay/renderer.py` (modern anti-aliased skia-python hardwood court with clean broadcast aesthetic, optional subtle wood-plank shading, painted keys, 3PT arcs, restricted arcs, center logo ring, crisp player discs/rings, trails, heatmaps, convex hull, Voronoi court control, pressure vectors, speed badges, full & compact telemetry HUDs)
- `src/court_replay/viewer.py` (pygame-ce interactive player with all hotkeys)
- `src/court_replay/export.py` (1080p standalone & 3840×1080 side-by-side MP4 via imageio-ffmpeg/libx264 CRF 16, atomic temp-file output)
- `src/court_replay/extract/`:
  `court_model.py`, `homography.py`, `calibration.py`, `calibrate_ui.py`,
  `detect.py`, `track.py`, `teams.py`, `ball.py`, `cleanup.py`, `shots.py`,
  `annotate.py`, `device.py`, `video.py`, `pipeline.py`
- `src/court_replay/cli.py` (`demo`, `import`, `calibrate`, `extract`, `view`, `stats`, `render`)
- `tests/` (unit tests for tracking contract, court landmarks, exact-value stats, visibility masking, renderer frame budget `< 40 ms` @ 1080p, CLI smoke, and headless viewer smoke)

### Verification Gates
1. `court-replay demo --offline --no-view -o build/demo` writes a valid 5v5 clip.
2. `court-replay stats build/demo` prints clean JSON telemetry with zero NaN strings (strict JSON `null`).
3. `court-replay render build/demo -o build/demo.mp4 --trails --shape --control --lines --pressure --labels speed` produces a valid H.264 1080p MP4.
4. `SDL_VIDEODRIVER=dummy pytest -q` passes 100% with zero display or GPU required.
```

---

## 8. Phased Execution Plan (On Your Call)

1. **Phase 1 — Core Foundation & Offline 5v5 Engine:** Scaffold `court-replay`, `pyproject.toml`, `tracking.py`, `court_model.py`, `colours.py`, `synthetic.py`, `cli.py`.
2. **Phase 2 — Spatial Analytics Engine (`stats.py`):** Implement possession, passes, speed/sprints, spacing hull, Voronoi court control, defensive shell, ball pressure, paint touches, screen heuristic, shot zones.
3. **Phase 3 — High-Tech Skia Renderer, Viewer & Exporter:** Anti-aliased hardwood court, all visual overlays, interactive `pygame-ce` viewer, `1080p` & `3840×1080` side-by-side MP4 export.
4. **Phase 4 — Broadcast Computer Vision Extractor (`extract/`):** Port `pitch-replay`'s RF-DETR + ByteTrack + CIELAB clustering + optical-flow homography + shot cuts + assisted court calibration UI + content-keyed stage cache.
5. **Phase 5 — Verification & Demo Export:** Run headless `pytest`, verify render frame budget (`< 40 ms`), generate offline 5v5 demo stats + MP4.

---

## 9. Honest Technical Caveats (Basketball vs Football)
- **3D Ball Trajectory:** Planar homography maps the **court floor (`z = 0`)**. A basketball in mid-air during high arcs, lobs, or shots projects behind its true floor shadow (`x, y`). Ground-plane stats should flag rapid vertical jumps and rely on ball-handler possession when airborne.
- **Dense Paint Occlusion:** 10 players in a `4.88 × 5.79 m` paint cause more occlusions than football — tighter ByteTrack re-ID / fragment stitching and court-boundary checks are essential.
- **Camera Pans:** Broadcast basketball cameras pan faster between half-courts than wide football tactical cams; anchor keyframes should be placed every `2–3 s` (vs `4 s` in football) or paired with an automatic court-keypoint model.
- **No Built-In Footage or Weights:** Just like `pitch-replay`, model weights download at runtime (`RF_HOME`), and users supply their own broadcast clips.
