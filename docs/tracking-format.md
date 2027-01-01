# Tracking Format Contract (`format_version = 1`)

Every `court-replay` clip is a self-contained folder with a strict, validated schema:

## Files

| File | Required | Purpose |
| --- | --- | --- |
| `game.json` | Yes | Court dimensions, league preset (`nba` \| `fiba`), team names/colors, `fps`, `n_frames`, `home_attacks`, `source`, `source_video`, `video_start_s`, `segments[]` |
| `frames.parquet` | Yes | Per-frame tracked coordinates (`frame`, `t`, `track_id`, `role`, `x`, `y`, `observed`, `confidence`) |
| `view.parquet` | No (always written by extractor) | Convex camera frustum polygon clipped to court plane (`frame`, `polygon`) |
| `boxes.parquet` | No | Measured pixel bounding boxes for side-by-side annotation (`frame`, `track_id`, `x1`, `y1`, `x2`, `y2`; ball uses `track_id = 0`) |

## Coordinate System

- **Origin `(0.0, 0.0)`:** Center of midcourt jump-ball circle.
- **`+x` axis:** Toward the right basket (`+court_length / 2`).
- **`+y` axis:** Toward the near sideline / bottom (`+court_width / 2`).
- Units: **metres**.

## Visibility & Provenance Guarantees

1. `observed = False` rows are never counted as measured positions in stats or solid trails.
2. Unknown metrics serialize as JSON `null` (Python `None` / `NaN`), never `0`.
3. `view.parquet` strictly clips Voronoi space control and defensive shell depth.
4. Broadcast shot cuts and unmapped spans are flagged as `Segment(usable=False, reason="shot" | "mapping")`.
