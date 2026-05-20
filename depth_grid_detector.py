"""
depth_grid_detector.py
----------------------
Detect 3x3 grid boundary using depth discontinuity.

Key insight from data:
  - Grid frame structure : z in [1.5, 3.5] m  (valid, close)
  - Cell interior        : z = 0 or z > 5m    (invalid/transparent)
  - Boundary between them = grid lines

Pipeline:
  1. Mask pixels where depth is valid AND in grid-frame range
  2. Project mask horizontally and vertically
  3. Cluster projection peaks -> H lines + V lines
  4. Build 3x3 cell boundaries

Run:
    python3 depth_grid_detector.py \
        --bag /path/to/file.bag \
        --model /path/to/best.pt \
        --out ./depth_grid_out \
        --max_frames 50 --step 5
"""

import argparse
import json
import os
import cv2
import numpy as np
import pyrealsense2 as rs
from ultralytics import YOLO

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

# Temporal voting -- accumulate grid lines across frames
VOTE_WINDOW   = 10    # keep last N valid grid detections
VOTE_MERGE    = 40    # merge votes within this px distance

# Depth range of grid frame structure (meters)
GRID_DEPTH_MIN = 1.5
GRID_DEPTH_MAX = 3.5

# Projection clustering
MERGE_DIST     = 25    # px -- merge nearby peaks
MIN_PEAK_RATIO = 0.15  # min projection value relative to max

# Grid
GRID_ROWS    = 3
GRID_COLS    = 3
ROW_LABELS   = ["top", "mid", "bottom"]
COL_LABELS   = ["left", "center", "right"]

# YOLO
YOLO_CONF    = 0.35

# Depth pose sampling
DEPTH_R      = 5
DEPTH_MIN    = 0.2
DEPTH_MAX    = 5.0

COLORS = {
    "red_cube":  (0,   0,   220),
    "blue_cube": (220, 80,  0),
    "empty":     (60,  60,  60),
    "grid":      (0,   220, 220),
}

# ---------------------------------------------------------------------------
# Grid Detection from Depth
# ---------------------------------------------------------------------------

def detect_grid_from_depth(depth_img: np.ndarray,
                            img_shape: tuple) -> dict:
    """
    Find grid H/V lines using depth projection.

    Args:
        depth_img : raw depth array (uint16, scale *0.001 = meters)
        img_shape : (height, width) of color frame

    Returns:
        {
          "valid"  : bool,
          "h_lines": [y1, y2, ...],   # pixel positions in color frame
          "v_lines": [x1, x2, ...],
          "cells"  : {(row,col): (x1,y1,x2,y2)}
        }
    """
    depth_m = depth_img.astype(float) * 0.001

    # Mask: pixels on grid frame structure
    grid_mask = ((depth_m >= GRID_DEPTH_MIN) &
                 (depth_m <= GRID_DEPTH_MAX)).astype(np.uint8)

    # Morphological cleanup -- keep only solid regions
    k     = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    clean = cv2.morphologyEx(grid_mask, cv2.MORPH_OPEN, k)

    # Projection
    h_proj = clean.sum(axis=1).astype(float)   # sum along columns -> per row
    v_proj = clean.sum(axis=0).astype(float)   # sum along rows    -> per col

    h_lines = _find_peaks(h_proj, MERGE_DIST, MIN_PEAK_RATIO)
    v_lines = _find_peaks(v_proj, MERGE_DIST, MIN_PEAK_RATIO)

    # Need at least 2H + 2V for a 3x3 grid
    valid = len(h_lines) >= 2 and len(v_lines) >= 2

    cells = {}
    if valid:
        img_h, img_w = img_shape[:2]
        all_h = _extend([0] + h_lines + [img_h], 0, img_h)
        all_v = _extend([0] + v_lines + [img_w], 0, img_w)

        # Take only the 4 most significant lines (2 inner + 2 outer)
        # to define a 3x3 grid
        all_h = _select_grid_lines(all_h, GRID_ROWS + 1)
        all_v = _select_grid_lines(all_v, GRID_COLS + 1)

        for r in range(len(all_h) - 1):
            for c in range(len(all_v) - 1):
                cells[(r, c)] = (all_v[c], all_h[r],
                                  all_v[c+1], all_h[r+1])

    return {
        "valid":   valid,
        "h_lines": h_lines,
        "v_lines": v_lines,
        "cells":   cells,
        "h_count": len(h_lines),
        "v_count": len(v_lines),
    }


def _find_peaks(proj: np.ndarray, merge_dist: int,
                min_ratio: float) -> list[int]:
    """Find and cluster projection peaks."""
    if proj.max() == 0:
        return []
    threshold = proj.max() * min_ratio
    active    = np.where(proj >= threshold)[0]
    if not len(active):
        return []

    # Cluster consecutive indices
    clusters = []
    group    = [active[0]]
    for p in active[1:]:
        if p - group[-1] <= merge_dist:
            group.append(p)
        else:
            clusters.append(int(np.mean(group)))
            group = [p]
    clusters.append(int(np.mean(group)))
    return clusters


def _extend(lines: list, lo: int, hi: int) -> list:
    result = sorted(set(lines))
    if not result or result[0] > lo + MERGE_DIST:
        result = [lo] + result
    if result[-1] < hi - MERGE_DIST:
        result = result + [hi]
    return result


def _select_grid_lines(lines: list, n: int) -> list:
    """Select n most evenly-spaced lines from candidates."""
    if len(lines) <= n:
        return lines
    # Keep first, last, and n-2 evenly spaced interior
    step   = (len(lines) - 1) / (n - 1)
    chosen = [lines[int(round(i * step))] for i in range(n)]
    return sorted(set(chosen))


# ---------------------------------------------------------------------------
# Cell Mapping
# ---------------------------------------------------------------------------

def cell_label(row: int, col: int) -> str:
    r = ROW_LABELS[row] if row < len(ROW_LABELS) else f"row{row}"
    c = COL_LABELS[col] if col < len(COL_LABELS) else f"col{col}"
    return f"{r}_{c}"


def point_to_cell(cx: float, cy: float,
                  cells: dict) -> tuple | None:
    for (r, c), (x1, y1, x2, y2) in cells.items():
        if x1 <= cx <= x2 and y1 <= cy <= y2:
            return (r, c)
    return None


# ---------------------------------------------------------------------------
# Depth Pose
# ---------------------------------------------------------------------------

def get_pose(depth_frame, intrinsics, cx: float, cy: float) -> dict:
    if depth_frame is None:
        return {"valid": False}
    ix, iy = int(round(cx)), int(round(cy))
    depths = []
    for dy in range(-DEPTH_R, DEPTH_R + 1):
        for dx in range(-DEPTH_R, DEPTH_R + 1):
            nx, ny = ix + dx, iy + dy
            if 0 <= nx < intrinsics.width and 0 <= ny < intrinsics.height:
                d = depth_frame.get_distance(nx, ny)
                if DEPTH_MIN < d < DEPTH_MAX:
                    depths.append(d)
    if not depths:
        return {"valid": False}
    d_m = float(np.median(depths))
    p   = rs.rs2_deproject_pixel_to_point(intrinsics, [cx, cy], d_m)
    return {"x": round(p[0], 4), "y": round(p[1], 4),
            "z": round(p[2], 4), "valid": True}


# ---------------------------------------------------------------------------
# Visualization
# ---------------------------------------------------------------------------

def draw_grid(vis: np.ndarray, grid: dict,
              grid_state: dict) -> np.ndarray:
    img_h, img_w = vis.shape[:2]

    for y in grid["h_lines"]:
        cv2.line(vis, (0, y), (img_w, y), COLORS["grid"], 2)
    for x in grid["v_lines"]:
        cv2.line(vis, (x, 0), (x, img_h), COLORS["grid"], 2)

    for (r, c), (x1, y1, x2, y2) in grid["cells"].items():
        key   = (r, c)
        info  = grid_state.get(key, {"state": "empty", "class": None})
        state = info["state"]
        color = COLORS.get(info.get("class"), COLORS["empty"])

        if state != "empty":
            overlay = vis.copy()
            cv2.rectangle(overlay, (x1, y1), (x2, y2), color, -1)
            cv2.addWeighted(overlay, 0.18, vis, 0.82, 0, vis)

        lbl = cell_label(r, c)
        cv2.putText(vis, lbl,   (x1+4, y1+15),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.38, COLORS["grid"], 1)
        cv2.putText(vis, state, (x1+4, y1+28),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.35, color, 1)

    return vis


# ---------------------------------------------------------------------------
# Main Pipeline (one frame)
# ---------------------------------------------------------------------------

def process_frame(color_bgr, depth_raw, depth_frame,
                  depth_intr, model) -> tuple:
    vis = color_bgr.copy()

    # Step 1: detect grid from depth
    grid = detect_grid_from_depth(depth_raw, color_bgr.shape)

    status = (f"GRID OK ({grid['h_count']}H {grid['v_count']}V)"
              if grid["valid"] else
              f"GRID FAIL ({grid['h_count']}H {grid['v_count']}V needed 2+2)")
    color  = (0, 200, 0) if grid["valid"] else (0, 0, 220)
    cv2.putText(vis, status, (10, 25),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)

    # Step 2: YOLO
    results    = model(color_bgr, conf=YOLO_CONF, verbose=False)
    detections = []
    grid_state = {}

    for box in results[0].boxes:
        x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
        conf = float(box.conf[0])
        cls  = model.names[int(box.cls[0])]
        cx   = (x1 + x2) / 2
        cy   = (y1 + y2) / 2

        pose  = get_pose(depth_frame, depth_intr, cx, cy)
        cell  = point_to_cell(cx, cy, grid["cells"]) if grid["valid"] else None
        clbl  = cell_label(*cell) if cell else "no_grid"

        det = {"class": cls, "conf": round(conf, 3),
               "bbox": [x1,y1,x2,y2], "cx": cx, "cy": cy,
               "cell": cell, "cell_label": clbl, "pose": pose}
        detections.append(det)

        # Draw on vis
        c = COLORS.get(cls, (200,200,200))
        cv2.rectangle(vis, (x1,y1), (x2,y2), c, 2)
        cv2.circle(vis, (int(cx),int(cy)), 5, c, -1)
        z_str = f"z={pose['z']:.2f}m" if pose.get("valid") else ""
        cv2.putText(vis, f"{cls} {conf:.2f} [{clbl}] {z_str}",
                    (x1, y1-6), cv2.FONT_HERSHEY_SIMPLEX, 0.4, c, 1)

        # Update grid state
        if cell:
            existing = grid_state.get(cell)
            if not existing or conf > existing["conf"]:
                grid_state[cell] = {
                    "state": f"kfs_present_{cls.replace('_cube','')}",
                    "class": cls, "conf": round(conf,3), "pose": pose
                }

    # Step 3: draw grid overlay
    if grid["valid"]:
        vis = draw_grid(vis, grid, grid_state)

    result = {
        "grid_valid": grid["valid"],
        "h_lines": grid["h_lines"],
        "v_lines": grid["v_lines"],
        "detections": detections,
        "grid_state": {str(k): v for k,v in grid_state.items()},
    }
    return vis, result


# ---------------------------------------------------------------------------
# Temporal Voting
# ---------------------------------------------------------------------------

class GridVoter:
    """
    Accumulate valid grid detections across frames.
    When current frame fails, use voted (stable) grid instead.
    """
    def __init__(self):
        self.h_history = []   # list of h_lines lists
        self.v_history = []   # list of v_lines lists

    def update(self, grid: dict):
        """Add a valid grid detection to history."""
        if not grid["valid"]:
            return
        self.h_history.append(grid["h_lines"])
        self.v_history.append(grid["v_lines"])
        # Keep only last VOTE_WINDOW
        if len(self.h_history) > VOTE_WINDOW:
            self.h_history.pop(0)
            self.v_history.pop(0)

    def get_stable_grid(self, img_shape: tuple) -> dict:
        """
        Return stable grid from voted lines.
        Cluster all accumulated line positions and pick best 2H + 2V.
        """
        if not self.h_history:
            return {"valid": False, "h_lines": [], "v_lines": [], "cells": {}}

        # Flatten all votes
        all_h = sorted([y for ys in self.h_history for y in ys])
        all_v = sorted([x for xs in self.v_history for x in xs])

        # Cluster votes
        h_voted = _cluster_votes(all_h, VOTE_MERGE)
        v_voted = _cluster_votes(all_v, VOTE_MERGE)

        valid = len(h_voted) >= 2 and len(v_voted) >= 2

        cells = {}
        if valid:
            img_h, img_w = img_shape[:2]
            all_h_ext = _extend([0] + h_voted + [img_h], 0, img_h)
            all_v_ext = _extend([0] + v_voted + [img_w], 0, img_w)
            all_h_sel = _select_grid_lines(all_h_ext, GRID_ROWS + 1)
            all_v_sel = _select_grid_lines(all_v_ext, GRID_COLS + 1)
            for r in range(len(all_h_sel) - 1):
                for c in range(len(all_v_sel) - 1):
                    cells[(r, c)] = (all_v_sel[c], all_h_sel[r],
                                     all_v_sel[c+1], all_h_sel[r+1])

        return {
            "valid":   valid,
            "h_lines": h_voted,
            "v_lines": v_voted,
            "cells":   cells,
            "h_count": len(h_voted),
            "v_count": len(v_voted),
            "from_vote": True,
        }

    @property
    def has_history(self):
        return len(self.h_history) > 0


def _cluster_votes(positions: list, merge_dist: int) -> list:
    """Cluster a list of positions by proximity, return centroids."""
    if not positions:
        return []
    groups = [[positions[0]]]
    for p in positions[1:]:
        if p - groups[-1][-1] <= merge_dist:
            groups[-1].append(p)
        else:
            groups.append([p])
    return [int(np.mean(g)) for g in groups]


# ---------------------------------------------------------------------------
# process_frame_with_grid (use pre-computed grid)
# ---------------------------------------------------------------------------

def process_frame_with_grid(color_bgr, depth_raw, depth_frame,
                             depth_intr, model, grid) -> tuple:
    """Same as process_frame but uses a pre-computed grid (from voter)."""
    vis = color_bgr.copy()

    cv2.putText(vis, f"GRID VOTED H={grid['h_lines']} V={grid['v_lines']}",
                (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 165, 255), 2)

    results    = model(color_bgr, conf=YOLO_CONF, verbose=False)
    detections = []
    grid_state = {}

    for box in results[0].boxes:
        x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
        conf = float(box.conf[0])
        cls  = model.names[int(box.cls[0])]
        cx   = (x1 + x2) / 2
        cy   = (y1 + y2) / 2
        pose = get_pose(depth_frame, depth_intr, cx, cy)
        cell = point_to_cell(cx, cy, grid["cells"])
        clbl = cell_label(*cell) if cell else "no_grid"

        det = {"class": cls, "conf": round(conf, 3),
               "bbox": [x1,y1,x2,y2], "cx": cx, "cy": cy,
               "cell": cell, "cell_label": clbl, "pose": pose}
        detections.append(det)

        c = COLORS.get(cls, (200,200,200))
        cv2.rectangle(vis, (x1,y1), (x2,y2), c, 2)
        cv2.circle(vis, (int(cx),int(cy)), 5, c, -1)
        z_str = f"z={pose['z']:.2f}m" if pose.get("valid") else ""
        cv2.putText(vis, f"{cls} [{clbl}] {z_str}",
                    (x1, y1-6), cv2.FONT_HERSHEY_SIMPLEX, 0.4, c, 1)

        if cell:
            existing = grid_state.get(cell)
            if not existing or conf > existing["conf"]:
                grid_state[cell] = {
                    "state": f"kfs_present_{cls.replace('_cube','')}",
                    "class": cls, "conf": round(conf,3), "pose": pose
                }

    vis = draw_grid(vis, grid, grid_state)

    result = {
        "grid_valid": grid["valid"],
        "h_lines": grid["h_lines"],
        "v_lines": grid["v_lines"],
        "detections": detections,
        "grid_state": {str(k): v for k,v in grid_state.items()},
    }
    return vis, result


# ---------------------------------------------------------------------------
# Run
# ---------------------------------------------------------------------------

def run(bag_path, model_path, out_dir, max_frames, step):
    os.makedirs(out_dir, exist_ok=True)
    model    = YOLO(model_path)
    pipeline = rs.pipeline()
    config   = rs.config()
    config.enable_device_from_file(bag_path, repeat_playback=False)
    profile  = pipeline.start(config)
    align    = rs.align(rs.stream.color)
    depth_intr = (profile.get_stream(rs.stream.depth)
                         .as_video_stream_profile().get_intrinsics())

    all_results = []
    frame_idx = processed = 0
    voter = GridVoter()   # temporal accumulator

    try:
        while processed < max_frames:
            frames = pipeline.wait_for_frames(timeout_ms=5000)
            frame_idx += 1
            if frame_idx % step != 0:
                continue

            aligned     = align.process(frames)
            color_frame = aligned.get_color_frame()
            depth_frame = aligned.get_depth_frame()
            if not color_frame or not depth_frame:
                continue

            color_bgr  = cv2.cvtColor(
                np.asanyarray(color_frame.get_data()), cv2.COLOR_RGB2BGR)
            depth_raw  = np.asanyarray(depth_frame.get_data())

            vis, result = process_frame(
                color_bgr, depth_raw, depth_frame, depth_intr, model)

            # Update voter with this frame's grid
            raw_grid = detect_grid_from_depth(depth_raw, color_bgr.shape)
            voter.update(raw_grid)

            # If current frame grid failed but we have history -> use voted grid
            if not result["grid_valid"] and voter.has_history:
                stable_grid = voter.get_stable_grid(color_bgr.shape)
                if stable_grid["valid"]:
                    vis, result = process_frame_with_grid(
                        color_bgr, depth_raw, depth_frame,
                        depth_intr, model, stable_grid)
                    result["grid_source"] = "voted"
                else:
                    result["grid_source"] = "none"
            else:
                result["grid_source"] = "live"

            cv2.imwrite(os.path.join(out_dir, f"frame{frame_idx:05d}.png"), vis)

            src = result.get("grid_source","?")
            g   = "OK" if result["grid_valid"] else "FAIL"
            print(f"frame {frame_idx:05d} | grid={g}({src}) "
                  f"H={result['h_lines']} V={result['v_lines']} "
                  f"| {len(result['detections'])} cubes")
            for d in result["detections"]:
                print(f"  {d['class']:12s} conf={d['conf']:.2f} "
                      f"cell={d['cell_label']} "
                      f"z={d['pose'].get('z','?')}m")

            all_results.append({"frame": frame_idx, **result})
            processed += 1

    except RuntimeError as e:
        print(f"End: {e}")
    finally:
        pipeline.stop()

    with open(os.path.join(out_dir, "results.json"), "w") as f:
        json.dump(all_results, f, indent=2, default=str)
    print(f"\nDone. {processed} frames -> {out_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--bag",        required=True)
    parser.add_argument("--model",      required=True)
    parser.add_argument("--out",        default="./depth_grid_out")
    parser.add_argument("--max_frames", type=int, default=50)
    parser.add_argument("--step",       type=int, default=5)
    args = parser.parse_args()
    run(args.bag, args.model, args.out, args.max_frames, args.step)