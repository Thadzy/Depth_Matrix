"""
forest_pipeline.py
------------------
Full pipeline for ABU Robocon 2026 forest block detection:

  1. YOLO (best.pt)     -> detect red_cube / blue_cube + bbox
  2. Hough Line         -> detect black grid lines -> 3x3 cell boundaries
  3. Cell mapping       -> assign each cube bbox centroid to a grid cell
  4. Depth (RealSense)  -> get 3D pose of each detected cube
  5. ROS2 publisher     -> publish ForestState msg

Coordinate convention (camera frame):
  x: right, y: down, z: forward (into scene)

Run offline on .bag:
    python3 forest_pipeline.py --bag /path/to/file.bag --model /path/to/best.pt

Run live (ROS2 mode):
    python3 forest_pipeline.py --model /path/to/best.pt --ros
"""

import argparse
import json
import os
import time
import cv2
import numpy as np
import pyrealsense2 as rs
from ultralytics import YOLO

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

YOLO_CONF       = 0.3          # minimum confidence threshold
YOLO_CLASSES    = None         # None = all classes; or ["red_cube","blue_cube"]

# Grid detection (Hough)
CANNY_LOW       = 30
CANNY_HIGH      = 100
HOUGH_THRESHOLD = 60           # min votes for a line
HOUGH_MIN_LEN   = 80           # min line length in px
HOUGH_MAX_GAP   = 20           # max gap in a line
LINE_ANGLE_TOL  = 10           # degrees from 0/90 to count as H/V line
LINE_MERGE_DIST = 30           # merge lines within this px distance

# Depth
DEPTH_VALID_MIN = 0.2          # m
DEPTH_VALID_MAX = 5.0          # m
DEPTH_SAMPLE_R  = 5            # sample radius in px

# Visualization
COLORS = {
    "red_cube":  (0,   0,   220),
    "blue_cube": (220, 80,  0),
    "empty":     (80,  80,  80),
    "grid":      (0,   200, 200),
    "unknown":   (160, 160, 160),
}

# ---------------------------------------------------------------------------
# Grid Detection via Hough Lines
# ---------------------------------------------------------------------------

def detect_grid(frame_bgr: np.ndarray) -> dict:
    """
    Detect 3x3 grid from black divider lines using Hough transform.

    Returns:
        {
          "h_lines": [y0, y1, y2, y3],   # 4 horizontal line positions (px)
          "v_lines": [x0, x1, x2, x3],   # 4 vertical line positions (px)
          "valid":   bool,
          "cells":   {(row,col): (x1,y1,x2,y2)}  # cell bboxes
        }
    """
    gray  = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, CANNY_LOW, CANNY_HIGH)

    lines = cv2.HoughLinesP(
        edges,
        rho=1, theta=np.pi/180,
        threshold=HOUGH_THRESHOLD,
        minLineLength=HOUGH_MIN_LEN,
        maxLineGap=HOUGH_MAX_GAP,
    )

    if lines is None:
        return {"valid": False, "h_lines": [], "v_lines": [], "cells": {}}

    h_positions = []  # y-coords of horizontal lines
    v_positions = []  # x-coords of vertical lines

    for line in lines:
        x1, y1, x2, y2 = line[0]
        angle = abs(np.degrees(np.arctan2(y2 - y1, x2 - x1)))

        if angle < LINE_ANGLE_TOL:                     # horizontal
            h_positions.append((y1 + y2) // 2)
        elif abs(angle - 90) < LINE_ANGLE_TOL:         # vertical
            v_positions.append((x1 + x2) // 2)

    # Merge nearby lines
    h_lines = _merge_lines(sorted(h_positions), LINE_MERGE_DIST)
    v_lines = _merge_lines(sorted(v_positions), LINE_MERGE_DIST)

    # Need at least 2H + 2V to define a 3x3 grid (outer border optional)
    valid = len(h_lines) >= 2 and len(v_lines) >= 2

    # Build cell bboxes from line intersections
    cells = {}
    if valid:
        # Extend to frame edges if outer border missing
        img_h, img_w = frame_bgr.shape[:2]
        hs = _extend_to_frame(h_lines, 0, img_h)
        vs = _extend_to_frame(v_lines, 0, img_w)

        for r in range(len(hs) - 1):
            for c in range(len(vs) - 1):
                cells[(r, c)] = (vs[c], hs[r], vs[c+1], hs[r+1])

    return {
        "valid":   valid,
        "h_lines": h_lines,
        "v_lines": v_lines,
        "cells":   cells,
    }


def _merge_lines(positions: list, dist: int) -> list:
    """Merge line positions within dist px of each other."""
    if not positions:
        return []
    merged = [positions[0]]
    for p in positions[1:]:
        if p - merged[-1] > dist:
            merged.append(p)
        else:
            merged[-1] = (merged[-1] + p) // 2  # average
    return merged


def _extend_to_frame(lines: list, lo: int, hi: int) -> list:
    """Prepend lo and append hi if not already close to frame edge."""
    result = list(lines)
    if not result or result[0] > lo + LINE_MERGE_DIST:
        result = [lo] + result
    if result[-1] < hi - LINE_MERGE_DIST:
        result = result + [hi]
    return result


# ---------------------------------------------------------------------------
# Cell Mapping
# ---------------------------------------------------------------------------

ROW_LABELS = ["top", "mid", "bottom"]
COL_LABELS = ["left", "center", "right"]

def point_to_cell(cx: float, cy: float, cells: dict) -> tuple | None:
    """
    Find which grid cell (row, col) contains point (cx, cy).
    Returns (row, col) or None if outside all cells.
    """
    for (r, c), (x1, y1, x2, y2) in cells.items():
        if x1 <= cx <= x2 and y1 <= cy <= y2:
            return (r, c)
    return None


def cell_label(row: int, col: int) -> str:
    r = ROW_LABELS[row] if row < len(ROW_LABELS) else f"row{row}"
    c = COL_LABELS[col] if col < len(COL_LABELS) else f"col{col}"
    return f"{r}_{c}"


# ---------------------------------------------------------------------------
# Depth Pose
# ---------------------------------------------------------------------------

def get_pose(depth_frame, intrinsics, cx: float, cy: float) -> dict:
    """Sample depth at centroid and deproject to 3D camera-frame coords."""
    ix, iy = int(round(cx)), int(round(cy))
    depths = []
    for dy in range(-DEPTH_SAMPLE_R, DEPTH_SAMPLE_R + 1):
        for dx in range(-DEPTH_SAMPLE_R, DEPTH_SAMPLE_R + 1):
            nx, ny = ix + dx, iy + dy
            if 0 <= nx < intrinsics.width and 0 <= ny < intrinsics.height:
                d = depth_frame.get_distance(nx, ny)
                if DEPTH_VALID_MIN < d < DEPTH_VALID_MAX:
                    depths.append(d)
    if not depths:
        return {"x": None, "y": None, "z": None, "valid": False}
    d_m = float(np.median(depths))
    p   = rs.rs2_deproject_pixel_to_point(intrinsics, [cx, cy], d_m)
    return {"x": round(p[0], 4), "y": round(p[1], 4),
            "z": round(p[2], 4), "valid": True}


# ---------------------------------------------------------------------------
# Visualization
# ---------------------------------------------------------------------------

def draw_grid_overlay(vis: np.ndarray, grid: dict, grid_state: dict) -> np.ndarray:
    """Draw grid lines and cell state labels."""
    for y in grid["h_lines"]:
        cv2.line(vis, (0, y), (vis.shape[1], y), COLORS["grid"], 2)
    for x in grid["v_lines"]:
        cv2.line(vis, (x, 0), (x, vis.shape[0]), COLORS["grid"], 2)

    for (r, c), (x1, y1, x2, y2) in grid["cells"].items():
        key   = (r, c)
        info  = grid_state.get(key, {"state": "empty", "class": None})
        state = info["state"]
        color = COLORS.get(info.get("class", "unknown"), COLORS["empty"])

        # Light fill for occupied cells
        if state != "empty":
            overlay = vis.copy()
            cv2.rectangle(overlay, (x1, y1), (x2, y2), color, -1)
            cv2.addWeighted(overlay, 0.15, vis, 0.85, 0, vis)

        # Cell label
        lbl = cell_label(r, c)
        cv2.putText(vis, lbl,   (x1+4, y1+16),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, COLORS["grid"], 1, cv2.LINE_AA)
        cv2.putText(vis, state, (x1+4, y1+30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.38, color, 1, cv2.LINE_AA)

    return vis


def draw_detections(vis: np.ndarray, detections: list) -> np.ndarray:
    """Draw YOLO bboxes with class + confidence + cell assignment."""
    for d in detections:
        x1, y1, x2, y2 = d["bbox"]
        cls   = d["class"]
        color = COLORS.get(cls, COLORS["unknown"])

        cv2.rectangle(vis, (x1, y1), (x2, y2), color, 2)
        cx, cy = int(d["cx"]), int(d["cy"])
        cv2.circle(vis, (cx, cy), 5, color, -1)

        label = f"{cls} {d['conf']:.2f}"
        if d.get("cell_label"):
            label += f" [{d['cell_label']}]"
        if d.get("pose", {}).get("valid"):
            label += f" z={d['pose']['z']:.2f}m"

        cv2.putText(vis, label, (x1, y1 - 6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA)
    return vis


# ---------------------------------------------------------------------------
# Main Pipeline (one frame)
# ---------------------------------------------------------------------------

def process_frame(color_bgr: np.ndarray,
                  depth_frame,
                  depth_intr,
                  model: YOLO) -> tuple[np.ndarray, dict]:
    """
    Run full pipeline on one frame.
    Returns (visualization_image, result_dict).
    """
    vis = color_bgr.copy()

    # --- Step 1: YOLO detection ---
    results    = model(color_bgr, conf=YOLO_CONF, verbose=False)
    detections = []

    for box in results[0].boxes:
        x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
        conf  = float(box.conf[0])
        cls   = model.names[int(box.cls[0])]
        cx    = (x1 + x2) / 2
        cy    = (y1 + y2) / 2

        # Get depth pose
        pose = get_pose(depth_frame, depth_intr, cx, cy) \
               if depth_frame is not None else {"valid": False}

        detections.append({
            "class": cls,
            "conf":  round(conf, 3),
            "bbox":  [x1, y1, x2, y2],
            "cx":    cx,
            "cy":    cy,
            "pose":  pose,
            "cell":  None,
            "cell_label": None,
        })

    # --- Step 2: Grid detection ---
    grid = detect_grid(color_bgr)

    # --- Step 3: Assign detections to cells ---
    # grid_state: (row,col) -> {state, class, conf, pose}
    grid_state = {}
    if grid["valid"]:
        for det in detections:
            cell = point_to_cell(det["cx"], det["cy"], grid["cells"])
            if cell is not None:
                det["cell"]       = cell
                det["cell_label"] = cell_label(*cell)
                # Keep highest-conf detection per cell
                existing = grid_state.get(cell)
                if existing is None or det["conf"] > existing["conf"]:
                    grid_state[cell] = {
                        "state": f"kfs_present_{det['class'].replace('_cube','')}",
                        "class": det["class"],
                        "conf":  det["conf"],
                        "pose":  det["pose"],
                    }

    # --- Step 4: Visualization ---
    if grid["valid"]:
        vis = draw_grid_overlay(vis, grid, grid_state)
    vis = draw_detections(vis, detections)

    # Grid valid indicator
    gv_txt = "GRID OK" if grid["valid"] else "GRID NOT FOUND"
    gv_col = (0, 220, 0) if grid["valid"] else (0, 0, 220)
    cv2.putText(vis, gv_txt, (10, 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, gv_col, 2, cv2.LINE_AA)

    result = {
        "grid_valid":  grid["valid"],
        "detections":  detections,
        "grid_state":  {str(k): v for k, v in grid_state.items()},
    }

    return vis, result


# ---------------------------------------------------------------------------
# Offline .bag mode
# ---------------------------------------------------------------------------

def run_bag(bag_path: str, model_path: str, out_dir: str,
            max_frames: int, step: int):
    os.makedirs(out_dir, exist_ok=True)

    model    = YOLO(model_path)
    pipeline = rs.pipeline()
    config   = rs.config()
    config.enable_device_from_file(bag_path, repeat_playback=False)

    profile     = pipeline.start(config)
    align       = rs.align(rs.stream.color)
    depth_intr  = (profile.get_stream(rs.stream.depth)
                          .as_video_stream_profile()
                          .get_intrinsics())

    all_results = []
    frame_idx   = 0
    processed   = 0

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

            color_bgr = cv2.cvtColor(
                np.asanyarray(color_frame.get_data()), cv2.COLOR_RGB2BGR)

            vis, result = process_frame(
                color_bgr, depth_frame, depth_intr, model)

            cv2.imwrite(os.path.join(out_dir, f"frame{frame_idx:05d}.png"), vis)

            print(f"frame {frame_idx:05d} | grid={'OK' if result['grid_valid'] else 'FAIL'} "
                  f"| {len(result['detections'])} cubes")
            for d in result["detections"]:
                z = d['pose'].get('z', '?')
                print(f"  {d['class']:12s} conf={d['conf']:.2f} "
                      f"cell={d['cell_label']} z={z}m")

            all_results.append({"frame": frame_idx, **result})
            processed += 1

    except RuntimeError as e:
        print(f"End of bag: {e}")
    finally:
        pipeline.stop()

    with open(os.path.join(out_dir, "results.json"), "w") as f:
        json.dump(all_results, f, indent=2, default=str)
    print(f"\nDone. {processed} frames -> {out_dir}")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--bag",        default=None)
    parser.add_argument("--model",      required=True)
    parser.add_argument("--out",        default="./pipeline_out")
    parser.add_argument("--max_frames", type=int, default=50)
    parser.add_argument("--step",       type=int, default=5)
    args = parser.parse_args()

    if args.bag:
        run_bag(args.bag, args.model, args.out, args.max_frames, args.step)
    else:
        print("No --bag specified. Use --bag for offline mode.")