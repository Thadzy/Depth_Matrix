"""
color_first_detector.py
-----------------------
Color-first pipeline:
  1. Mask pixels by KFS/forest color (HSV)
  2. Find blobs in color mask
  3. Validate with depth (reject invalid z)
  4. Deproject to 3D pose

Run:
    python3 color_first_detector.py \
        --bag /path/to/file.bag \
        --out ./color_out \
        --max_frames 50 \
        --step 5
"""

import argparse
import json
import os
import cv2
import numpy as np
import pyrealsense2 as rs

# ---------------------------------------------------------------------------
# Config -- venue-calibrated HSV (dark indoor lighting)
# ---------------------------------------------------------------------------

# Each class: list of (lower_hsv, upper_hsv)
COLOR_CLASSES = {
    "kfs_red": [
        ([155, 60, 20], [180, 255, 180]),
        ([0,   60, 20], [12,  255, 180]),
    ],
    "kfs_blue": [
        ([95, 60, 20], [130, 255, 180]),
    ],
    # "forest" removed -- empty slots inferred by absence of KFS, not by color
}

STATE_MAP = {
    "kfs_red":  "kfs_present_red",
    "kfs_blue": "kfs_present_blue",
}

# Pixel grid config -- divide ROI into cells, assign KFS by centroid position
# Adjust GRID_COLS/ROWS to match how many blocks visible in frame
GRID_COLS = 3   # left / center / right
GRID_ROWS = 3   # top / mid / bottom

GRID_COL_LABELS = ["left", "center", "right"]
GRID_ROW_LABELS = ["top", "mid", "bottom"]

# Blob filters
ROI_Y_MIN       = 100     # ignore above (ceiling)
ROI_Y_MAX       = 330     # ignore below (floor)
BLOB_AREA_MIN   = 600     # px^2
BLOB_AREA_MAX   = 15000   # px^2
BLOB_ASPECT_MIN = 0.35
BLOB_ASPECT_MAX = 1.8
BLOB_EDGE_MARGIN = 25     # px from frame edge
DEPTH_VALID_MIN = 0.3     # m
DEPTH_VALID_MAX = 5.0     # m

# Morphological kernel size
MORPH_K = 5

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def build_color_mask(hsv: np.ndarray, class_name: str) -> np.ndarray:
    mask = np.zeros(hsv.shape[:2], dtype=np.uint8)
    for lo, hi in COLOR_CLASSES[class_name]:
        mask |= cv2.inRange(hsv,
                            np.array(lo, dtype=np.uint8),
                            np.array(hi, dtype=np.uint8))
    return mask


def find_blobs(mask: np.ndarray) -> list[dict]:
    # Apply ROI
    roi = mask.copy()
    roi[:ROI_Y_MIN, :] = 0
    roi[ROI_Y_MAX:, :]  = 0

    # Morphological cleanup
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (MORPH_K, MORPH_K))
    roi = cv2.morphologyEx(roi, cv2.MORPH_CLOSE, k)
    roi = cv2.morphologyEx(roi, cv2.MORPH_OPEN,  k)

    num, _, stats, centroids = cv2.connectedComponentsWithStats(roi)

    img_h, img_w = mask.shape[:2]
    blobs = []
    for i in range(1, num):
        area = stats[i, cv2.CC_STAT_AREA]
        if not (BLOB_AREA_MIN <= area <= BLOB_AREA_MAX):
            continue

        x = stats[i, cv2.CC_STAT_LEFT]
        y = stats[i, cv2.CC_STAT_TOP]
        w = stats[i, cv2.CC_STAT_WIDTH]
        h = stats[i, cv2.CC_STAT_HEIGHT]
        cx, cy = centroids[i]

        aspect = h / max(w, 1)
        if not (BLOB_ASPECT_MIN <= aspect <= BLOB_ASPECT_MAX):
            continue

        # Reject blobs touching frame edge
        if (x < BLOB_EDGE_MARGIN or y < BLOB_EDGE_MARGIN or
                x + w > img_w - BLOB_EDGE_MARGIN or
                y + h > img_h - BLOB_EDGE_MARGIN):
            continue

        blobs.append({
            "bbox":     [int(x), int(y), int(x+w), int(y+h)],
            "centroid": [float(cx), float(cy)],
            "area":     int(area),
            "aspect":   round(aspect, 2),
        })
    return blobs


def get_pose(depth_frame, intrinsics, cx: float, cy: float) -> dict:
    ix, iy = int(round(cx)), int(round(cy))
    depths = []
    for dy in range(-5, 6):
        for dx in range(-5, 6):
            nx, ny = ix + dx, iy + dy
            if 0 <= nx < intrinsics.width and 0 <= ny < intrinsics.height:
                d = depth_frame.get_distance(nx, ny)
                if DEPTH_VALID_MIN < d < DEPTH_VALID_MAX:
                    depths.append(d)
    if not depths:
        return {"x": None, "y": None, "z": None, "valid": False}
    depth_m = float(np.median(depths))
    p = rs.rs2_deproject_pixel_to_point(intrinsics, [cx, cy], depth_m)
    return {"x": round(p[0], 4), "y": round(p[1], 4),
            "z": round(p[2], 4), "valid": True}


def draw(vis: np.ndarray, detections: list[dict]) -> np.ndarray:
    h, w = vis.shape[:2]
    # ROI band
    cv2.line(vis, (0, ROI_Y_MIN), (w, ROI_Y_MIN), (0, 255, 255), 1)
    cv2.line(vis, (0, ROI_Y_MAX), (w, ROI_Y_MAX), (0, 255, 255), 1)

    color_map = {
        "kfs_present_red":  (0, 0, 220),
        "kfs_present_blue": (220, 80, 0),
        "empty":            (0, 200, 0),
        "unknown":          (160, 160, 160),
    }
    for d in detections:
        x1, y1, x2, y2 = d["bbox"]
        state = d["state"]
        pose  = d["pose"]
        c = color_map.get(state, (200, 200, 200))

        cv2.rectangle(vis, (x1, y1), (x2, y2), c, 2)
        cx, cy = int(d["centroid"][0]), int(d["centroid"][1])
        cv2.circle(vis, (cx, cy), 5, c, -1)

        z_str = f"z={pose['z']:.2f}m" if pose.get("valid") else "z=?"
        for i, txt in enumerate([state, f"a={d['area']}", z_str]):
            cv2.putText(vis, txt, (x1, y1 - 2 + i * 13),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.38, c, 1, cv2.LINE_AA)
    return vis


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def run(bag_path: str, out_dir: str, max_frames: int, step: int):
    os.makedirs(out_dir, exist_ok=True)

    pipeline = rs.pipeline()
    config   = rs.config()
    config.enable_device_from_file(bag_path, repeat_playback=False)

    profile      = pipeline.start(config)
    align        = rs.align(rs.stream.color)
    depth_intr   = (profile.get_stream(rs.stream.depth)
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
            hsv = cv2.cvtColor(color_bgr, cv2.COLOR_BGR2HSV)
            vis = color_bgr.copy()

            detections = []

            # --- STEP 1: color mask per class ---
            for class_name in COLOR_CLASSES:
                mask  = build_color_mask(hsv, class_name)
                blobs = find_blobs(mask)

                for blob in blobs:
                    # --- STEP 2: depth validate ---
                    cx, cy = blob["centroid"]
                    pose   = get_pose(depth_frame, depth_intr, cx, cy)
                    if not pose["valid"]:
                        continue

                    det = {
                        **blob,
                        "class":  class_name,
                        "state":  STATE_MAP.get(class_name, "unknown"),
                        "pose":   pose,
                    }
                    detections.append(det)

            # --- STEP 3: de-duplicate overlapping boxes (NMS-like) ---
            detections = nms_detections(detections, iou_thresh=0.4)

            # --- STEP 4: assign to pixel grid ---
            roi_x0 = BLOB_EDGE_MARGIN
            roi_x1 = color_bgr.shape[1] - BLOB_EDGE_MARGIN
            roi_y0 = ROI_Y_MIN
            roi_y1 = ROI_Y_MAX

            grid = build_grid_state(detections, roi_x0, roi_x1, roi_y0, roi_y1)

            # Draw detections + grid
            vis = draw(vis, detections)
            vis = draw_grid(vis, grid, roi_x0, roi_x1, roi_y0, roi_y1)
            cv2.imwrite(os.path.join(out_dir, f"frame{frame_idx:05d}.png"), vis)

            print(f"frame {frame_idx:05d}: {len(detections)} detections")
            for d in detections:
                print(f"  {d['class']:12s} | {d['state']:20s} | "
                      f"bbox={d['bbox']} | z={d['pose']['z']:.3f}m | "
                      f"area={d['area']}")
            print(f"  grid state:")
            for cell_id, info in grid.items():
                print(f"    {cell_id:20s}: {info['state']}")

            all_results.append({
                "frame_idx":  frame_idx,
                "detections": detections,
                "grid":       {k: {ik: iv for ik, iv in v.items()
                                   if ik != "pose"}
                               for k, v in grid.items()},
            })
            processed += 1

    except RuntimeError as e:
        print(f"End of bag: {e}")
    finally:
        pipeline.stop()

    with open(os.path.join(out_dir, "results.json"), "w") as f:
        json.dump(all_results, f, indent=2, default=str)
    print(f"\nDone. {processed} frames -> {out_dir}")


def assign_grid_cell(cx: float, cy: float,
                     roi_x0: int, roi_x1: int,
                     roi_y0: int, roi_y1: int) -> dict:
    """
    Map centroid pixel (cx, cy) to grid cell (row, col) and label.
    Returns dict with row, col, row_label, col_label, cell_id.
    """
    # Clamp to ROI
    cx = max(roi_x0, min(roi_x1, cx))
    cy = max(roi_y0, min(roi_y1, cy))

    col = int((cx - roi_x0) / (roi_x1 - roi_x0) * GRID_COLS)
    row = int((cy - roi_y0) / (roi_y1 - roi_y0) * GRID_ROWS)

    col = min(col, GRID_COLS - 1)
    row = min(row, GRID_ROWS - 1)

    col_label = GRID_COL_LABELS[col]
    row_label = GRID_ROW_LABELS[row]

    return {
        "row":       row,
        "col":       col,
        "row_label": row_label,
        "col_label": col_label,
        "cell_id":   f"{row_label}_{col_label}",
    }


def build_grid_state(detections: list[dict],
                     roi_x0: int, roi_x1: int,
                     roi_y0: int, roi_y1: int) -> dict:
    """
    Build grid state from detections.
    If multiple KFS in same cell, keep highest-area one.
    Returns dict: cell_id -> {state, class, pose, area}
    """
    # Initialize all cells as empty
    grid = {}
    for r in range(GRID_ROWS):
        for c in range(GRID_COLS):
            cell_id = f"{GRID_ROW_LABELS[r]}_{GRID_COL_LABELS[c]}"
            grid[cell_id] = {"state": "empty", "class": None,
                             "pose": None, "area": 0}

    for d in detections:
        cx, cy = d["centroid"]
        cell = assign_grid_cell(cx, cy, roi_x0, roi_x1, roi_y0, roi_y1)
        cell_id = cell["cell_id"]

        # Keep largest blob per cell
        if d["area"] > grid[cell_id]["area"]:
            grid[cell_id] = {
                "state":    d["state"],
                "class":    d["class"],
                "pose":     d["pose"],
                "area":     d["area"],
                "cell":     cell,
                "bbox":     d["bbox"],
                "centroid": d["centroid"],
            }

    return grid


def draw_grid(vis: np.ndarray,
              grid: dict,
              roi_x0: int, roi_x1: int,
              roi_y0: int, roi_y1: int) -> np.ndarray:
    """Draw grid overlay as square cells centered in ROI."""
    roi_w = roi_x1 - roi_x0
    roi_h = roi_y1 - roi_y0

    # Make grid square: side = min(width, height)
    side  = min(roi_w, roi_h)
    cx    = (roi_x0 + roi_x1) // 2
    cy    = (roi_y0 + roi_y1) // 2
    roi_x0 = cx - side // 2
    roi_x1 = cx + side // 2
    roi_y0 = cy - side // 2
    roi_y1 = cy + side // 2

    col_w = side / GRID_COLS
    row_h = side / GRID_ROWS

    state_color = {
        "kfs_present_red":  (0, 0, 220),
        "kfs_present_blue": (220, 80, 0),
        "empty":            (80, 80, 80),
    }

    for r in range(GRID_ROWS):
        for c in range(GRID_COLS):
            cell_id = f"{GRID_ROW_LABELS[r]}_{GRID_COL_LABELS[c]}"
            info    = grid[cell_id]
            state   = info["state"]
            color   = state_color.get(state, (160, 160, 160))

            x0 = int(roi_x0 + c * col_w)
            y0 = int(roi_y0 + r * row_h)
            x1 = int(roi_x0 + (c + 1) * col_w)
            y1 = int(roi_y0 + (r + 1) * row_h)

            # Draw cell border
            cv2.rectangle(vis, (x0, y0), (x1, y1), color, 1)

            # Fill cell lightly if occupied
            if state != "empty":
                overlay = vis.copy()
                cv2.rectangle(overlay, (x0, y0), (x1, y1), color, -1)
                cv2.addWeighted(overlay, 0.15, vis, 0.85, 0, vis)

            # Label
            label = state.replace("kfs_present_", "KFS-").upper()                     if state != "empty" else "empty"
            cv2.putText(vis, cell_id,
                        (x0 + 4, y0 + 14),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.38, color, 1, cv2.LINE_AA)
            cv2.putText(vis, label,
                        (x0 + 4, y0 + 27),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.38, color, 1, cv2.LINE_AA)

            # Draw blob bbox if occupied
            if info.get("bbox"):
                bx1, by1, bx2, by2 = info["bbox"]
                cv2.rectangle(vis, (bx1, by1), (bx2, by2), color, 2)
                bcx = int(info["centroid"][0])
                bcy = int(info["centroid"][1])
                cv2.circle(vis, (bcx, bcy), 5, color, -1)

    return vis


def nms_detections(detections: list[dict], iou_thresh: float = 0.4) -> list[dict]:
    """Remove overlapping detections (highest area wins)."""
    if not detections:
        return []

    # Sort by area descending
    dets = sorted(detections, key=lambda d: d["area"], reverse=True)
    kept = []

    for d in dets:
        x1, y1, x2, y2 = d["bbox"]
        overlap = False
        for k in kept:
            kx1, ky1, kx2, ky2 = k["bbox"]
            ix1 = max(x1, kx1); iy1 = max(y1, ky1)
            ix2 = min(x2, kx2); iy2 = min(y2, ky2)
            iw = max(0, ix2 - ix1); ih = max(0, iy2 - iy1)
            inter = iw * ih
            union = (x2-x1)*(y2-y1) + (kx2-kx1)*(ky2-ky1) - inter
            if union > 0 and inter / union > iou_thresh:
                overlap = True
                break
        if not overlap:
            kept.append(d)

    return kept


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--bag",        required=True)
    parser.add_argument("--out",        default="./color_out")
    parser.add_argument("--max_frames", type=int, default=50)
    parser.add_argument("--step",       type=int, default=5)
    args = parser.parse_args()

    run(args.bag, args.out, args.max_frames, args.step)