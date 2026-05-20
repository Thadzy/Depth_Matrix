"""
auto_block_detector.py
----------------------
Automatically detect forest blocks and classify KFS using depth segmentation.
No manual ROI picking required.

Strategy:
1. Segment depth into distinct planes using histogram clustering
2. Find candidate block surfaces (elevated above floor, correct size)
3. Classify KFS color per candidate region
4. Deproject centroid to 3D pose

Run:
    python3 auto_block_detector.py \
        --bag /path/to/file.bag \
        --out ./auto_out \
        --max_frames 10
"""

import argparse
import json
import os
import cv2
import numpy as np
import pyrealsense2 as rs

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

# Depth range to search for blocks (meters)
DEPTH_MIN = 0.4
DEPTH_MAX = 4.0

# Vertical ROI in image -- ignore floor and ceiling
# Tune based on where blocks appear in your frame
ROI_Y_MIN = 130   # ignore above this row
ROI_Y_MAX = 320   # ignore below this row (floor)

# Blob filters
BLOB_AREA_MIN = 800    # min px area
BLOB_AREA_MAX = 12000  # max px area -- rejects wall panels
BLOB_ASPECT_MAX = 1.6  # max h/w -- rejects people
BLOB_ASPECT_MIN = 0.4  # min h/w -- rejects floor bands
BLOB_MAX_DIM = 160     # max width or height in px -- rejects large panels
BLOB_EDGE_MARGIN = 30  # ignore blobs touching frame edge within this margin
DEPTH_VALID_MAX = 5.0  # reject depth > 5m (reflections/invalid)

# KFS color ranges (venue-calibrated, dark indoor lighting)
KFS_COLOR_RANGES = {
    "kfs_red": [
        ([155, 60, 20], [180, 255, 180]),
        ([0,   60, 20], [12,  255, 180]),
    ],
    "kfs_blue": [
        ([95, 60, 20], [130, 255, 180]),
    ],
    "forest": [
        ([30, 25, 10], [90, 220, 140]),
    ],
}

THRESHOLD_SCORE = 0.04


# ---------------------------------------------------------------------------
# Core functions
# ---------------------------------------------------------------------------

def get_depth_layers(depth_img: np.ndarray, n_bins: int = 60) -> list[float]:
    """
    Find distinct depth layers using histogram peak detection.
    Returns list of depth values (meters) at histogram peaks.
    """
    valid = depth_img[(depth_img > 0)].astype(float) * 0.001
    valid = valid[(valid >= DEPTH_MIN) & (valid <= DEPTH_MAX)]
    if len(valid) < 100:
        return []

    hist, edges = np.histogram(valid, bins=n_bins, range=(DEPTH_MIN, DEPTH_MAX))
    bin_centers = (edges[:-1] + edges[1:]) / 2

    # Simple local maxima
    peaks = []
    for i in range(1, len(hist) - 1):
        if hist[i] > hist[i-1] and hist[i] > hist[i+1] and hist[i] > hist.max() * 0.05:
            peaks.append(float(bin_centers[i]))

    return peaks


def depth_band_mask(depth_img: np.ndarray, center_m: float, band_m: float = 0.15) -> np.ndarray:
    """Create binary mask for pixels within [center-band, center+band] meters."""
    d = depth_img.astype(float) * 0.001
    mask = ((d >= center_m - band_m) & (d <= center_m + band_m)).astype(np.uint8) * 255
    return mask


def find_blob_regions(mask: np.ndarray) -> list[dict]:
    """
    Find connected components in mask within ROI_Y_MIN..ROI_Y_MAX.
    Filters by area and aspect ratio to reject people/walls/floor.
    """
    # Apply vertical ROI -- zero out rows outside block zone
    roi_mask = mask.copy()
    roi_mask[:ROI_Y_MIN, :] = 0
    roi_mask[ROI_Y_MAX:, :] = 0

    # Morphological cleanup
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    clean = cv2.morphologyEx(roi_mask, cv2.MORPH_CLOSE, kernel)
    clean = cv2.morphologyEx(clean, cv2.MORPH_OPEN, kernel)

    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(clean)

    regions = []
    for i in range(1, num_labels):
        area = stats[i, cv2.CC_STAT_AREA]
        if not (BLOB_AREA_MIN <= area <= BLOB_AREA_MAX):
            continue

        x = stats[i, cv2.CC_STAT_LEFT]
        y = stats[i, cv2.CC_STAT_TOP]
        w = stats[i, cv2.CC_STAT_WIDTH]
        h = stats[i, cv2.CC_STAT_HEIGHT]
        cx, cy = centroids[i]

        # Aspect ratio filter
        aspect = h / max(w, 1)
        if not (BLOB_ASPECT_MIN <= aspect <= BLOB_ASPECT_MAX):
            continue

        # Max dimension filter -- rejects large wall panels
        if w > BLOB_MAX_DIM or h > BLOB_MAX_DIM:
            continue

        # Edge margin filter -- rejects blobs touching frame border
        img_h, img_w = mask.shape[:2]
        if x < BLOB_EDGE_MARGIN or y < BLOB_EDGE_MARGIN:
            continue
        if (x + w) > (img_w - BLOB_EDGE_MARGIN):
            continue
        if (y + h) > (img_h - BLOB_EDGE_MARGIN):
            continue

        regions.append({
            "bbox": [int(x), int(y), int(x+w), int(y+h)],
            "centroid": [float(cx), float(cy)],
            "area": int(area),
            "aspect": round(aspect, 2),
            "component_id": i,
        })

    return regions


def classify_region(color_bgr: np.ndarray, bbox: list) -> tuple[str, float]:
    """
    Classify color of a bounding box region.
    Returns (class_name, score).
    """
    x1, y1, x2, y2 = bbox
    roi = color_bgr[y1:y2, x1:x2]
    if roi.size == 0:
        return "unknown", 0.0

    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    total = roi.shape[0] * roi.shape[1] * 255

    scores = {}
    for name, ranges in KFS_COLOR_RANGES.items():
        mask = np.zeros(hsv.shape[:2], dtype=np.uint8)
        for lo, hi in ranges:
            mask |= cv2.inRange(hsv,
                                np.array(lo, dtype=np.uint8),
                                np.array(hi, dtype=np.uint8))
        scores[name] = float(mask.sum()) / total

    best = max(scores, key=scores.get)
    best_score = scores[best]

    if best_score < THRESHOLD_SCORE:
        return "unknown", best_score
    return best, best_score


def color_to_state(color_name: str) -> str:
    return {
        "kfs_red":  "kfs_present_red",
        "kfs_blue": "kfs_present_blue",
        "forest":   "empty",
        "unknown":  "unknown",
    }.get(color_name, "unknown")


def get_3d_pose(depth_frame, intrinsics, cx: float, cy: float) -> dict:
    """Deproject centroid pixel to 3D (camera frame)."""
    ix, iy = int(round(cx)), int(round(cy))
    depths = []
    for dy in range(-5, 6):
        for dx in range(-5, 6):
            nx, ny = ix + dx, iy + dy
            if 0 <= nx < intrinsics.width and 0 <= ny < intrinsics.height:
                d = depth_frame.get_distance(nx, ny)
                if d > 0.05:
                    depths.append(d)

    if not depths:
        return {"x": None, "y": None, "z": None, "valid": False}

    depth_m = float(np.median(depths))
    point = rs.rs2_deproject_pixel_to_point(intrinsics, [cx, cy], depth_m)
    return {
        "x": round(point[0], 4),
        "y": round(point[1], 4),
        "z": round(point[2], 4),
        "valid": True,
    }


def draw_results(vis: np.ndarray, regions: list[dict]) -> np.ndarray:
    color_map = {
        "kfs_present_red":  (0, 0, 220),
        "kfs_present_blue": (220, 100, 0),
        "empty":            (0, 200, 0),
        "unknown":          (128, 128, 128),
    }
    # Draw ROI band
    h, w = vis.shape[:2]
    cv2.line(vis, (0, ROI_Y_MIN), (w, ROI_Y_MIN), (0, 255, 255), 1)
    cv2.line(vis, (0, ROI_Y_MAX), (w, ROI_Y_MAX), (0, 255, 255), 1)

    for r in regions:
        x1, y1, x2, y2 = r["bbox"]
        state = r.get("state", "unknown")
        pose = r.get("pose", {})
        c = color_map.get(state, (200, 200, 200))

        cv2.rectangle(vis, (x1, y1), (x2, y2), c, 2)
        cx, cy = int(r["centroid"][0]), int(r["centroid"][1])
        cv2.circle(vis, (cx, cy), 5, c, -1)

        z_str = f"z={pose['z']:.2f}m" if pose.get("valid") else "z=?"
        lines = [state, f"a={r['area']} ar={r.get('aspect','?')}", z_str]
        for i, line in enumerate(lines):
            cv2.putText(vis, line, (x1, y1 - 4 + i * 13),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.38, c, 1, cv2.LINE_AA)
    return vis


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def run(bag_path: str, out_dir: str, max_frames: int, step: int = 10):
    os.makedirs(out_dir, exist_ok=True)

    pipeline = rs.pipeline()
    config = rs.config()
    config.enable_device_from_file(bag_path, repeat_playback=False)

    profile = pipeline.start(config)
    align = rs.align(rs.stream.color)

    depth_intr = profile.get_stream(rs.stream.depth) \
                        .as_video_stream_profile().get_intrinsics()

    all_results = []
    frame_idx = 0
    processed = 0

    try:
        while processed < max_frames:
            frames = pipeline.wait_for_frames(timeout_ms=5000)
            frame_idx += 1

            if frame_idx % step != 0:
                continue

            aligned = align.process(frames)
            color_frame = aligned.get_color_frame()
            depth_frame = aligned.get_depth_frame()
            if not color_frame or not depth_frame:
                continue

            color_bgr = cv2.cvtColor(
                np.asanyarray(color_frame.get_data()), cv2.COLOR_RGB2BGR)
            depth_img = np.asanyarray(depth_frame.get_data())

            vis = color_bgr.copy()

            # Step 1: find depth layers
            layers = get_depth_layers(depth_img)

            frame_regions = []
            layer_debug = []

            for layer_z in layers:
                # Step 2: mask pixels at this depth layer
                band = depth_band_mask(depth_img, layer_z, band_m=0.12)

                # Step 3: find blobs
                regions = find_blob_regions(band)

                for r in regions:
                    # Step 4: classify color
                    color_name, score = classify_region(color_bgr, r["bbox"])
                    r["state"] = color_to_state(color_name)
                    r["color_detected"] = color_name
                    r["color_score"] = round(score, 4)
                    r["depth_layer_m"] = round(layer_z, 3)

                    # Step 5: 3D pose
                    cx, cy = r["centroid"]
                    r["pose"] = get_3d_pose(depth_frame, depth_intr, cx, cy)

                    # Reject invalid depth readings (reflections, no data)
                    z = r["pose"].get("z")
                    if z is None or z <= 0 or z > DEPTH_VALID_MAX:
                        continue

                    frame_regions.append(r)

                layer_debug.append({
                    "z": round(layer_z, 3),
                    "blobs_found": len(regions),
                })

            # Draw
            vis = draw_results(vis, frame_regions)

            # Draw depth layer info
            for i, ld in enumerate(layer_debug):
                cv2.putText(vis, f"layer z={ld['z']}m blobs={ld['blobs_found']}",
                            (5, 15 + i * 14),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 255), 1)

            cv2.imwrite(os.path.join(out_dir, f"frame{frame_idx:05d}_auto.png"), vis)

            result = {
                "frame_idx": frame_idx,
                "depth_layers": layer_debug,
                "regions": frame_regions,
            }
            all_results.append(result)

            print(f"frame {frame_idx:05d}: layers={[l['z'] for l in layer_debug]} "
                  f"total_regions={len(frame_regions)}")
            for r in frame_regions:
                print(f"  bbox={r['bbox']} state={r['state']} "
                      f"score={r['color_score']:.3f} z={r['pose'].get('z')}m")

            processed += 1

    except RuntimeError as e:
        print(f"End of bag or error: {e}")
    finally:
        pipeline.stop()

    summary_path = os.path.join(out_dir, "auto_summary.json")
    with open(summary_path, "w") as f:
        json.dump(all_results, f, indent=2, default=str)

    print(f"\nDone. {processed} frames -> {out_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--bag", required=True)
    parser.add_argument("--out", default="./auto_out")
    parser.add_argument("--max_frames", type=int, default=10)
    parser.add_argument("--step", type=int, default=10, help="Process every N frames")
    args = parser.parse_args()

    run(args.bag, args.out, args.max_frames, args.step)