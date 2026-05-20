"""
forest_detector.py
------------------
Detect KFS presence and color on visible forest blocks using:
  - RealSense D455 color + aligned depth
  - Block ROI defined by picked corners (block_corners.json)
  - Color classification using HSV thresholds (no training needed)
  - Depth-based 3D pose via rs2_deproject_pixel_to_point

Output per block:
  - state: "empty" | "kfs_r1_red" | "kfs_r1_blue" | "kfs_r2_real" | "kfs_r2_fake" | "unknown"
  - pose:  {x, y, z} in meters (camera frame)

Run: python3 forest_detector.py --bag /path/to/file.bag --corners block_corners.json
"""

import argparse
import json
import os
import cv2
import numpy as np
import pyrealsense2 as rs


# ---------------------------------------------------------------------------
# Color definitions from rulebook + KFS box colors
# Each entry: (name, lower_hsv, upper_hsv)
# ---------------------------------------------------------------------------
COLOR_RANGES = {
    # Each entry is a list of (lower_hsv, upper_hsv) -- supports multiple ranges per class

    # Forest block surface (empty slot)
    # Calibrated from rulebook RGB: (41,82,16), (42,113,56), (152,166,80)
    "forest": [
        ([30, 30, 15], [90, 200, 120]),
    ],

    # KFS Red -- venue-calibrated (dark indoor lighting)
    # HSV H wraps: main cluster at H=155-180, secondary at H=0-12
    "kfs_red": [
        ([155, 80, 25], [180, 255, 160]),
        ([0,   80, 25], [12,  255, 160]),
    ],

    # KFS Blue -- venue-calibrated
    # HSV H=95-125, dark venue V=25-160
    "kfs_blue": [
        ([95, 80, 25], [125, 255, 160]),
    ],
}

KFS_COLOR_TO_STATE = {
    "kfs_red":  "kfs_present_red",
    "kfs_blue": "kfs_present_blue",
}

FOREST_COLORS = {"forest"}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def load_corners(json_path: str) -> dict:
    with open(json_path) as f:
        data = json.load(f)
    # Convert corners to numpy arrays
    result = {}
    for label, info in data.items():
        pts = np.array(info["corners_px"], dtype=np.float32)
        result[label] = {
            "corners": pts,
            "centroid": np.array(info["centroid_px"], dtype=np.float32),
            "bbox": info["bbox_px"],  # [x_min, y_min, x_max, y_max]
        }
    return result


def warp_block_to_square(img: np.ndarray, corners: np.ndarray, size: int = 128) -> np.ndarray:
    """Perspective warp the quadrilateral block region to a square patch."""
    dst = np.array([
        [0, 0],
        [size - 1, 0],
        [size - 1, size - 1],
        [0, size - 1],
    ], dtype=np.float32)
    M = cv2.getPerspectiveTransform(corners, dst)
    warped = cv2.warpPerspective(img, M, (size, size))
    return warped


def classify_patch(patch_bgr: np.ndarray) -> str:
    """
    Classify a warped block patch by dominant HSV color.
    Returns one of the keys in COLOR_RANGES or 'unknown'.
    """
    hsv = cv2.cvtColor(patch_bgr, cv2.COLOR_BGR2HSV)

    # Sample center 60% of the patch to avoid edge artifacts
    h, w = hsv.shape[:2]
    margin_y = int(h * 0.2)
    margin_x = int(w * 0.2)
    center = hsv[margin_y:h - margin_y, margin_x:w - margin_x]

    scores = {}
    total_px = center.shape[0] * center.shape[1] * 255
    for color_name, range_list in COLOR_RANGES.items():
        combined_mask = np.zeros(center.shape[:2], dtype=np.uint8)
        for (lo, hi) in range_list:
            combined_mask |= cv2.inRange(center,
                                         np.array(lo, dtype=np.uint8),
                                         np.array(hi, dtype=np.uint8))
        scores[color_name] = float(combined_mask.sum()) / total_px

    best = max(scores, key=scores.get)
    best_score = scores[best]

    # Debug: uncomment to see scores
    # print(f"  scores: { {k: f'{v:.3f}' for k, v in scores.items()} }")

    if best_score < 0.05:
        return "unknown"
    return best


def color_name_to_state(color_name: str) -> str:
    if color_name in FOREST_COLORS:
        return "empty"
    if color_name in KFS_COLOR_TO_STATE:
        return KFS_COLOR_TO_STATE[color_name]
    return "unknown"


def get_3d_pose(depth_frame, intrinsics, cx: float, cy: float) -> dict:
    """Deproject image centroid to 3D point in camera frame."""
    ix, iy = int(round(cx)), int(round(cy))

    # Sample a small neighborhood and take median to reduce noise
    region_size = 5
    depths = []
    for dy in range(-region_size, region_size + 1):
        for dx in range(-region_size, region_size + 1):
            nx, ny = ix + dx, iy + dy
            if 0 <= nx < intrinsics.width and 0 <= ny < intrinsics.height:
                d = depth_frame.get_distance(nx, ny)
                if d > 0.1:
                    depths.append(d)

    if not depths:
        return {"x": None, "y": None, "z": None, "valid": False}

    depth_m = float(np.median(depths))
    point = rs.rs2_deproject_pixel_to_point(intrinsics, [cx, cy], depth_m)

    return {
        "x": round(point[0], 4),
        "y": round(point[1], 4),
        "z": round(point[2], 4),
        "valid": True
    }


def draw_result(img: np.ndarray, block_label: str, info: dict, result: dict) -> np.ndarray:
    corners = info["corners"].astype(np.int32)
    state = result["state"]
    pose = result["pose"]

    # Color code by state
    color_map = {
        "empty":            (0, 200, 0),
        "kfs_present_red":  (0, 0, 255),
        "kfs_present_blue": (255, 100, 0),
        "unknown":          (128, 128, 128),
    }
    draw_color = color_map.get(state, (200, 200, 200))

    cv2.polylines(img, [corners], True, draw_color, 2)

    cx, cy = info["centroid"].astype(int)
    cv2.circle(img, (cx, cy), 4, draw_color, -1)

    label_lines = [
        block_label,
        state,
    ]
    if pose["valid"]:
        label_lines.append(f"z={pose['z']:.2f}m")

    for i, line in enumerate(label_lines):
        cv2.putText(img, line,
                    (corners[0][0], corners[0][1] - 5 + i * 16),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, draw_color, 1, cv2.LINE_AA)

    return img


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------

def run(bag_path: str, corners_path: str, out_dir: str, max_frames: int):
    os.makedirs(out_dir, exist_ok=True)

    block_info = load_corners(corners_path)
    print(f"Loaded {len(block_info)} blocks: {list(block_info.keys())}")

    pipeline = rs.pipeline()
    config = rs.config()
    config.enable_device_from_file(bag_path, repeat_playback=False)

    profile = pipeline.start(config)
    align = rs.align(rs.stream.color)

    depth_stream = profile.get_stream(rs.stream.depth).as_video_stream_profile()
    depth_intrinsics = depth_stream.get_intrinsics()

    all_results = []
    frame_idx = 0
    processed = 0

    try:
        while processed < max_frames:
            frames = pipeline.wait_for_frames(timeout_ms=5000)
            frame_idx += 1

            # Process every 10th frame
            if frame_idx % 10 != 0:
                continue

            aligned = align.process(frames)
            color_frame = aligned.get_color_frame()
            depth_frame = aligned.get_depth_frame()

            if not color_frame or not depth_frame:
                continue

            color_img = np.asanyarray(color_frame.get_data())
            color_bgr = cv2.cvtColor(color_img, cv2.COLOR_RGB2BGR)
            vis_img = color_bgr.copy()

            frame_results = {
                "frame_idx": frame_idx,
                "blocks": {}
            }

            for block_label, info in block_info.items():
                # Warp block region to square
                patch = warp_block_to_square(color_bgr, info["corners"])

                # Classify color
                color_name = classify_patch(patch)
                state = color_name_to_state(color_name)

                # Get 3D pose from depth at centroid
                cx, cy = info["centroid"]
                pose = get_3d_pose(depth_frame, depth_intrinsics, cx, cy)

                block_result = {
                    "state": state,
                    "color_detected": color_name,
                    "pose": pose
                }
                frame_results["blocks"][block_label] = block_result

                # Draw on visualization
                vis_img = draw_result(vis_img, block_label, info, block_result)

                print(f"  frame {frame_idx:05d} | {block_label}: {state} | "
                      f"pose z={pose.get('z')} m")

                # Save patch for debugging
                patch_path = os.path.join(out_dir, f"frame{frame_idx:05d}_{block_label}_patch.png")
                cv2.imwrite(patch_path, patch)

            # Save visualization
            vis_path = os.path.join(out_dir, f"frame{frame_idx:05d}_result.png")
            cv2.imwrite(vis_path, vis_img)

            all_results.append(frame_results)
            processed += 1

    except RuntimeError as e:
        print(f"End of bag or error: {e}")
    finally:
        pipeline.stop()

    # Save JSON summary
    summary_path = os.path.join(out_dir, "detection_summary.json")
    with open(summary_path, "w") as f:
        json.dump(all_results, f, indent=2)

    print(f"\nDone. Results saved to: {out_dir}")
    print(f"JSON summary: {summary_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--bag", required=True)
    parser.add_argument("--corners", required=True, help="block_corners.json from pick_blocks.py")
    parser.add_argument("--out", default="./detection_out")
    parser.add_argument("--max_frames", type=int, default=10)
    args = parser.parse_args()

    run(args.bag, args.corners, args.out, args.max_frames)