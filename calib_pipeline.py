"""
calib_pipeline.py
-----------------
Pipeline using grid_calib.json + YOLO:
  1. Load grid calibration (4 corners -> homography)
  2. Warp frame to top-down square
  3. YOLO detect cubes on warped image
  4. Assign cube to 3x3 cell
  5. Get depth pose from original frame

Run on single image:
    python3 calib_pipeline.py \
        --calib grid_calib.json \
        --model best.pt \
        --image /path/to/frame.png

Run on bag:
    python3 calib_pipeline.py \
        --calib grid_calib.json \
        --model best.pt \
        --bag /path/to/file.bag \
        --out ./calib_out \
        --step 5 --max_frames 50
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
YOLO_CONF  = 0.35
GRID_ROWS  = 3
GRID_COLS  = 3
ROW_LABELS = ["top", "mid", "bottom"]
COL_LABELS = ["left", "center", "right"]
DEPTH_R    = 5
DEPTH_MIN  = 0.2
DEPTH_MAX  = 5.0

COLORS = {
    "red_cube":  (0,   0,   220),
    "blue_cube": (220, 80,  0),
    "empty":     (60,  60,  60),
    "grid":      (0,   220, 220),
}

# ---------------------------------------------------------------------------
# Load calibration
# ---------------------------------------------------------------------------

def load_calib(calib_path: str) -> dict:
    with open(calib_path) as f:
        calib = json.load(f)

    corners = calib["corners"]
    warp_size = calib["warp_size"]

    # src: TL, TR, BL, BR
    src = np.float32([
        corners["top_left"],
        corners["top_right"],
        corners["bottom_left"],
        corners["bottom_right"],
    ])
    dst = np.float32([
        [0,         0],
        [warp_size, 0],
        [0,         warp_size],
        [warp_size, warp_size],
    ])

    H, _    = cv2.findHomography(src, dst)
    H_inv   = np.linalg.inv(H)

    return {
        "H":         H,
        "H_inv":     H_inv,
        "warp_size": warp_size,
        "src_corners": src,
    }

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def cell_label(row: int, col: int) -> str:
    r = ROW_LABELS[row] if row < len(ROW_LABELS) else f"row{row}"
    c = COL_LABELS[col] if col < len(COL_LABELS) else f"col{col}"
    return f"{r}_{c}"


def assign_cell(cx: float, cy: float, warp_size: int) -> tuple:
    col = min(int(cx / warp_size * GRID_COLS), GRID_COLS - 1)
    row = min(int(cy / warp_size * GRID_ROWS), GRID_ROWS - 1)
    return row, col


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
# Draw
# ---------------------------------------------------------------------------

def draw_grid_on_warped(warped: np.ndarray,
                         grid_state: dict,
                         warp_size: int) -> np.ndarray:
    vis      = warped.copy()
    cell_w   = warp_size // GRID_COLS
    cell_h   = warp_size // GRID_ROWS

    for r in range(GRID_ROWS):
        for c in range(GRID_COLS):
            x0, y0 = c * cell_w, r * cell_h
            x1, y1 = x0 + cell_w, y0 + cell_h
            info   = grid_state.get((r, c), {"state": "empty", "class": None})
            state  = info["state"]
            color  = COLORS.get(info.get("class"), COLORS["empty"])

            cv2.rectangle(vis, (x0, y0), (x1, y1), color, 2)

            # Light fill if occupied
            if state != "empty":
                ov = vis.copy()
                cv2.rectangle(ov, (x0, y0), (x1, y1), color, -1)
                cv2.addWeighted(ov, 0.2, vis, 0.8, 0, vis)

            lbl = cell_label(r, c)
            cv2.putText(vis, lbl,   (x0+4, y0+16),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.42, COLORS["grid"], 1)
            cv2.putText(vis, state, (x0+4, y0+30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.36, color, 1)

            if info.get("cx_w") is not None:
                cv2.circle(vis, (int(info["cx_w"]), int(info["cy_w"])),
                           7, color, -1)

    # Grid lines
    for i in range(1, GRID_COLS):
        cv2.line(vis, (i*cell_w, 0), (i*cell_w, warp_size), COLORS["grid"], 1)
    for i in range(1, GRID_ROWS):
        cv2.line(vis, (0, i*cell_h), (warp_size, i*cell_h), COLORS["grid"], 1)

    return vis


def draw_on_original(vis: np.ndarray, calib: dict,
                      detections: list) -> np.ndarray:
    # Draw grid boundary on original
    src = calib["src_corners"].astype(np.int32)
    order = [(0,1),(0,2),(1,3),(2,3)]
    for a, b in order:
        cv2.line(vis, tuple(src[a]), tuple(src[b]), COLORS["grid"], 2)

    for d in detections:
        cx_o, cy_o = int(d["cx_orig"]), int(d["cy_orig"])
        cls        = d["class"]
        color      = COLORS.get(cls, (200,200,200))
        cv2.circle(vis, (cx_o, cy_o), 8, color, -1)
        z_str = f"z={d['pose']['z']:.2f}m" if d["pose"].get("valid") else ""
        cv2.putText(vis,
                    f"{cls} [{d['cell_label']}] {z_str}",
                    (cx_o + 10, cy_o),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA)
    return vis

# ---------------------------------------------------------------------------
# Process one frame
# ---------------------------------------------------------------------------

def process_frame(color_bgr: np.ndarray,
                  depth_frame,
                  depth_intr,
                  calib: dict,
                  model: YOLO) -> tuple:

    warp_size = calib["warp_size"]
    H         = calib["H"]
    H_inv     = calib["H_inv"]

    # Warp to top-down
    warped = cv2.warpPerspective(color_bgr, H, (warp_size, warp_size))

    # YOLO on warped
    results    = model(warped, conf=YOLO_CONF, verbose=False)
    detections = []
    grid_state = {}

    for box in results[0].boxes:
        x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
        conf = float(box.conf[0])
        cls  = model.names[int(box.cls[0])]
        cx_w = (x1 + x2) / 2
        cy_w = (y1 + y2) / 2

        # Map warped centroid -> original frame
        pt = cv2.perspectiveTransform(
            np.array([[[cx_w, cy_w]]], dtype=np.float32), H_inv)[0][0]
        cx_o, cy_o = float(pt[0]), float(pt[1])

        # Depth pose
        pose = get_pose(depth_frame, depth_intr, cx_o, cy_o)

        # Cell assignment
        row, col = assign_cell(cx_w, cy_w, warp_size)
        clbl     = cell_label(row, col)

        det = {
            "class":      cls,
            "conf":       round(conf, 3),
            "bbox_w":     [x1, y1, x2, y2],
            "cx_w":       cx_w,
            "cy_w":       cy_w,
            "cx_orig":    round(cx_o, 1),
            "cy_orig":    round(cy_o, 1),
            "cell":       (row, col),
            "cell_label": clbl,
            "pose":       pose,
        }
        detections.append(det)

        # Keep highest-conf per cell
        existing = grid_state.get((row, col))
        if not existing or conf > existing["conf"]:
            grid_state[(row, col)] = {
                "state":  f"kfs_present_{cls.replace('_cube','')}",
                "class":  cls,
                "conf":   round(conf, 3),
                "pose":   pose,
                "cx_w":   cx_w,
                "cy_w":   cy_w,
            }

    # Draw
    vis_orig   = draw_on_original(color_bgr.copy(), calib, detections)
    vis_warped = draw_grid_on_warped(warped, grid_state, warp_size)

    result = {
        "detections": detections,
        "grid_state": {str(k): v for k, v in grid_state.items()},
    }
    return vis_orig, vis_warped, result

# ---------------------------------------------------------------------------
# Run on single image
# ---------------------------------------------------------------------------

def run_image(image_path: str, calib_path: str,
              model_path: str, out_dir: str):
    os.makedirs(out_dir, exist_ok=True)
    calib     = load_calib(calib_path)
    model     = YOLO(model_path)
    color_bgr = cv2.imread(image_path)

    vis_orig, vis_warped, result = process_frame(
        color_bgr, None, None, calib, model)

    # Side-by-side: original + warped (square)
    h         = color_bgr.shape[0]
    warp_sq   = cv2.resize(vis_warped, (h, h))
    sbs       = np.hstack([vis_orig, warp_sq])

    cv2.imwrite(os.path.join(out_dir, "result.png"),       sbs)
    cv2.imwrite(os.path.join(out_dir, "warped.png"),       vis_warped)
    cv2.imwrite(os.path.join(out_dir, "original.png"),     vis_orig)

    print(f"Detections: {len(result['detections'])}")
    for d in result["detections"]:
        print(f"  {d['class']:12s} conf={d['conf']:.2f}  cell={d['cell_label']}")

    print("\nGrid state:")
    for cell_key, info in result["grid_state"].items():
        print(f"  {cell_key}: {info['state']}  conf={info['conf']:.2f}")

    with open(os.path.join(out_dir, "result.json"), "w") as f:
        json.dump(result, f, indent=2, default=str)
    print(f"\nSaved to {out_dir}/")

# ---------------------------------------------------------------------------
# Run on bag
# ---------------------------------------------------------------------------

def run_bag(bag_path: str, calib_path: str, model_path: str,
            out_dir: str, max_frames: int, step: int):
    os.makedirs(out_dir, exist_ok=True)
    calib    = load_calib(calib_path)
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

            vis_orig, vis_warped, result = process_frame(
                color_bgr, depth_frame, depth_intr, calib, model)

            h       = color_bgr.shape[0]
            warp_sq = cv2.resize(vis_warped, (h, h))
            sbs     = np.hstack([vis_orig, warp_sq])
            cv2.imwrite(os.path.join(out_dir, f"frame{frame_idx:05d}.png"), sbs)

            print(f"frame {frame_idx:05d} | {len(result['detections'])} cubes")
            for d in result["detections"]:
                print(f"  {d['class']:12s} conf={d['conf']:.2f} "
                      f"cell={d['cell_label']} "
                      f"z={d['pose'].get('z','?')}m")

            all_results.append({"frame": frame_idx, **result})
            processed += 1

    except RuntimeError:
        pass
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
    parser.add_argument("--calib",      required=True,  help="grid_calib.json")
    parser.add_argument("--model",      required=True,  help="best.pt")
    parser.add_argument("--image",      default=None,   help="Single image mode")
    parser.add_argument("--bag",        default=None,   help="Bag file mode")
    parser.add_argument("--out",        default="./calib_out")
    parser.add_argument("--max_frames", type=int, default=50)
    parser.add_argument("--step",       type=int, default=5)
    args = parser.parse_args()

    if args.image:
        run_image(args.image, args.calib, args.model, args.out)
    elif args.bag:
        run_bag(args.bag, args.calib, args.model,
                args.out, args.max_frames, args.step)
    else:
        print("Specify --image or --bag")