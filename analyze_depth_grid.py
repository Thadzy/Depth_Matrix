"""
analyze_depth_grid.py
---------------------
Analyze depth profile across the grid area to check if
grid structure (frame vs cell interior) is visible in depth.

Run: python3 analyze_depth_grid.py --bag /path/to/file.bag --frame 480
"""

import argparse
import cv2
import numpy as np
import pyrealsense2 as rs
import os

def run(bag_path: str, target_frame: int, out_dir: str):
    os.makedirs(out_dir, exist_ok=True)

    pipeline = rs.pipeline()
    config   = rs.config()
    config.enable_device_from_file(bag_path, repeat_playback=False)
    profile  = pipeline.start(config)
    align    = rs.align(rs.stream.color)

    frame_idx = 0
    try:
        while True:
            frames = pipeline.wait_for_frames(timeout_ms=5000)
            frame_idx += 1
            if frame_idx < target_frame:
                continue

            aligned     = align.process(frames)
            color_frame = aligned.get_color_frame()
            depth_frame = aligned.get_depth_frame()
            if not color_frame or not depth_frame:
                continue

            color_bgr = cv2.cvtColor(
                np.asanyarray(color_frame.get_data()), cv2.COLOR_RGB2BGR)
            depth_img = np.asanyarray(depth_frame.get_data()).astype(float) * 0.001

            h, w = depth_img.shape

            # --- Horizontal depth profile (scan across middle of frame) ---
            scan_rows = [h//4, h//3, h//2, 2*h//3]
            # --- Vertical depth profile (scan down middle of frame) ---
            scan_cols = [w//4, w//3, w//2, 2*w//3]

            vis = color_bgr.copy()

            # Draw scan lines
            for y in scan_rows:
                cv2.line(vis, (0, y), (w, y), (0, 255, 255), 1)
            for x in scan_cols:
                cv2.line(vis, (x, 0), (x, h), (255, 165, 0), 1)

            cv2.imwrite(os.path.join(out_dir, "scan_lines.png"), vis)

            # --- Print depth profile along each scan ---
            print(f"\nFrame {frame_idx} depth profiles:")
            print(f"Image size: {w}x{h}")

            print("\n=== Horizontal scans (depth every 50px) ===")
            for y in scan_rows:
                row = depth_img[y, :]
                vals = [(x, round(row[x], 3)) for x in range(0, w, 50) if row[x] > 0]
                print(f"  y={y:3d}: {vals}")

            print("\n=== Vertical scans (depth every 30px) ===")
            for x in scan_cols:
                col = depth_img[:, x]
                vals = [(y, round(col[y], 3)) for y in range(0, h, 30) if col[y] > 0]
                print(f"  x={x:3d}: {vals}")

            # --- Depth image visualization ---
            # Normalize to 0.5-4m range for visibility
            depth_clip = np.clip(depth_img, 0.5, 4.0)
            depth_norm = ((depth_clip - 0.5) / 3.5 * 255).astype(np.uint8)
            depth_color = cv2.applyColorMap(depth_norm, cv2.COLORMAP_JET)
            # Make zero-depth black
            depth_color[depth_img == 0] = [0, 0, 0]

            cv2.imwrite(os.path.join(out_dir, "depth_map.png"), depth_color)

            # Side by side
            sbs = np.hstack([color_bgr, depth_color])
            cv2.imwrite(os.path.join(out_dir, "sbs.png"), sbs)

            # --- Find depth discontinuities (edges in depth) ---
            depth_u8 = depth_norm.copy()
            edges = cv2.Canny(depth_u8, 20, 60)
            cv2.imwrite(os.path.join(out_dir, "depth_edges.png"), edges)

            print(f"\nSaved to {out_dir}")
            print("Check depth_map.png -- can you see grid structure in depth?")
            break

    except RuntimeError as e:
        print(f"End: {e}")
    finally:
        pipeline.stop()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--bag",   required=True)
    parser.add_argument("--frame", type=int, default=480)
    parser.add_argument("--out",   default="./depth_analysis")
    args = parser.parse_args()
    run(args.bag, args.frame, args.out)