"""
inspect_bag.py
--------------
Extract color + depth frames from a .bag file and save sample images.
Run: python3 inspect_bag.py --bag /path/to/file.bag --out ./bag_frames
"""

import argparse
import os
import cv2
import numpy as np
import pyrealsense2 as rs

def inspect_bag(bag_path: str, out_dir: str, max_frames: int = 20, step: int = 30):
    os.makedirs(out_dir, exist_ok=True)

    pipeline = rs.pipeline()
    config = rs.config()
    config.enable_device_from_file(bag_path, repeat_playback=False)

    profile = pipeline.start(config)

    # Get device and stream info
    device = profile.get_device()
    print(f"Device:     {device.get_info(rs.camera_info.name)}")

    color_stream = profile.get_stream(rs.stream.color).as_video_stream_profile()
    depth_stream = profile.get_stream(rs.stream.depth).as_video_stream_profile()

    color_intr = color_stream.get_intrinsics()
    depth_intr = depth_stream.get_intrinsics()

    print(f"\nColor stream: {color_intr.width}x{color_intr.height}")
    print(f"  fx={color_intr.fx:.2f}  fy={color_intr.fy:.2f}")
    print(f"  ppx={color_intr.ppx:.2f}  ppy={color_intr.ppy:.2f}")

    print(f"\nDepth stream: {depth_intr.width}x{depth_intr.height}")
    print(f"  fx={depth_intr.fx:.2f}  fy={depth_intr.fy:.2f}")
    print(f"  ppx={depth_intr.ppx:.2f}  ppy={depth_intr.ppy:.2f}")

    # Align depth to color
    align = rs.align(rs.stream.color)
    colorizer = rs.colorizer()
    colorizer.set_option(rs.option.color_scheme, 9)  # hue colormap

    frame_idx = 0
    saved = 0

    print(f"\nExtracting frames (step={step}, max={max_frames})...")

    try:
        while saved < max_frames:
            frames = pipeline.wait_for_frames(timeout_ms=5000)
            frame_idx += 1

            if frame_idx % step != 0:
                continue

            aligned = align.process(frames)
            color_frame = aligned.get_color_frame()
            depth_frame = aligned.get_depth_frame()

            if not color_frame or not depth_frame:
                continue

            color_img = np.asanyarray(color_frame.get_data())
            depth_img = np.asanyarray(depth_frame.get_data())
            depth_color = np.asanyarray(colorizer.colorize(depth_frame).get_data())

            color_bgr = cv2.cvtColor(color_img, cv2.COLOR_RGB2BGR)

            # Depth stats for this frame
            valid = depth_img[depth_img > 0]
            if len(valid) > 0:
                d_min = valid.min() * 0.001
                d_max = valid.max() * 0.001
                d_mean = valid.mean() * 0.001
            else:
                d_min = d_max = d_mean = 0.0

            label = f"frame_{frame_idx:05d}"
            print(f"  {label}  depth: min={d_min:.2f}m  mean={d_mean:.2f}m  max={d_max:.2f}m")

            # Save color
            cv2.imwrite(os.path.join(out_dir, f"{label}_color.png"), color_bgr)

            # Save depth colormap
            cv2.imwrite(os.path.join(out_dir, f"{label}_depth.png"), depth_color)

            # Save side-by-side
            h = color_bgr.shape[0]
            depth_resized = cv2.resize(depth_color, (color_bgr.shape[1], h))
            side_by_side = np.hstack([color_bgr, depth_resized])

            cv2.putText(side_by_side, f"{label}  depth mean={d_mean:.2f}m",
                        (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
            cv2.imwrite(os.path.join(out_dir, f"{label}_sbs.png"), side_by_side)

            saved += 1

    except RuntimeError as e:
        print(f"End of bag or error: {e}")
    finally:
        pipeline.stop()

    print(f"\nDone. Saved {saved} frames to: {out_dir}")
    print("Review the _sbs.png files to assess camera angle and coverage.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--bag", required=True, help="Path to .bag file")
    parser.add_argument("--out", default="./bag_frames", help="Output directory")
    parser.add_argument("--max_frames", type=int, default=20, help="Max frames to save")
    parser.add_argument("--step", type=int, default=30, help="Save every N frames")
    args = parser.parse_args()

    inspect_bag(args.bag, args.out, args.max_frames, args.step)