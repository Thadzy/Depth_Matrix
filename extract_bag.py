
"""
extract_bag.py
--------------
Extract color + depth frames from a RealSense .bag file as images.

Output structure:
    out_dir/
        color/  frame_00001.png, frame_00002.png, ...
        depth/  frame_00001.png, frame_00002.png, ...  (colorized)
        depth_raw/  frame_00001.npy, ...               (raw uint16, optional)
        sbs/    frame_00001.png, ...                   (side-by-side)

Run:
    python3 extract_bag.py --bag /path/to/file.bag --out ./extracted
    python3 extract_bag.py --bag /path/to/file.bag --out ./extracted --step 1 --save_raw
"""

import argparse
import os
import cv2
import numpy as np
import pyrealsense2 as rs


def extract(bag_path: str, out_dir: str, step: int,
            save_raw: bool, save_sbs: bool, max_frames: int):

    # Create output dirs
    dirs = ["color", "depth"]
    if save_raw: dirs.append("depth_raw")
    if save_sbs: dirs.append("sbs")
    for d in dirs:
        os.makedirs(os.path.join(out_dir, d), exist_ok=True)

    # Setup pipeline
    pipeline = rs.pipeline()
    config   = rs.config()
    config.enable_device_from_file(bag_path, repeat_playback=False)
    profile  = pipeline.start(config)
    align    = rs.align(rs.stream.color)

    # Print stream info
    color_intr = (profile.get_stream(rs.stream.color)
                         .as_video_stream_profile().get_intrinsics())
    depth_intr = (profile.get_stream(rs.stream.depth)
                         .as_video_stream_profile().get_intrinsics())
    print(f"Color: {color_intr.width}x{color_intr.height}")
    print(f"Depth: {depth_intr.width}x{depth_intr.height}")
    print(f"Extracting every {step} frame(s), max={max_frames}...")

    colorizer = rs.colorizer()
    colorizer.set_option(rs.option.color_scheme, 9)  # Hue colormap

    frame_idx = 0
    saved     = 0

    try:
        while True:
            if max_frames > 0 and saved >= max_frames:
                break

            frames = pipeline.wait_for_frames(timeout_ms=5000)
            frame_idx += 1

            if frame_idx % step != 0:
                continue

            aligned     = align.process(frames)
            color_frame = aligned.get_color_frame()
            depth_frame = aligned.get_depth_frame()

            if not color_frame or not depth_frame:
                continue

            fname = f"frame_{frame_idx:05d}"

            # Color (RGB -> BGR for OpenCV)
            color_img = np.asanyarray(color_frame.get_data())
            color_bgr = cv2.cvtColor(color_img, cv2.COLOR_RGB2BGR)
            cv2.imwrite(os.path.join(out_dir, "color", f"{fname}.png"), color_bgr)

            # Depth colorized
            depth_color = np.asanyarray(colorizer.colorize(depth_frame).get_data())
            cv2.imwrite(os.path.join(out_dir, "depth", f"{fname}.png"), depth_color)

            # Raw depth (uint16, mm)
            if save_raw:
                depth_raw = np.asanyarray(depth_frame.get_data())
                np.save(os.path.join(out_dir, "depth_raw", f"{fname}.npy"), depth_raw)

            # Side-by-side
            if save_sbs:
                depth_resized = cv2.resize(depth_color,
                                           (color_bgr.shape[1], color_bgr.shape[0]))
                sbs = np.hstack([color_bgr, depth_resized])
                cv2.imwrite(os.path.join(out_dir, "sbs", f"{fname}.png"), sbs)

            saved += 1
            if saved % 10 == 0:
                print(f"  saved {saved} frames (bag frame {frame_idx})")

    except RuntimeError:
        pass  # end of bag
    finally:
        pipeline.stop()

    print(f"\nDone. {saved} frames saved to: {out_dir}")
    print(f"  color/      -> {saved} PNG")
    print(f"  depth/      -> {saved} PNG (colorized)")
    if save_raw:
        print(f"  depth_raw/  -> {saved} NPY (uint16 mm)")
    if save_sbs:
        print(f"  sbs/        -> {saved} PNG (side-by-side)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--bag",        required=True,       help="Path to .bag file")
    parser.add_argument("--out",        default="./extracted", help="Output directory")
    parser.add_argument("--step",       type=int, default=1,  help="Save every N frames (1=all)")
    parser.add_argument("--max_frames", type=int, default=0,  help="Max frames to save (0=all)")
    parser.add_argument("--save_raw",   action="store_true",  help="Also save raw depth as .npy")
    parser.add_argument("--save_sbs",   action="store_true",  help="Also save side-by-side images")
    args = parser.parse_args()

    extract(args.bag, args.out, args.step,
            args.save_raw, args.save_sbs, args.max_frames)