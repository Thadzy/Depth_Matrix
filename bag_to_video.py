import pyrealsense2 as rs
import numpy as np
import cv2
import os
from pathlib import Path

def process_bag_to_video(bag_path, output_dir):
    bag_path = Path(bag_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    video_filename = bag_path.stem + ".mp4"
    video_path = output_dir / video_filename
    
    print(f"[*] Processing: {bag_path.name}")
    
    pipeline = rs.pipeline()
    config = rs.config()
    video_writer = None  # Initialize to avoid UnboundLocalError
    pipeline_started = False
    
    try:
        rs.config.enable_device_from_file(config, str(bag_path), repeat_playback=False)
        profile = pipeline.start(config)
        pipeline_started = True
        
        playback = profile.get_device().as_playback()
        playback.set_real_time(False) # Process as fast as possible
        
        # Align depth to color
        align = rs.align(rs.stream.color)
        
        while True:
            try:
                frames = pipeline.wait_for_frames(timeout_ms=5000)
            except RuntimeError:
                # End of file
                break
                
            aligned_frames = align.process(frames)
            color_frame = aligned_frames.get_color_frame()
            depth_frame = aligned_frames.get_depth_frame()
            
            if not color_frame or not depth_frame:
                continue
                
            color_image = np.asanyarray(color_frame.get_data())
            depth_image = np.asanyarray(depth_frame.get_data())
            
            # Apply colormap to depth
            depth_colormap = cv2.applyColorMap(
                cv2.convertScaleAbs(depth_image, alpha=0.03), 
                cv2.COLORMAP_JET
            )
            
            # Stack horizontally (Side-by-Side)
            canvas = np.hstack((color_image, depth_colormap))
            
            # Initialize VideoWriter on first frame
            if video_writer is None:
                h, w = canvas.shape[:2]
                fourcc = cv2.VideoWriter_fourcc(*'mp4v')
                video_writer = cv2.VideoWriter(str(video_path), fourcc, 30.0, (w, h))
            
            video_writer.write(canvas)
            
        print(f"[OK] Saved: {video_filename}")
        
    except Exception as e:
        print(f"[ERROR] Failed to process {bag_path.name}: {e}")
        if "Bag unindexed" in str(e):
            print(f"      -> Note: This file is unindexed (likely not closed properly).")
    finally:
        if video_writer:
            video_writer.release()
        if pipeline_started:
            pipeline.stop()

if __name__ == "__main__":
    bags = [
        "Clean_Data/realsense_data_20260425_083821.bag",
        "Clean_Data/realsense_data_20260425_114006.bag",
        "Clean_Data/realsense_data_20260425_114017.bag",
        "Clean_Data/realsense_data_20260425_114141.bag",
        "Clean_Data/realsense_data_20260425_114748.bag",
        "Clean_Data/realsense_data_20260425_123548.bag",
        "Clean_Data/realsense_data_20260425_123640.bag",
        "Clean_Data/realsense_data_20260425_123816-002.bag",
        "Clean_Data/realsense_data_20260425_123954.bag",
        "Clean_Data/realsense_data_20260425_124709.bag",
        "Clean_Data/realsense_data_20260425_140216.bag",
        "Clean_Data/realsense_data_20260425_140743.bag"
    ]
    
    OUTPUT_FOLDER = "Clean_Data/Videos"
    
    for b in bags:
        if os.path.exists(b):
            process_bag_to_video(b, OUTPUT_FOLDER)
        else:
            print(f"[SKIP] File not found: {b}")
