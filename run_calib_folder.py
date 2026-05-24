import os
import glob
import cv2
import json
import argparse
from ultralytics import YOLO

# ดึงฟังก์ชันมาจากไฟล์ calib_pipeline.py
from calib_pipeline import process_frame

def run_calib_on_folder(img_dir: str, calib_path: str, model_path: str, out_dir: str):
    os.makedirs(out_dir, exist_ok=True)
    
    # 1. โหลดไฟล์ Calibrate และ โมเดล (ทำแค่ครั้งเดียว โค้ดจะได้ทำงานเร็ว)
    with open(calib_path, "r") as f:
        calib = json.load(f)
    model = YOLO(model_path)
    
    # 2. กวาดไฟล์รูปภาพทั้งหมด
    img_paths = sorted(glob.glob(os.path.join(img_dir, "*.png")) + 
                       glob.glob(os.path.join(img_dir, "*.jpg")))
    
    if not img_paths:
        print(f"ไม่พบไฟล์รูปภาพในโฟลเดอร์: {img_dir}")
        return
        
    print(f"กำลังประมวลผลทั้งหมด {len(img_paths)} รูป...")
    
    for path in img_paths:
        color_bgr = cv2.imread(path)
        if color_bgr is None:
            continue
            
        # 3. โยนเข้าฟังก์ชัน (ใส่ None แทนข้อมูล Depth)
        vis_orig, vis_warped, result = process_frame(color_bgr, None, None, calib, model)
        
        # 4. เซฟรูปผลลัพธ์
        filename = os.path.basename(path)
        
        # เซฟภาพมุมมองเดิมที่ตีกรอบแล้ว
        cv2.imwrite(os.path.join(out_dir, f"orig_{filename}"), vis_orig)
        
        # (ออปชันเสริม) เซฟภาพมุมมอง Top-down ที่โดนตัด Warp แล้ว
        cv2.imwrite(os.path.join(out_dir, f"warp_{filename}"), vis_warped)
        
        # แสดงสถานะ
        cubes_count = len(result.get("detections", []))
        print(f"[{filename}] ตรวจพบ Cube: {cubes_count} ชิ้น")
        
    print(f"\nเสร็จสมบูรณ์! ดูผลลัพธ์ได้ที่โฟลเดอร์: {out_dir}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dir",   required=True, help="โฟลเดอร์ที่มีรูปภาพ")
    parser.add_argument("--calib", required=True, help="ไฟล์ grid_calib.json")
    parser.add_argument("--model", required=True, help="ไฟล์โมเดล best.pt")
    parser.add_argument("--out",   default="./calib_folder_out", help="โฟลเดอร์เซฟรูป")
    args = parser.parse_args()

    run_calib_on_folder(args.dir, args.calib, args.model, args.out)