import os
import glob
import cv2
import argparse
from ultralytics import YOLO

# ดึงฟังก์ชันมาจากไฟล์ forest_pipeline.py ของคุณ
from forest_pipeline import process_frame

def run_images_in_folder(img_dir: str, model_path: str, out_dir: str):
    os.makedirs(out_dir, exist_ok=True)
    model = YOLO(model_path)
    
    # ดึงรายชื่อไฟล์ .png และ .jpg ทั้งหมดในโฟลเดอร์ คัดเรียงตามชื่อ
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
        
        # ส่งภาพไปประมวลผล (ใส่ None แทนข้อมูล Depth)
        vis, result = process_frame(color_bgr, None, None, model)
        
        # เซฟภาพผลลัพธ์
        filename = os.path.basename(path)
        out_path = os.path.join(out_dir, filename)
        cv2.imwrite(out_path, vis)
        
        # ปริ้นท์สถานะ
        grid_status = "OK" if result["grid_valid"] else "FAIL"
        print(f"[{filename}] Grid: {grid_status} | เจอ Cube: {len(result['detections'])} ชิ้น")

    print(f"\nเสร็จสิ้น! บันทึกภาพทั้งหมดไว้ที่โฟลเดอร์: {out_dir}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dir",   required=True, help="โฟลเดอร์ที่มีรูปภาพ")
    parser.add_argument("--model", required=True, help="ไฟล์โมเดล best.pt")
    parser.add_argument("--out",   default="./folder_out", help="โฟลเดอร์เซฟผลลัพธ์")
    args = parser.parse_args()

    run_images_in_folder(args.dir, args.model, args.out)