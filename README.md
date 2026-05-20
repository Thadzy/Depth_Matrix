# Depth Matrix - ABU Robocon 2026

ระบบประมวลผลภาพจากกล้อง RealSense เพื่อตรวจจับ Grid และวัตถุ (Blocks) สำหรับการแข่งขัน ABU Robocon 2026 โดยใช้ข้อมูล Depth เป็นหลักในการแบ่งช่อง Grid (3x3)

## Features
- **Data Extraction**: สกัดเฟรม Color และ Depth จากไฟล์ `.bag` เป็นรูปภาพ
- **Grid Detection**: ตรวจจับโครงสร้าง Grid 3x3 โดยใช้ความต่างของระยะลึก (Depth Discontinuity)
- **Manual Calibration**: เครื่องมือเลือกมุม Grid 4 มุมเพื่อสร้าง Homography สำหรับ Top-down view
- **Block Detection**: ตรวจจับวัตถุภายในช่อง Grid

## Project Structure
- `extract_bag.py`: ใช้สกัดไฟล์ `.bag` ออกมาเป็นรูปภาพ
- `calibrate_grid.py`: เครื่องมือ Manual Calibration สำหรับกำหนด ROI ของ Grid
- `depth_grid_detector.py`: ระบบตรวจจับ Grid อัตโนมัติจากข้อมูล Depth
- `auto_block_detector.py`: ระบบตรวจจับบล็อกใน Grid
- `calib_pipeline.py` / `forest_pipeline.py`: Pipeline สำหรับรันกระบวนการทั้งหมด

## Requirements
- Python 3.10+
- pyrealsense2
- opencv-python
- numpy
- ultralytics (YOLOv8)

## Getting Started

### 1. Extract Data
สกัดข้อมูลจากไฟล์ RealSense Bag:
```bash
python3 extract_bag.py --bag /path/to/data.bag --out ./extracted
```

### 2. Calibrate Grid
เลือกมุมทั้ง 4 ของ Grid (Top-Left, Top-Right, Bottom-Left, Bottom-Right):
```bash
python3 calibrate_grid.py --image extracted/color/frame_00001.png
```
ไฟล์ `grid_calib.json` จะถูกสร้างขึ้น

### 3. Run Grid Detector
ตรวจจับ Grid โดยใช้ความลึก:
```bash
python3 depth_grid_detector.py --bag /path/to/data.bag --out ./depth_grid_out
```

## Note
- ข้อมูล Grid Frame มักจะอยู่ในช่วง Depth 1.5 - 3.5 เมตร
- ช่องว่างภายใน Grid มักจะเป็นค่า 0 (invalid) หรือระยะไกล (> 5 เมตร)
