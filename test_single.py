import cv2
import json
import numpy as np
from ultralytics import YOLO

def main():
    # 1. กำหนดไฟล์ที่จะใช้
    calib_file = "grid_calib.json"
    model_file = "/Users/thadzy/Documents/01_Projects/FIBOX/ABU_2026/Depth_Matrix/Cube-Detection/best.pt"
    image_file = "/Users/thadzy/Documents/01_Projects/FIBOX/ABU_2026/Depth_Matrix/extracted/color/frame_00215.png"
    
    # 2. โหลดไฟล์ Calibrate
    with open(calib_file, "r") as f:
        calib_data = json.load(f)
        
    corners = calib_data["corners"]
    ws = calib_data["warp_size"]
    
    # ดึงจุด 4 มุม (เรียงลำดับ ซ้ายบน, ขวาบน, ขวาล่าง, ซ้ายล่าง เพื่อให้วนเป็นสี่เหลี่ยม)
    src_pts = np.float32([
        corners["top_left"],
        corners["top_right"],
        corners["bottom_right"], 
        corners["bottom_left"]
    ])
    
    # จุดปลายทางสำหรับทำภาพ Top-down (ขนาด 600x600)
    dst_pts = np.float32([[0, 0], [ws, 0], [ws, ws], [0, ws]])
    
    # คำนวณสมการบิดภาพ (Homography Matrix)
    H = cv2.getPerspectiveTransform(src_pts, dst_pts)
    H_inv = np.linalg.inv(H) # สำหรับแปลงจุดตารางกลับไปวาดบนภาพเดิม

    # 3. โหลดภาพและโมเดล
    img = cv2.imread(image_file)
    model = YOLO(model_file)
    
    if img is None:
        print("เปิดรูปภาพไม่ได้ครับ เช็คพาธไฟล์รูปอีกครั้ง")
        return

    # 4. วาดเส้นขอบนอกของตาราง (สีเหลือง)
    cv2.polylines(img, [np.int32(src_pts)], True, (0, 255, 255), 2)
    
    # วาดเส้นแบ่ง 3x3 ภายในตาราง
    for i in range(1, 3):
        # เส้นแนวตั้ง
        p1 = cv2.perspectiveTransform(np.float32([[[i * ws/3, 0]]]), H_inv)[0][0]
        p2 = cv2.perspectiveTransform(np.float32([[[i * ws/3, ws]]]), H_inv)[0][0]
        cv2.line(img, (int(p1[0]), int(p1[1])), (int(p2[0]), int(p2[1])), (0, 255, 255), 1)
        
        # เส้นแนวนอน
        p3 = cv2.perspectiveTransform(np.float32([[[0, i * ws/3]]]), H_inv)[0][0]
        p4 = cv2.perspectiveTransform(np.float32([[[ws, i * ws/3]]]), H_inv)[0][0]
        cv2.line(img, (int(p3[0]), int(p3[1])), (int(p4[0]), int(p4[1])), (0, 255, 255), 1)

    # 5. ให้ YOLO ตรวจจับ
    results = model(img, conf=0.3, verbose=False)
    
    # 6. วาดกรอบและระบุตำแหน่ง
    for box in results[0].boxes:
        x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
        cls_name = model.names[int(box.cls[0])]
        conf = float(box.conf[0])
        
        # หาจุดศูนย์กลางของ Cube
        cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
        
        # แปลงจุดศูนย์กลางไปเช็คกับตาราง 600x600 ว่าตกช่องไหน
        pt_warped = cv2.perspectiveTransform(np.float32([[[cx, cy]]]), H)[0][0]
        wx, wy = pt_warped[0], pt_warped[1]
        
        # คำนวณ Row (0-2) และ Col (0-2)
        if 0 <= wx <= ws and 0 <= wy <= ws:
            col = int(wx // (ws / 3))
            row = int(wy // (ws / 3))
            cell_txt = f"Row:{row} Col:{col}"
        else:
            cell_txt = "Outside"
            
        # วาดกรอบ (สีน้ำเงิน/แดง ตามคลาส)
        color = (255, 0, 0) if "blue" in cls_name.lower() else (0, 0, 255)
        cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
        cv2.circle(img, (int(cx), int(cy)), 5, (0, 255, 0), -1)
        
        # ใส่ข้อความ
        label = f"{cls_name} [{cell_txt}]"
        cv2.putText(img, label, (x1, y1 - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

    # 7. เซฟภาพผลลัพธ์
    out_file = "result_test.png"
    cv2.imwrite(out_file, img)
    print(f"เสร็จสมบูรณ์! ตรวจพบ Cube {len(results[0].boxes)} ชิ้น")
    print(f"บันทึกรูปผลลัพธ์ไว้ที่ไฟล์: {out_file}")

if __name__ == "__main__":
    main()