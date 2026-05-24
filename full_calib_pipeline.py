import cv2
import json
import argparse
import numpy as np
from ultralytics import YOLO

# Variable to store user clicked points
clicked_points = []

def mouse_callback(event, x, y, flags, param):
    global clicked_points
    img_display = param['img_display']
    
    if event == cv2.EVENT_LBUTTONDOWN:
        if len(clicked_points) < 4:
            clicked_points.append([x, y])
            
            # Draw points and sequence labels
            labels = ["1. Top-Left", "2. Top-Right", "3. Bottom-Left", "4. Bottom-Right"]
            idx = len(clicked_points) - 1
            cv2.circle(img_display, (x, y), 6, (0, 0, 255), -1)
            cv2.putText(img_display, labels[idx], (x + 10, y - 10), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            
            cv2.imshow("Calibrate Grid", img_display)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", required=True, help="Path to the test image")
    parser.add_argument("--model", required=True, help="Path to the best.pt model")
    args = parser.parse_args()

    # 1. Load the image
    img = cv2.imread(args.image)
    if img is None:
        print("Error: Cannot open the image. Please check the file path.")
        return
        
    # --- COLOR SWAP FIX ---
    # If your image looks "blue" like the one you uploaded, uncomment the line below
    # to fix the BGR to RGB color swap before the AI looks at it!
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    # ----------------------

    img_display = img.copy()

    # 2. Open window to click 4 points
    print(">>> Please click the 4 corners of the Grid in this order:")
    print("1. Top-Left\n2. Top-Right\n3. Bottom-Left\n4. Bottom-Right")
    
    cv2.imshow("Calibrate Grid", img_display)
    cv2.setMouseCallback("Calibrate Grid", mouse_callback, {'img_display': img_display})

    # Wait until 4 points are clicked
    while len(clicked_points) < 4:
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'): # Press 'q' to cancel
            print("Operation cancelled.")
            cv2.destroyAllWindows()
            return

    cv2.destroyAllWindows()
    print("\n>>> 4 points clicked! Processing YOLO...")

    # 3. Save calibration points to a file (for other scripts to use)
    calib_data = {
        "corners": {
            "top_left": clicked_points[0],
            "top_right": clicked_points[1],
            "bottom_left": clicked_points[2],
            "bottom_right": clicked_points[3]
        },
        "warp_size": 600,
        "source_image": args.image
    }
    with open("grid_calib.json", "w") as f:
        json.dump(calib_data, f, indent=2)

    # 4. Calculate grid (Homography)
    ws = 600
    src_pts = np.float32(clicked_points)
    
    # Destination points (must match click order: TL, TR, BL, BR)
    dst_pts = np.float32([[0, 0], [ws, 0], [0, ws], [ws, ws]])
    
    H = cv2.getPerspectiveTransform(src_pts, dst_pts)
    H_inv = np.linalg.inv(H)

    # Draw outer grid border
    poly_pts = np.int32([clicked_points[0], clicked_points[1], clicked_points[3], clicked_points[2]])
    cv2.polylines(img, [poly_pts], True, (0, 255, 255), 2)
    
    # Draw 3x3 inner lines
    for i in range(1, 3):
        # Vertical lines
        p1 = cv2.perspectiveTransform(np.float32([[[i * ws/3, 0]]]), H_inv)[0][0]
        p2 = cv2.perspectiveTransform(np.float32([[[i * ws/3, ws]]]), H_inv)[0][0]
        cv2.line(img, (int(p1[0]), int(p1[1])), (int(p2[0]), int(p2[1])), (0, 255, 255), 1)
        
        # Horizontal lines
        p3 = cv2.perspectiveTransform(np.float32([[[0, i * ws/3]]]), H_inv)[0][0]
        p4 = cv2.perspectiveTransform(np.float32([[[ws, i * ws/3]]]), H_inv)[0][0]
        cv2.line(img, (int(p3[0]), int(p3[1])), (int(p4[0]), int(p4[1])), (0, 255, 255), 1)

    # 5. Run AI to detect Cubes
    model = YOLO(args.model)
    results = model(img, conf=0.3, verbose=False)
    
    # 6. Draw bounding boxes and map locations
    for box in results[0].boxes:
        x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
        cls_name = model.names[int(box.cls[0])]
        
        # Cube center point
        cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
        
        # Check which cell it belongs to
        pt_warped = cv2.perspectiveTransform(np.float32([[[cx, cy]]]), H)[0][0]
        wx, wy = pt_warped[0], pt_warped[1]
        
        if 0 <= wx <= ws and 0 <= wy <= ws:
            col = int(wx // (ws / 3))
            row = int(wy // (ws / 3))
            cell_txt = f"Row:{row} Col:{col}"
        else:
            cell_txt = "Outside"
            
        # Draw box
        color = (255, 0, 0) if "blue" in cls_name.lower() else (0, 0, 255)
        cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
        cv2.circle(img, (int(cx), int(cy)), 5, (0, 255, 0), -1)
        cv2.putText(img, f"{cls_name} [{cell_txt}]", (x1, y1 - 8), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

    # 7. Save and display the result
    out_file = "full_pipeline_result.png"
    cv2.imwrite(out_file, img)
    print(f"\n>>> Complete! Detected {len(results[0].boxes)} Cubes")
    print(f">>> Result saved to: {out_file}")
    
    # Keep the final result window open, press any key to close
    cv2.imshow("Result", img)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()