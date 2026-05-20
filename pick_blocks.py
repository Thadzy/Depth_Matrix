"""
pick_blocks.py
--------------
Click to mark the 4 corners of each visible forest block.
Controls:
  Left click  - add point
  Z           - undo last point
  S           - save current block, move to next
  Q           - quit and save all to JSON

Run: python3 pick_blocks.py --image ./bag_frames/frame_00030_color.png
"""

import argparse
import json
import cv2
import numpy as np

BLOCK_LABELS = ["block_10", "block_11", "block_12"]
COLORS = [(0, 255, 0), (0, 165, 255), (255, 0, 0)]

points = []
blocks = {}
current_idx = 0
img_display = None
img_orig = None


def draw_state():
    global img_display
    img_display = img_orig.copy()

    # Draw completed blocks
    for label, corners in blocks.items():
        idx = BLOCK_LABELS.index(label)
        pts = np.array(corners, dtype=np.int32)
        cv2.polylines(img_display, [pts], True, COLORS[idx], 2)
        cx = int(np.mean(pts[:, 0]))
        cy = int(np.mean(pts[:, 1]))
        cv2.putText(img_display, label, (cx - 30, cy),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, COLORS[idx], 2)

    # Draw current in-progress points
    if current_idx < len(BLOCK_LABELS):
        label = BLOCK_LABELS[current_idx]
        color = COLORS[current_idx]
        for i, p in enumerate(points):
            cv2.circle(img_display, p, 5, color, -1)
            cv2.putText(img_display, str(i), (p[0] + 6, p[1] - 6),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
        if len(points) >= 2:
            for i in range(len(points) - 1):
                cv2.line(img_display, points[i], points[i + 1], color, 1)

        instructions = [
            f"Marking: {label}  ({len(points)}/4 points)",
            "Left click = add corner",
            "Z = undo  |  S = save block  |  Q = quit & save JSON",
        ]
        for i, txt in enumerate(instructions):
            cv2.putText(img_display, txt, (10, 20 + i * 22),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1,
                        cv2.LINE_AA)

    cv2.imshow("Block Picker", img_display)


def on_mouse(event, x, y, flags, param):
    if event == cv2.EVENT_LBUTTONDOWN:
        if len(points) < 4:
            points.append((x, y))
            draw_state()


def main():
    global points, blocks, current_idx, img_orig, img_display

    parser = argparse.ArgumentParser()
    parser.add_argument("--image", required=True)
    parser.add_argument("--out", default="block_corners.json")
    args = parser.parse_args()

    img_orig = cv2.imread(args.image)
    if img_orig is None:
        print(f"Cannot load image: {args.image}")
        return

    # Scale up if image is small
    h, w = img_orig.shape[:2]
    if w < 1000:
        scale = 1000 / w
        img_orig = cv2.resize(img_orig, (int(w * scale), int(h * scale)))

    cv2.namedWindow("Block Picker", cv2.WINDOW_NORMAL)
    cv2.setMouseCallback("Block Picker", on_mouse)

    draw_state()

    while True:
        key = cv2.waitKey(20) & 0xFF

        if key == ord('z') or key == ord('Z'):
            if points:
                points.pop()
                draw_state()

        elif key == ord('s') or key == ord('S'):
            if current_idx < len(BLOCK_LABELS):
                if len(points) == 4:
                    label = BLOCK_LABELS[current_idx]
                    blocks[label] = points.copy()
                    print(f"Saved {label}: {points}")
                    points = []
                    current_idx += 1
                    draw_state()
                    if current_idx >= len(BLOCK_LABELS):
                        print("All blocks marked.")
                else:
                    print(f"Need exactly 4 points, have {len(points)}")

        elif key == ord('q') or key == ord('Q'):
            break

    cv2.destroyAllWindows()

    if blocks:
        # Also compute centroid and bounding box per block
        result = {}
        for label, corners in blocks.items():
            pts = np.array(corners, dtype=np.float32)
            cx = float(np.mean(pts[:, 0]))
            cy = float(np.mean(pts[:, 1]))
            x_min = int(pts[:, 0].min())
            y_min = int(pts[:, 1].min())
            x_max = int(pts[:, 0].max())
            y_max = int(pts[:, 1].max())
            result[label] = {
                "corners_px": corners,
                "centroid_px": [cx, cy],
                "bbox_px": [x_min, y_min, x_max, y_max]
            }

        with open(args.out, "w") as f:
            json.dump(result, f, indent=2)
        print(f"\nSaved to {args.out}")
        print(json.dumps(result, indent=2))
    else:
        print("Nothing saved.")


if __name__ == "__main__":
    main()