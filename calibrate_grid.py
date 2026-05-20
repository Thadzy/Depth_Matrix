"""
calibrate_grid.py
-----------------
Click the 4 outer corners of the 3x3 grid to define ROI.
Computes homography to warp grid to top-down square view.
Saves calibration to grid_calib.json for use in pipeline.

Controls:
  Left click  - add corner (order: top-left, top-right, bottom-left, bottom-right)
  Z           - undo last point
  S           - save and exit
  Q           - quit without saving

Run:
    python3 calibrate_grid.py --image /path/to/frame.png
"""

import argparse
import json
import cv2
import numpy as np

CORNER_LABELS = ["top_left", "top_right", "bottom_left", "bottom_right"]
COLORS        = [(0,255,0), (0,165,255), (255,0,0), (0,0,255)]
WARP_SIZE     = 600

points    = []
img_orig  = None
img_disp  = None


def draw_state():
    global img_disp
    img_disp = img_orig.copy()
    h, w = img_disp.shape[:2]

    # Instructions
    remaining = CORNER_LABELS[len(points):] if len(points) < 4 else []
    lines = [
        f"Click {len(points)+1}/4: {CORNER_LABELS[len(points)]}" if len(points) < 4 else "All 4 corners set!",
        "Z=undo  S=save  Q=quit",
    ]
    for i, txt in enumerate(lines):
        cv2.putText(img_disp, txt, (10, 25 + i*22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,255), 2, cv2.LINE_AA)

    # Draw clicked points
    for i, (x, y) in enumerate(points):
        color = COLORS[i]
        cv2.circle(img_disp, (x, y), 8, color, -1)
        cv2.putText(img_disp, CORNER_LABELS[i], (x+10, y-8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2, cv2.LINE_AA)

    # Draw quad outline if >= 2 points
    if len(points) >= 2:
        # Draw lines in order: TL-TR, TL-BL, TR-BR, BL-BR
        order = [(0,1),(0,2),(1,3),(2,3)]
        for a, b in order:
            if a < len(points) and b < len(points):
                cv2.line(img_disp, points[a], points[b], (0,255,255), 1)

    # Preview warp if all 4 points set
    if len(points) == 4:
        preview = get_warped()
        if preview is not None:
            ph = img_disp.shape[0]
            preview_resized = cv2.resize(preview, (ph, ph))
            img_disp = np.hstack([img_disp, preview_resized])

    cv2.imshow("Grid Calibration", img_disp)


def get_warped():
    if len(points) < 4:
        return None
    src = np.float32(points)  # TL, TR, BL, BR
    dst = np.float32([
        [0,         0],
        [WARP_SIZE, 0],
        [0,         WARP_SIZE],
        [WARP_SIZE, WARP_SIZE],
    ])
    H, _ = cv2.findHomography(src, dst)
    if H is None:
        return None
    warped = cv2.warpPerspective(img_orig, H, (WARP_SIZE, WARP_SIZE))

    # Draw 3x3 grid on warped
    cell = WARP_SIZE // 3
    for i in range(1, 3):
        cv2.line(warped, (i*cell, 0), (i*cell, WARP_SIZE), (0,255,255), 1)
        cv2.line(warped, (0, i*cell), (WARP_SIZE, i*cell), (0,255,255), 1)

    return warped


def on_mouse(event, x, y, flags, param):
    if event == cv2.EVENT_LBUTTONDOWN and len(points) < 4:
        points.append((x, y))
        draw_state()


def main():
    global img_orig, points

    parser = argparse.ArgumentParser()
    parser.add_argument("--image", required=True)
    parser.add_argument("--out",   default="grid_calib.json")
    args = parser.parse_args()

    img_orig = cv2.imread(args.image)
    if img_orig is None:
        print(f"Cannot load: {args.image}")
        return

    # Scale up if too small
    h, w = img_orig.shape[:2]
    if w < 800:
        scale = 800 / w
        img_orig = cv2.resize(img_orig, (int(w*scale), int(h*scale)))

    cv2.namedWindow("Grid Calibration", cv2.WINDOW_NORMAL)
    cv2.setMouseCallback("Grid Calibration", on_mouse)
    draw_state()

    while True:
        key = cv2.waitKey(20) & 0xFF

        if key == ord('z') or key == ord('Z'):
            if points:
                points.pop()
                draw_state()

        elif key == ord('s') or key == ord('S'):
            if len(points) == 4:
                src = np.float32(points)
                dst = np.float32([
                    [0,         0],
                    [WARP_SIZE, 0],
                    [0,         WARP_SIZE],
                    [WARP_SIZE, WARP_SIZE],
                ])
                H, _ = cv2.findHomography(src, dst)

                calib = {
                    "corners": {
                        CORNER_LABELS[i]: list(points[i])
                        for i in range(4)
                    },
                    "warp_size":   WARP_SIZE,
                    "source_image": args.image,
                }

                with open(args.out, "w") as f:
                    json.dump(calib, f, indent=2)

                # Save warped preview
                warped = get_warped()
                if warped is not None:
                    preview_path = args.out.replace(".json", "_preview.png")
                    cv2.imwrite(preview_path, warped)
                    print(f"Preview saved: {preview_path}")

                print(f"Calibration saved: {args.out}")
                print(f"Corners: {calib['corners']}")
                break
            else:
                print(f"Need 4 points, have {len(points)}")

        elif key == ord('q') or key == ord('Q'):
            print("Quit without saving")
            break

    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()