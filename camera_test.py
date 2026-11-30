"""
camera_test.py - live view from the robot's USB camera (OpenCV).

Install once:   pip install opencv-python numpy
Run:            python camera_test.py          (opens the first camera it finds)
                python camera_test.py 1        (opens camera index 1)

Keys in the video window:
    n  - switch to the next camera (use this to find the robot camera vs. the laptop webcam)
    s  - save a snapshot as snapshot_<time>.png next to this script
    q  - quit (or Esc)

The robot is NOT needed for this script - only the camera's USB cable.
"""
import os
import sys
import time

os.environ.setdefault("OPENCV_LOG_LEVEL", "SILENT")   # hide warnings when probing empty camera indices
import cv2

MAX_INDEX = 6                      # how many camera indices to probe
WINDOW = "Robot camera  (n = next camera, s = snapshot, q = quit)"
HERE = os.path.dirname(os.path.abspath(__file__))


def open_camera(index):
    """Open a camera. On Windows DirectShow (CAP_DSHOW) opens much faster than the default backend."""
    backend = cv2.CAP_DSHOW if sys.platform.startswith("win") else cv2.CAP_ANY
    cap = cv2.VideoCapture(index, backend)
    if not cap.isOpened():
        return None
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    ok, _ = cap.read()             # some indices "open" but never deliver frames
    if not ok:
        cap.release()
        return None
    return cap


def find_cameras():
    found = []
    for i in range(MAX_INDEX):
        cap = open_camera(i)
        if cap is not None:
            w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            print(f"  camera index {i}: {w}x{h}")
            found.append(i)
            cap.release()
    return found


def draw_overlay(frame, index, fps):
    """Crosshair at the image centre (where the camera's optical axis points) + info text."""
    h, w = frame.shape[:2]
    cx, cy = w // 2, h // 2
    cv2.line(frame, (cx - 20, cy), (cx + 20, cy), (0, 255, 0), 1)
    cv2.line(frame, (cx, cy - 20), (cx, cy + 20), (0, 255, 0), 1)
    cv2.putText(frame, f"cam {index}  {w}x{h}  {fps:4.1f} fps", (10, 25),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
    return frame


def main():
    print("Looking for cameras...")
    cams = find_cameras()
    if not cams:
        print("No camera found. Check the USB cable, close other apps using the camera "
              "(Teams, Zoom, the Windows Camera app) and try again.")
        return

    if len(sys.argv) > 1 and int(sys.argv[1]) in cams:
        pos = cams.index(int(sys.argv[1]))
    else:
        pos = 0
    cap = open_camera(cams[pos])
    print(f"Showing camera {cams[pos]}. Press 'n' to try the next one if this is the laptop webcam.")

    t_prev, fps = time.time(), 0.0
    while True:
        ok, frame = cap.read()
        if not ok:
            print("Lost the camera stream.")
            break

        t_now = time.time()
        fps = 0.9 * fps + 0.1 / max(t_now - t_prev, 1e-6)
        t_prev = t_now

        cv2.imshow(WINDOW, draw_overlay(frame.copy(), cams[pos], fps))
        key = cv2.waitKey(1) & 0xFF

        if key in (ord("q"), 27):
            break
        elif key == ord("s"):
            path = os.path.join(HERE, f"snapshot_{time.strftime('%Y%m%d_%H%M%S')}.png")
            cv2.imwrite(path, frame)          # saved without the overlay
            print("Saved", path)
        elif key == ord("n") and len(cams) > 1:
            cap.release()
            pos = (pos + 1) % len(cams)
            cap = open_camera(cams[pos])
            print(f"Switched to camera {cams[pos]}")
            if cap is None:
                print("Could not reopen that camera.")
                break

    if cap is not None:
        cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
