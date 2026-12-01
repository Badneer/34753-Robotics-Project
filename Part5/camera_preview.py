"""Preview the robot camera without commanding the arm."""
import argparse

import vision
import cv2


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("camera", nargs="?", type=int, default=vision.ROBOT_CAMERA_INDEX)
    parser.add_argument("--driver", choices=["any", "msmf", "dshow"], default=vision.ROBOT_CAMERA_DRIVER)
    args = parser.parse_args()
    cap = vision.open_camera(args.camera, args.driver)
    if cap is None:
        raise SystemExit("No camera image. Check the index, backend, and USB connection.")
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            cv2.imshow("Robot camera - q to quit", frame)
            if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
