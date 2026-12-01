"""Calibrate focal length and radial distortion from a tilted ArUco marker."""
import argparse
import json
import math
import os
import time
import numpy as np
import vision
import cv2
TARGET_PICTURES = 40
MIN_TILT_DEG = 15
STILL_PX = 1.0
MIN_SIDE_PX = 35
NEW_PLACE_PX = 60
NEW_TILT_DEG = 12

def object_points(size_mm):
    h = size_mm / 2
    return np.array([[-h, h, 0], [h, h, 0], [h, -h, 0], [-h, -h, 0]], np.float32)

def calibrate(views, size_mm, w, h, f_guess, with_k1):
    obj = [object_points(size_mm)] * len(views)
    img = [v.reshape(4, 1, 2).astype(np.float32) for v in views]
    K0 = np.array([[f_guess, 0, w / 2], [0, f_guess, h / 2], [0, 0, 1]], float)
    flags = (cv2.CALIB_USE_INTRINSIC_GUESS | cv2.CALIB_FIX_PRINCIPAL_POINT | cv2.CALIB_FIX_ASPECT_RATIO |
             cv2.CALIB_ZERO_TANGENT_DIST | cv2.CALIB_FIX_K2 | cv2.CALIB_FIX_K3 | (0 if with_k1 else cv2.CALIB_FIX_K1))
    rms, K, dist, _r, _t, _si, _se, per_view = cv2.calibrateCameraExtended(obj, img, (w, h), K0, np.zeros(5),
                                                                           flags=flags)
    return float(K[0, 0]), float(dist.ravel()[0]), float(rms), per_view.ravel()

def final_calibration(views, size_mm, w, h, f_guess, all_directions=True):
    with_k1 = len(views) >= 20 and all_directions
    f, k1, rms, per = calibrate(views, size_mm, w, h, f_guess, with_k1)
    keep = per <= max(3 * np.median(per), 0.5)
    if (~keep).any() and keep.sum() >= 8:
        views = [v for v, k in zip(views, keep) if k]
        f, k1, rms, per = calibrate(views, size_mm, w, h, f, with_k1)
    return {"f": f, "k1": k1, "rms": rms, "used": len(views),
            "dropped": int((~keep).sum()), "with_k1": with_k1}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("camera", nargs="?", type=int, help="camera number (default: the robot camera)")
    ap.add_argument("--driver", choices=["msmf", "dshow"])
    ap.add_argument("--size", type=float, default=40.0, help="side of the black square [mm]")
    ap.add_argument("--pictures", type=int, default=TARGET_PICTURES)
    args = ap.parse_args()

    if args.camera is None:
        index, driver, how = vision.find_robot_camera()
        print(f"Robot camera: number {index} with {driver.upper()} ({how})")
        key = "robot"
    else:
        index, driver = args.camera, args.driver
        key = f"{index}_{driver or 'any'}"
    cap = vision.open_camera(index, driver)
    if cap is None:
        print("Camera sends no images - is the robot on? (see vision.py)")
        return
    frame = None
    while frame is None:
        _ok, frame = cap.read()
    h, w = frame.shape[:2]
    f_est = (w / 2) / math.tan(math.radians(vision.GUESS_HFOV_DEG) / 2)
    print("Tilt the marker left, right, up and down across the image. Hold still to capture; q finishes.")

    window = "calibrate camera - tilt the marker in all directions  (q = finish)"
    views, info = [], []
    covered = set()
    prev, still, last_shot, flash = None, 0, 0.0, 0
    while len(views) < args.pictures:
        ok, frame = cap.read()
        if not ok:
            continue
        vis = frame.copy()
        found = vision.detect(frame)
        msg, color = "no marker", (0, 0, 255)
        if found:
            c = found[1][0].reshape(4, 2).astype(float)
            cv2.aruco.drawDetectedMarkers(vis, found[1], found[2])
            moved = np.abs(c - prev).max() if prev is not None else 99.0
            prev = c
            still = still + 1 if moved < STILL_PX else 0
            side = float(np.mean(np.linalg.norm(c - np.roll(c, -1, axis=0), axis=1)))
            K = np.array([[f_est, 0, w / 2], [0, f_est, h / 2], [0, 0, 1]])
            pose = vision.marker_pose(c, args.size, K, np.zeros(5))
            if pose is not None:
                turn, tilt_ud, tilt = vision.marker_tilt(pose[0])
                centre = c.mean(axis=0)
                new = all(np.linalg.norm(centre - pc) > NEW_PLACE_PX or
                          math.hypot(turn - pt[0], tilt_ud - pt[1]) > NEW_TILT_DEG for pc, pt in info)
                if side < MIN_SIDE_PX:
                    msg, color = "too far away / too small - bring it closer", (0, 165, 255)
                elif tilt < MIN_TILT_DEG:
                    msg, color = f"tilt it more ({tilt:.0f} deg, need {MIN_TILT_DEG}+)", (0, 165, 255)
                elif not new:
                    msg, color = "already have this one - move or tilt it differently", (0, 165, 255)
                elif still < 3:
                    msg, color = "hold still ...", (0, 255, 255)
                elif time.time() - last_shot > 0.4:
                    views.append(c.copy())
                    info.append((centre, (turn, tilt_ud)))
                    last_shot, flash = time.time(), 4
                    if abs(turn) >= 10:
                        covered.add("right" if turn > 0 else "left")
                    if abs(tilt_ud) >= 10:
                        covered.add("up" if tilt_ud > 0 else "down")
                    msg, color = f"picture {len(views)} taken (tilt {tilt:.0f} deg)", (0, 255, 0)
                    if len(views) >= 8 and len(views) % 5 == 0:
                        f_est = calibrate(views, args.size, w, h, f_est, with_k1=False)[0]

        for pc, _ in info:
            cv2.circle(vis, (int(pc[0]), int(pc[1])), 5, (0, 255, 0), -1)
        dirs = "  ".join(f"{d}:{'OK' if d in covered else '--'}" for d in ("left", "right", "up", "down"))
        cv2.putText(vis, msg, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
        cv2.putText(vis, f"pictures {len(views)}/{args.pictures}   turned {dirs}", (10, h - 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
        cv2.putText(vis, f"focal length so far ~{f_est:.0f} px", (10, h - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                    (255, 255, 255), 2)
        if flash:
            cv2.rectangle(vis, (0, 0), (w - 1, h - 1), (0, 255, 0), 12)
            flash -= 1
        cv2.imshow(window, vis)
        if (cv2.waitKey(1) & 0xFF) in (ord("q"), 27):
            break
    cap.release()
    cv2.destroyAllWindows()

    if len(views) < 8:
        print(f"Only {len(views)} pictures - need at least 8 (40 is better). Nothing saved.")
        return
    r = final_calibration(views, args.size, w, h, f_est, all_directions=len(covered) == 4)
    hfov = 2 * math.degrees(math.atan(w / 2 / r["f"]))
    print(f"\nUsed {r['used']} of {len(views)} pictures" + (f" ({r['dropped']} bad ones left out)" if r["dropped"] else ""))
    print(f"Focal length f = {r['f']:.1f} px ({w}x{h}, field of view {hfov:.0f} deg)")
    if r["with_k1"]:
        print(f"Lens distortion k1 = {r['k1']:+.3f}  (negative = barrel distortion, normal for webcams)")
    else:
        print("Lens distortion not estimated (needs 20+ pictures with the marker turned left, right, up AND down)"
              " - using none")
    print(f"Average corner error {r['rms']:.2f} px  (good if below ~0.5 px)")
    if len(covered) < 3:
        print("WARNING: the marker was not turned in enough directions - the result may be off. Run it again "
              "and turn the marker left, right, up and down.")
    if not 300 < r["f"] < 2000:
        print("WARNING: this focal length is unusual for a webcam - check the marker size (--size) and try again.")
    path = vision.focal_file(key)
    with open(path, "w") as fh:
        json.dump({"f": r["f"], "width": w, "height": h, "k1": r["k1"] if r["with_k1"] else 0.0,
                   "rms_px": r["rms"], "pictures": r["used"], "marker_mm": args.size,
                   "method": "tilted ArUco marker, cv2.calibrateCamera"}, fh, indent=2)
    print(f"Saved {os.path.basename(path)} - ring_task.py uses it automatically.")

if __name__ == "__main__":
    main()
