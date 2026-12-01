"""Camera access, intrinsics, ArUco poses, and ring detection."""
import json
import math
import os
import sys
import threading
import time

os.environ.setdefault("OPENCV_LOG_LEVEL", "SILENT")

os.environ.setdefault("OPENCV_VIDEOIO_MSMF_ENABLE_HW_TRANSFORMS", "0")

import cv2
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
ROBOT_CAMERA_INDEX = 0
ROBOT_CAMERA_DRIVER = "msmf" if sys.platform.startswith("win") else "any"

def focal_file(key):
    return os.path.join(HERE, f"camera_focal_{key}.json")

def find_robot_camera():
    return ROBOT_CAMERA_INDEX, ROBOT_CAMERA_DRIVER, "ROBOT_CAMERA_INDEX in vision.py"

GUESS_HFOV_DEG = 60.0
TOP_PX_PER_MM = 2.0
RING_MIN_MM, RING_MAX_MM = 10.0, 100.0
DICTS = ["DICT_4X4_1000", "DICT_5X5_1000", "DICT_6X6_1000", "DICT_7X7_1000",
         "DICT_ARUCO_ORIGINAL", "DICT_APRILTAG_36h11"]

def make_detector(name):
    dictionary = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, name))
    if hasattr(cv2.aruco, "ArucoDetector"):
        params = cv2.aruco.DetectorParameters()
        params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
        return cv2.aruco.ArucoDetector(dictionary, params).detectMarkers
    params = cv2.aruco.DetectorParameters_create()
    params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    return lambda gray: cv2.aruco.detectMarkers(gray, dictionary, parameters=params)

DETECTORS = [(name, make_detector(name)) for name in DICTS]

def detect(frame):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    for name, detector in DETECTORS:
        corners, ids, _ = detector(gray)
        if ids is not None and len(ids) > 0:
            ids = np.asarray(ids, np.int32).reshape(-1, 1)
            corners = [np.asarray(c, np.float32).reshape(1, 4, 2) for c in corners]
            return name, corners, ids
    return None

BACKENDS = ([("MSMF", cv2.CAP_MSMF), ("DSHOW", cv2.CAP_DSHOW)]
            if sys.platform.startswith("win") else [("ANY", cv2.CAP_ANY)])

def with_timeout(fn, seconds):
    """Bound blocking camera calls; some Windows drivers never return."""
    result = []
    t = threading.Thread(target=lambda: result.append(fn()), daemon=True)
    t.start()
    t.join(seconds)
    return result[0] if result else None

def open_camera(index, driver=None):
    for name, backend in BACKENDS:
        if driver and name.lower() != driver.lower():
            continue
        print(f"  camera {index} with {name} ... ", end="", flush=True)
        cap = with_timeout(lambda backend=backend: cv2.VideoCapture(index, backend), 8)
        if cap is None:
            print("no answer after 8 s, skipping")
            continue
        if not cap.isOpened():
            print("not found")
            cap.release()
            continue
        end_time, frame, blocked = time.time() + 5, None, False
        while time.time() < end_time:
            r = with_timeout(cap.read, max(end_time - time.time(), 0.1))
            if r is None:
                blocked = True
                break
            if r[0] and r[1] is not None:
                frame = r[1]
                break
        if frame is not None:
            print(f"OK ({frame.shape[1]}x{frame.shape[0]})")
            return cap
        print("opens, but sends no images")
        if not blocked:
            cap.release()
    return None

def load_intrinsics(w, h, key):
    path = focal_file(key)
    if os.path.exists(path):
        with open(path) as fh:
            d = json.load(fh)
        f = d["f"] * w / d["width"]
        dist = np.array([d.get("k1", 0.0), 0, 0, 0, 0])
        return np.array([[f, 0, w / 2], [0, f, h / 2], [0, 0, 1]]), dist, "calibrate_focal.py"
    f = (w / 2) / math.tan(math.radians(GUESS_HFOV_DEG) / 2)
    return (np.array([[f, 0, w / 2], [0, f, h / 2], [0, 0, 1]]), np.zeros(5),
            "GUESSED focal length - run calibrate_focal.py")

def marker_pose(corners, size_mm, K, dist):
    h = size_mm / 2
    obj = np.array([[-h, h, 0], [h, h, 0], [h, -h, 0], [-h, -h, 0]], np.float32)
    img = corners.reshape(4, 2).astype(np.float32)
    candidates = []
    try:
        _n, rvecs, tvecs, _err = cv2.solvePnPGeneric(obj, img, K, dist, flags=cv2.SOLVEPNP_IPPE_SQUARE)
        candidates += list(zip(rvecs, tvecs))
    except cv2.error:
        pass
    ok, rvec, tvec = cv2.solvePnP(obj, img, K, dist, flags=cv2.SOLVEPNP_ITERATIVE)
    if ok:
        candidates.append((rvec, tvec))
    best = None
    for rvec, tvec in candidates:
        if tvec.ravel()[2] <= 0:
            continue
        proj, _ = cv2.projectPoints(obj, rvec, tvec, K, dist)
        err = float(np.sqrt(np.mean(np.sum((proj.reshape(4, 2) - img) ** 2, axis=1))))
        if best is None or err < best[0]:
            best = (err, rvec, tvec)
    if best is None:
        return None
    rvec, tvec = cv2.solvePnPRefineLM(obj, img, K, dist, best[1].copy(), best[2].copy())
    return rvec, tvec

def marker_tilt(rvec):
    R = cv2.Rodrigues(rvec)[0]
    normal = R[:, 2]
    turn = math.degrees(math.atan2(normal[0], -normal[2]))
    up = math.degrees(math.atan2(-normal[1], -normal[2]))
    tilt = math.degrees(math.acos(np.clip(-R[2, 2], -1, 1)))
    return turn, up, tilt


def group_concentric(circles):
    circles = sorted(circles, key=lambda c: -c[2])
    rings, used = [], [False] * len(circles)
    for i, (cx, cy, r) in enumerate(circles):
        if used[i]:
            continue
        used[i] = True
        group = [(cx, cy, r)]
        for j in range(i + 1, len(circles)):
            if not used[j] and math.hypot(circles[j][0] - cx, circles[j][1] - cy) < 0.25 * r \
                    and circles[j][2] < 0.95 * r:
                used[j] = True
                group.append(circles[j])
        rings.append((float(np.mean([g[0] for g in group])), float(np.mean([g[1] for g in group])),
                      group[0][2], group[-1][2] if len(group) > 1 else None))
    rings.sort(key=lambda g: (g[3] is None, -g[2]))
    return rings

def find_rings(top, k=TOP_PX_PER_MM, d_min=RING_MIN_MM, d_max=RING_MAX_MM):
    """Return (cx, cy, outer_radius, inner_radius_or_None) in top-view pixels."""
    gray = cv2.GaussianBlur(cv2.cvtColor(top, cv2.COLOR_BGR2GRAY), (5, 5), 0)
    a_min, a_max = math.pi * (d_min * k / 2) ** 2, math.pi * (d_max * k / 2) ** 2
    results = []
    for method in ("otsu", "adaptive"):
        if method == "otsu":
            _, bw = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        else:
            bw = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, 51, 10)
        bw = cv2.morphologyEx(bw, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        contours, _ = cv2.findContours(bw, cv2.RETR_TREE, cv2.CHAIN_APPROX_NONE)
        circles = []
        for c in contours:
            area, perimeter = cv2.contourArea(c), cv2.arcLength(c, True)
            if perimeter == 0 or not (a_min < area < a_max):
                continue
            if 4 * math.pi * area / perimeter ** 2 < 0.8:
                continue
            m = cv2.moments(c)
            cx, cy = m["m10"] / m["m00"], m["m01"] / m["m00"]
            r_pts = np.hypot(c[:, 0, 0] - cx, c[:, 0, 1] - cy)
            if np.std(r_pts) > 0.06 * np.mean(r_pts):
                continue
            circles.append((cx, cy, math.sqrt(area / math.pi)))
        results.append((group_concentric(circles), bw))
    for rings, bw in results:
        if rings and rings[0][3] is not None:
            return rings, bw
    for rings, bw in results:
        if rings:
            return rings, bw
    return [], results[0][1]
