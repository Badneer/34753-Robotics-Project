"""
aruco_test.py - webcam view of an ArUco marker: its distance from the camera, arrows showing which way it
is turned, and a ring lying next to it: where the ring is relative to the marker, and how far away.

    pip install opencv-contrib-python
    python aruco_test.py                     the ROBOT camera (camera number ROBOT_CAMERA_INDEX, see below)
    python aruco_test.py 1 --driver msmf     another camera, e.g. the laptop webcam
    python aruco_test.py --size 40    marker size in mm = side of the BLACK square (default 40)

The camera's focal length and lens distortion come from calibrate_focal.py (camera_focal_robot.json for the
robot camera) - without it the distances can be ~10-20 % off.

Keys (click on the video window first):
    m   measure: average the ring position over 30 pictures (keep everything still) -> clean reading
    t   show / hide the top-view window (off at the start)
    s   save picture
    q   quit

Arrows drawn on the marker (its own coordinate frame):
    red   = x, the marker's right
    green = y, the marker's up
    blue  = z, out of the marker - the direction the marker is facing

Ring: must lie flat on the same surface as the marker (e.g. both on the paper), within 200 mm of it
(--range). Its position is given along the marker's arrows: red = x, green = y [mm]. Press t for a second window
with the surface seen from straight above ("top view"), with the marker in the middle.

How the distance is found: cv2.solvePnP takes the 4 corners of a square of known size (40 x 40 mm) and
where they are in the picture, and with the camera's focal length gives the marker's rotation and
position relative to the camera (x right, y down, z straight ahead, in mm).
How the ring is found: that pose also gives the perspective transform between the marker's surface and the
picture, [u, v, 1] ~ K [r1 r2 t] [x, y, 1]. The picture is warped to a top view (2 px per mm), where the
ring is a real circle: threshold -> contours -> round shapes of 10-100 mm -> outer edge + hole merged.
"""
import argparse
import json
import math
import os
import sys
import threading
import time

os.environ.setdefault("OPENCV_LOG_LEVEL", "SILENT")   # hide OpenCV's warnings while probing cameras
os.environ.setdefault("OPENCV_VIDEOIO_MSMF_ENABLE_HW_TRANSFORMS", "0")   # MSMF opens some webcams much faster
import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
# The robot camera (Logi C270 on the arm): camera number 0 with the MSMF driver. If the laptop camera opens
# instead (another robot, other USB port), try 1, 2, ... here.
ROBOT_CAMERA_INDEX = 0
ROBOT_CAMERA_DRIVER = "msmf"


def focal_file(key):
    """Each camera keeps its own calibration from calibrate_focal.py (laptop webcam and robot camera differ)."""
    return os.path.join(HERE, f"camera_focal_{key}.json")


def find_robot_camera():
    """(number, driver, where it comes from) of the robot camera."""
    return ROBOT_CAMERA_INDEX, ROBOT_CAMERA_DRIVER, "ROBOT_CAMERA_INDEX at the top of aruco_test.py"


GUESS_HFOV_DEG = 60.0                                  # used if calibrate_focal.py has not been run

# Ring search: the ring must lie on the same flat surface as the marker (e.g. both on the paper)
TOP_RANGE_MM = 200.0      # the top view covers +-200 mm around the marker
TOP_PX_PER_MM = 2.0       # top-view resolution
RING_MIN_MM, RING_MAX_MM = 10.0, 100.0     # outer/inner diameters accepted as a ring

# Common dictionaries. A *_1000 dictionary also finds the smaller ones (4X4_50 is inside 4X4_1000).
DICTS = ["DICT_4X4_1000", "DICT_5X5_1000", "DICT_6X6_1000", "DICT_7X7_1000",
         "DICT_ARUCO_ORIGINAL", "DICT_APRILTAG_36h11"]


# ------------------------------------------------------------------------------------------ detection
def make_detector(name):
    dictionary = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, name))
    if hasattr(cv2.aruco, "ArucoDetector"):                      # OpenCV 4.7 and newer
        params = cv2.aruco.DetectorParameters()
        params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
        return cv2.aruco.ArucoDetector(dictionary, params).detectMarkers
    params = cv2.aruco.DetectorParameters_create()              # older OpenCV
    params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    return lambda gray: cv2.aruco.detectMarkers(gray, dictionary, parameters=params)


DETECTORS = [(name, make_detector(name)) for name in DICTS]


def detect(frame):
    """Returns (dictionary name, corners, ids) of the first dictionary that finds a marker, else None."""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    for name, detector in DETECTORS:
        corners, ids, _ = detector(gray)
        if ids is not None and len(ids) > 0:     # OpenCV 5.1 gives an empty list (not None) when nothing found
            # OpenCV versions differ in the array shapes -> normalise: ids (N, 1) int32, corners [(1, 4, 2)]
            ids = np.asarray(ids, np.int32).reshape(-1, 1)
            corners = [np.asarray(c, np.float32).reshape(1, 4, 2) for c in corners]
            return name, corners, ids
    return None


# ------------------------------------------------------------------------------------------ camera
BACKENDS = ([("MSMF", cv2.CAP_MSMF), ("DSHOW", cv2.CAP_DSHOW)]
            if sys.platform.startswith("win") else [("ANY", cv2.CAP_ANY)])


def with_timeout(fn, seconds):
    """Run fn() but give up after `seconds` (some Windows camera drivers hang forever)."""
    result = []
    t = threading.Thread(target=lambda: result.append(fn()), daemon=True)
    t.start()
    t.join(seconds)
    return result[0] if result else None


def open_camera(index, driver=None):
    """Try the Windows camera drivers one by one; keep the first that really sends images."""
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
    """Camera matrix K, lens distortion and where they came from (calibrate_focal.py, or a guess)."""
    path = focal_file(key)
    if os.path.exists(path):
        with open(path) as fh:
            d = json.load(fh)
        f = d["f"] * w / d["width"]
        dist = np.array([d.get("k1", 0.0), 0, 0, 0, 0])       # lens distortion
        return np.array([[f, 0, w / 2], [0, f, h / 2], [0, 0, 1]]), dist, "calibrate_focal.py"
    f = (w / 2) / math.tan(math.radians(GUESS_HFOV_DEG) / 2)
    return (np.array([[f, 0, w / 2], [0, f, h / 2], [0, 0, 1]]), np.zeros(5),
            "GUESSED focal length - run calibrate_focal.py")


# ------------------------------------------------------------------------------------------ pose
NO_DISTORTION = np.zeros(5)   # frames are undistorted first (with the lens distortion from calibrate_focal.py)


def marker_pose(corners, size_mm, K, dist):
    """rvec, tvec of the marker in the camera frame (x right, y down, z ahead) [mm], or None.
    A square seen by one camera can fit two mirror poses, and OpenCV's square solver occasionally
    returns a wrong one -> collect candidate poses, keep the one whose corners best match the picture,
    and polish it (Levenberg-Marquardt)."""
    h = size_mm / 2
    # marker frame: origin in the centre, x right, y up, z out of the marker (order = TL, TR, BR, BL)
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
        if tvec.ravel()[2] <= 0:                 # must be in front of the camera
            continue
        proj, _ = cv2.projectPoints(obj, rvec, tvec, K, dist)
        err = float(np.sqrt(np.mean(np.sum((proj.reshape(4, 2) - img) ** 2, axis=1))))
        if best is None or err < best[0]:
            best = (err, rvec, tvec)
    if best is None:
        return None
    rvec, tvec = cv2.solvePnPRefineLM(obj, img, K, dist, best[1].copy(), best[2].copy())
    return rvec, tvec


def describe(rvec, tvec):
    """Distance [mm] and which way the marker is turned [deg]."""
    R, _ = cv2.Rodrigues(rvec)
    t = tvec.ravel()
    n = R[:, 2]                                   # direction the marker faces, in the camera frame
    return {
        "distance": float(np.linalg.norm(t)),     # straight line lens -> marker centre [mm]
        "xyz": t,                                 # right, down, ahead [mm]
        "faces_right": math.degrees(math.atan2(n[0], -n[2])),   # + = turned towards the picture's right
        "faces_up": math.degrees(math.atan2(-n[1], -n[2])),     # + = tilted towards the top of the picture
        "rotation": math.degrees(math.atan2(R[1, 0], R[0, 0])), # turned in the picture, + = clockwise
    }


# ------------------------------------------------------------------------------------------ ring
def top_view(raw, rvec, tvec, K, marker_size, rng=TOP_RANGE_MM, k=TOP_PX_PER_MM):
    """Bird's-eye picture of the surface the marker lies on, in the marker's frame
    (x = red arrow = right, y = green arrow = up), centred on the marker, rng mm each way, k px per mm.
    The marker pose gives the homography plane -> image:  [u, v, 1] ~ K [r1 r2 t] [x, y, 1]."""
    R = cv2.Rodrigues(rvec)[0]
    t = tvec.ravel()
    G = K @ np.column_stack([R[:, 0], R[:, 1], t])                   # marker plane [mm] -> image
    n = int(round(2 * rng * k))
    S = np.array([[k, 0, rng * k], [0, -k, rng * k], [0, 0, 1]])     # marker plane [mm] -> top view [px]
    top = cv2.warpPerspective(raw, S @ np.linalg.inv(G), (n, n),
                              borderMode=cv2.BORDER_CONSTANT, borderValue=(255, 255, 255))
    coords = np.arange(n) / k
    depth = R[2, 0] * (coords - rng)[None, :] + R[2, 1] * (rng - coords)[:, None] + t[2]
    top[depth < 30] = 255              # parts of the plane behind the camera would come out mirrored
    h = 0.65 * marker_size             # paint the marker white - its black squares are not rings
    a, b = int((rng - h) * k), int((rng + h) * k)
    cv2.rectangle(top, (a, a), (b, b), (255, 255, 255), -1)
    return top


def group_concentric(circles):
    """Merge circles with (almost) the same centre: a ring's outer edge + its hole -> one ring.
    Returns (cx, cy, r_outer, r_inner or None), real rings (with a hole) first, then biggest first."""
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
    """Dark ring on a light surface, in the top view: threshold -> contours -> keep round ones of a
    plausible size (circularity 4*pi*A/P^2 > 0.8) -> merge outer edge + hole."""
    gray = cv2.GaussianBlur(cv2.cvtColor(top, cv2.COLOR_BGR2GRAY), (5, 5), 0)
    a_min, a_max = math.pi * (d_min * k / 2) ** 2, math.pi * (d_max * k / 2) ** 2
    results = []
    for method in ("otsu", "adaptive"):                    # adaptive (local) threshold helps with shadows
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
            if np.std(r_pts) > 0.06 * np.mean(r_pts):          # edge not at a constant radius (e.g. a square)
                continue
            circles.append((cx, cy, math.sqrt(area / math.pi)))
        results.append((group_concentric(circles), bw))
    for rings, bw in results:                              # prefer a real ring (outer edge AND hole found)
        if rings and rings[0][3] is not None:
            return rings, bw
    for rings, bw in results:
        if rings:
            return rings, bw
    return [], results[0][1]


def locate_ring(raw, rvec, tvec, K, marker_size, rng=TOP_RANGE_MM, k=TOP_PX_PER_MM):
    """Ring position on the marker's surface [mm, marker frame] + its distance from the camera."""
    top = top_view(raw, rvec, tvec, K, marker_size, rng, k)
    rings, _bw = find_rings(top, k)
    if not rings:
        return None, top
    cx, cy, r_out, r_in = rings[0]
    x, y = cx / k - rng, rng - cy / k                    # top-view pixel -> marker frame [mm]
    R, t = cv2.Rodrigues(rvec)[0], tvec.ravel()
    p_cam = R @ np.array([x, y, 0.0]) + t
    ring = {"x": x, "y": y, "from_marker": math.hypot(x, y), "camera_distance": float(np.linalg.norm(p_cam)),
            "d_out": 2 * r_out / k, "d_in": None if r_in is None else 2 * r_in / k}
    # top-view picture: ring circles + the marker's axes
    c = (int(round(cx)), int(round(cy)))
    cv2.circle(top, c, int(round(r_out)), (255, 0, 255), 2)
    if r_in is not None:
        cv2.circle(top, c, int(round(r_in)), (255, 0, 255), 2)
    cv2.drawMarker(top, c, (0, 0, 255), cv2.MARKER_CROSS, 16, 2)
    return ring, top


def draw_ring(frame, ring, rvec, tvec, K):
    """Ring outline, centre, and a line from the marker centre to the ring, on the camera picture."""
    zero = np.zeros(5)
    t = np.linspace(0, 2 * np.pi, 72)
    for d in (ring["d_out"], ring["d_in"]):
        if d is None:
            continue
        pts = np.column_stack([ring["x"] + d / 2 * np.cos(t), ring["y"] + d / 2 * np.sin(t), np.zeros_like(t)])
        px, _ = cv2.projectPoints(pts, rvec, tvec, K, zero)
        cv2.polylines(frame, [np.int32(np.round(px.reshape(-1, 2)))], True, (255, 0, 255), 2)
    ends, _ = cv2.projectPoints(np.array([[0, 0, 0], [ring["x"], ring["y"], 0]], float), rvec, tvec, K, zero)
    (u0, v0), (u1, v1) = ends.reshape(2, 2)
    cv2.line(frame, (int(u0), int(v0)), (int(u1), int(v1)), (0, 255, 255), 2)
    cv2.drawMarker(frame, (int(u1), int(v1)), (0, 0, 255), cv2.MARKER_CROSS, 18, 2)
    cv2.putText(frame, f"{ring['from_marker']:.0f} mm", (int((u0 + u1) / 2) + 6, int((v0 + v1) / 2) - 6),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)


TOP_WINDOW = "top view (marker in the middle)  - t = hide"


def show_top(top, marker_size, rng=TOP_RANGE_MM, k=TOP_PX_PER_MM):
    """Top-view window with the marker's arrows (red = x right, green = y up) for orientation.
    top=None -> grey placeholder, so the window stays open instead of popping up and away."""
    if top is None:
        blank = np.full((400, 400, 3), 60, np.uint8)
        cv2.putText(blank, "no marker", (130, 205), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (200, 200, 200), 2)
        cv2.imshow(TOP_WINDOW, blank)
        return
    vis = top.copy()
    c = int(rng * k)
    L = int(0.75 * marker_size * k)
    h = int(0.5 * marker_size * k)
    cv2.rectangle(vis, (c - h, c - h), (c + h, c + h), (0, 0, 0), 2)
    cv2.arrowedLine(vis, (c, c), (c + L, c), (0, 0, 255), 3)
    cv2.arrowedLine(vis, (c, c), (c, c - L), (0, 255, 0), 3)
    cv2.imshow(TOP_WINDOW, cv2.resize(vis, (400, 400), interpolation=cv2.INTER_AREA))


MEASURE_PICTURES = 30


def report_measurement(samples):
    """m key: average the ring readings, print them, return a short line for the screen."""
    if len(samples) < 5:
        print("   Ring seen in too few pictures - nothing measured.")
        return "measure failed: ring not seen"
    a = np.array(samples, float)
    x, y, cam, d_out, d_in = np.nanmean(a, axis=0)
    sx, sy = np.std(a[:, 0]), np.std(a[:, 1])
    hole = "?" if np.isnan(d_in) else f"{d_in:.1f}"
    print(f"   Ring from {len(a)} pictures: {x:+.1f} mm along red, {y:+.1f} mm along green "
          f"(+- {sx:.1f} / {sy:.1f} mm)  = {math.hypot(x, y):.1f} mm from the marker centre")
    print(f"   distance from camera {cam:.1f} mm, ring diameter {d_out:.1f} mm, hole {hole} mm")
    return f"measured: ring {x:+.1f} red, {y:+.1f} green (+-{max(sx, sy):.1f}) = {math.hypot(x, y):.1f} mm"


# ------------------------------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("camera", nargs="?", type=int, help="camera number (default: first that works)")
    ap.add_argument("--driver", choices=["msmf", "dshow"], help="Windows camera driver (default: try both)")
    ap.add_argument("--size", type=float, default=40.0, help="side of the black square [mm]")
    ap.add_argument("--range", type=float, default=TOP_RANGE_MM,
                    help="search for the ring up to this far from the marker [mm]")
    ap.add_argument("--top", action="store_true", help="open the top-view window at the start")
    args = ap.parse_args()

    if args.camera is None:                       # default: the robot camera
        index, driver, how = find_robot_camera()
        print(f"Robot camera: number {index} with {driver.upper()} ({how})")
        cam_key = "robot"
    else:
        index, driver = args.camera, args.driver
        cam_key = f"{index}_{driver or 'any'}"
    cap = open_camera(index, driver)
    if cap is None:
        print(f"\nCamera {index} sends no images. Check:\n"
              "  - robot switched ON and its USB cable plugged in (the robot camera gets power through the robot)\n"
              "  - if the robot camera has another number now, change ROBOT_CAMERA_INDEX at the top of this file\n"
              "  - Teams / Zoom / the Windows Camera app / browser tabs closed (only one program can use it)\n"
              "  - Windows Settings > Privacy & security > Camera > 'Let desktop apps access your camera' = On")
        return

    frame = None
    while frame is None:
        ok, frame = cap.read()
    h, w = frame.shape[:2]
    K, dist, source = load_intrinsics(w, h, cam_key)
    print(f"Using camera {index}, marker size {args.size:.0f} mm, focal length {K[0, 0]:.0f} px ({source})")
    print("Video window opened - check the taskbar if you don't see it.\n"
          "Keys (click the video window first): m = measure ring (average of 30 pictures), t = top view on/off,\n"
          "s = save picture, q = quit")

    fails, last_print, top_on = 0, 0.0, args.top
    measuring, measure_frames, measured_txt = None, 0, None     # m key: averaging over several pictures
    while True:
        ok, frame = cap.read()
        if not ok:
            fails += 1
            if fails > 100:
                print("The camera stopped sending images.")
                break
            continue
        fails = 0
        if np.any(dist != 0):                       # remove the lens distortion first
            frame = cv2.undistort(frame, K, dist)
        raw = frame.copy()                          # clean copy for the ring search (before drawing on it)
        found = detect(raw)
        info, top = None, None
        if found:
            name, corners, ids = found
            cv2.aruco.drawDetectedMarkers(frame, corners, ids)      # green outline + id
            for c, marker_id in zip(corners, ids[:, 0]):
                pose = marker_pose(c, args.size, K, NO_DISTORTION)
                if pose is None:
                    continue
                rvec, tvec = pose
                cv2.drawFrameAxes(frame, K, NO_DISTORTION, rvec, tvec, 0.75 * args.size, 3)   # the arrows
                d = describe(rvec, tvec)
                corner = c.reshape(4, 2)
                tx, ty = int(corner[:, 0].min()), int(corner[:, 1].max()) + 22
                cv2.putText(frame, f"id {marker_id}: {d['distance'] / 10:.1f} cm", (tx, ty),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
                if info is None:
                    side_px = np.mean(np.linalg.norm(corner - np.roll(corner, 1, axis=0), axis=1))
                    info = dict(d, id=int(marker_id), dict=name, side_px=side_px, rvec=rvec, tvec=tvec)
        if info:
            turn = (f"faces {abs(info['faces_right']):.0f} deg {'right' if info['faces_right'] >= 0 else 'left'}, "
                    f"{abs(info['faces_up']):.0f} deg {'up' if info['faces_up'] >= 0 else 'down'}, "
                    f"rotated {info['rotation']:+.0f} deg")
            if info["side_px"] < 60:   # small in the picture -> two mirror poses fit almost equally well
                turn += " (far: may flip)"
            lines = [f"{info['dict']} id {info['id']}   distance {info['distance']:.0f} mm", turn]

            # ring on the same surface as the marker
            ring, top = locate_ring(raw, info["rvec"], info["tvec"], K, args.size, args.range)
            if ring:
                draw_ring(frame, ring, info["rvec"], info["tvec"], K)
                hole = "?" if ring["d_in"] is None else f"{ring['d_in']:.0f}"
                ring_txt = (f"ring: {ring['x']:+.0f} mm red, {ring['y']:+.0f} mm green "
                            f"= {ring['from_marker']:.0f} mm from marker")
                ring_txt2 = (f"ring: {ring['camera_distance']:.0f} mm from camera, "
                             f"diameter {ring['d_out']:.0f} mm, hole {hole} mm")
                lines += [ring_txt, ring_txt2]
                if measuring is not None:
                    measuring.append((ring["x"], ring["y"], ring["camera_distance"], ring["d_out"],
                                      ring["d_in"] if ring["d_in"] is not None else np.nan))
            else:
                lines.append("ring: not found (must lie on the same surface as the marker)")

            if time.time() - last_print > 1.0:
                x, y, z = info["xyz"]
                print(f"id {info['id']}: distance {info['distance']:.1f} mm  (right {x:.1f}, down {y:.1f}, "
                      f"ahead {z:.1f} mm)  {turn}")
                if ring:
                    print(f"      {ring_txt}\n      {ring_txt2}")
                last_print = time.time()
        else:
            lines = ["no marker"]
        if measuring is not None:
            measure_frames += 1
            lines.append(f"measuring {len(measuring)}/{MEASURE_PICTURES} - keep everything still")
            if len(measuring) >= MEASURE_PICTURES or measure_frames > 6 * MEASURE_PICTURES:
                measured_txt = report_measurement(measuring)
                measuring = None
        for i, txt in enumerate(lines):
            cv2.putText(frame, txt, (10, 25 + 24 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                        (0, 255, 0) if info else (0, 0, 255), 2)
        if measured_txt:
            cv2.putText(frame, measured_txt, (10, h - 36), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2)
        cv2.putText(frame, f"f = {K[0, 0]:.0f} px ({source})", (10, h - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                    (255, 255, 255), 1)
        if top_on:
            show_top(top if info else None, args.size, args.range)
        cv2.imshow("ArUco  (m = measure, t = top view, s = save, q = quit)", frame)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("m"):
            measuring, measure_frames = [], 0
            print(f"Measuring the ring over {MEASURE_PICTURES} pictures - keep the camera, marker and ring still ...")
        if key == ord("t"):
            top_on = not top_on
            if not top_on:
                try:
                    cv2.destroyWindow(TOP_WINDOW)
                except cv2.error:
                    pass
        if key == ord("s"):
            cv2.imwrite(os.path.join(HERE, "aruco_snapshot.png"), frame)
            print("Saved aruco_snapshot.png")
        if key in (ord("q"), 27):
            break
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
