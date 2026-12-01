"""Detect table rings and guide the stylus into their centers. See README.md."""
import argparse
import json
import math
import os
import time

os.environ.setdefault("OPENCV_LOG_LEVEL", "SILENT")
os.environ.setdefault("OPENCV_VIDEOIO_MSMF_ENABLE_HW_TRANSFORMS", "0")

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))

import vision

TABLE_Z_MM = 0.0
CAMERA_ROLL_DEG = 0
LOOK_Q234 = (30.0, -100.0, -90.0)
SAFE_JOINT_LIMITS = np.array([[-90, 90], [-100, 100], [-125, 125], [-110, 110]], float)
BLOCKED_DEG = 4.0
SCAN_Q1_DEG = [-75, -50, -25, 0, 25, 50, 75]
CHECK_Q1_DEG = [-15, -7, 0, 7, 15]
PICTURES_PER_VIEW = 3
SETTLE_S = 0.5
AREA_FORWARD_MM = (40.0, 300.0)
AREA_SIDEWAYS_MM = (-170.0, 170.0)
TOP_PX_PER_MM = 2.0
RING_MIN_MM, RING_MAX_MM = 12.0, 90.0
MIN_RING_DISTANCE_MM = 70.0
MERGE_MM = 20.0
MIN_SEEN = 2
CLOSE_PITCHES_DEG = [-90, -75, -60]
CLOSE_DISTANCES_MM = [100, 85, 120, 150]
CENTER_TOL_MM = 2.0
CENTER_TRIES = 3
FINE_TOL_DEG = 0.4
CORRECTION_VERSION = 2
PITCHES_DEG = [-90, -80, -70, -60, -50, -40]
POINT_HEIGHT_MM = 5.0
POINT_ABOVE_TAUGHT_MM = 1.5
HIGH_MM = 100.0
MIN_VERTICAL_MM = 30.0
REACH_MARGIN_MM = 4.0
STEP_MM = 2.0
HOLD_S = 1.0
SPEED_SLOW = 0.05
SMOOTH_JOINT_DEG_S = 60.0
APPROACH_MM_S = 70.0
APPROACH_DROP_MM = 40.0
WATCH_MM = 15.0
SLOW_END = 3.0
LIFT_MM, LIFT_MM_S = 40.0, 60.0
SETTLE_DEG_S = 8.0
FINAL_DEG_S = 6.0
STREAM_HZ = 30.0
SPEED_FLOOR_DEG_S = 4.0
LAG_TIME_S = 0.15
LAG_OK_MM = 1.5
EXTRA_Z_MM = 2.0
MAX_WAIT_S = 2.0
AIM_ERROR_MM = 5.0
CONTACT_READINGS = 3
CONTACT_PROGRESS_MM = 1.0
CONTACT_MM = 3.0
RETRY_MM = 3.0
FINISH_ROUNDS = 4
FINISH_TOL_MM = 0.6
FINISH_XY_MM = 5.0
FINISH_Z_MM = 2.5
STYLUS_DIAMETER_MM = 5.0
MARKER_SIZE_MM = 40.0
CORRECTION_FILE = os.path.join(HERE, "ring_correction.json")
TEACH_Q1_DEG = [-25, 0, 25]
TEACH_BELOW_TABLE_MM = 60.0
D1, A2, A3, A4 = 50.0, 93.0, 93.0, 50.0
CAM_IN_4 = np.array([-15.0, 45.0, 0.0])
JOINT_LIMITS = np.array([[-90, 90], [-180, 180], [-140, 140], [-140, 140]], float)
R_5C_UPRIGHT = np.array([[0.0, 0.0, 1.0],
                         [0.0, -1.0, 0.0],
                         [1.0, 0.0, 0.0]])
SHOW = True
LOG_DIR = None

class Abort(Exception):
    pass

class RobotProblem(Exception):
    pass

class Contact(RobotProblem):
    def __init__(self, z):
        super().__init__(f"the stylus stopped at z = {z:.1f} mm")
        self.z = z

SERVO_ERRORS = {1: "input voltage", 2: "angle limit", 4: "OVERHEATING", 8: "range", 16: "checksum",
                32: "OVERLOAD (it was pushing against something and switched itself off)", 64: "instruction"}

def explain_servo_error(e):
    text = str(e)
    if "error=" in text:
        try:
            code = int(text.split("error=")[1].split()[0].strip(",)"))
            servo = text.split("id=")[1].split(",")[0]
            bits = [m for b, m in SERVO_ERRORS.items() if code & b]
            if bits:
                return (f"Servo {servo} reports: {', '.join(bits)}.\n"
                        "   -> Turn the robot power OFF and ON again to reset it, and check that nothing is jammed.")
        except (IndexError, ValueError):
            pass
    return f"Cannot talk to the servos ({text}) - check the USB cable and the robot power."

def dh(theta, d, a, alpha):
    ct, st, ca, sa = math.cos(theta), math.sin(theta), math.cos(alpha), math.sin(alpha)
    return np.array([[ct, -st * ca, st * sa, a * ct], [st, ct * ca, -ct * sa, a * st],
                     [0, sa, ca, d], [0, 0, 0, 1.0]])

def fk(q_deg):
    """Return base-to-stylus and base-to-camera transforms; degrees and millimeters."""
    q1, q2, q3, q4 = np.radians(q_deg)
    T04 = dh(q1, D1, 0, math.pi / 2) @ dh(q2 + math.pi / 2, 0, A2, 0) @ dh(q3, 0, A3, 0) @ dh(q4, 0, A4, 0)
    T45 = np.eye(4)
    T45[:3, 3] = CAM_IN_4
    return T04, T04 @ T45

def ik(p, pitch_deg, limits=JOINT_LIMITS, min_z=None):
    """Return elbow-up joint angles, or None if the target violates reach or limits."""
    x, y, z = p
    if z < (TABLE_Z_MM + 1.0 if min_z is None else min_z):
        return None
    pitch = math.radians(pitch_deg)
    q1 = math.atan2(y, x)
    rw = math.hypot(x, y) - A4 * math.cos(pitch)
    zw = z - A4 * math.sin(pitch) - D1
    c3 = (rw ** 2 + zw ** 2 - A2 ** 2 - A3 ** 2) / (2 * A2 * A3)
    if abs(c3) > 1:
        return None
    s3 = -math.sqrt(1 - c3 ** 2)
    th3 = math.atan2(s3, c3)
    th2 = math.atan2(zw, rw) - math.atan2(A3 * s3, A2 + A3 * c3)
    th4 = pitch - th2 - th3
    q = np.degrees([q1, th2 - math.pi / 2, th3, th4])
    q = (q + 180.0) % 360.0 - 180.0
    if np.any(q < limits[:, 0]) or np.any(q > limits[:, 1]):
        return None
    return q

def tool_rotation(phi, pitch_deg):
    th = math.radians(pitch_deg)
    x4 = np.array([math.cos(phi) * math.cos(th), math.sin(phi) * math.cos(th), math.sin(th)])
    z4 = np.array([math.sin(phi), -math.cos(phi), 0.0])
    return np.column_stack([x4, np.cross(z4, x4), z4])

def camera_pose(q_deg, roll_deg=None):
    roll = math.radians(CAMERA_ROLL_DEG if roll_deg is None else roll_deg)
    Rz = np.array([[math.cos(roll), -math.sin(roll), 0], [math.sin(roll), math.cos(roll), 0], [0, 0, 1]])
    T05 = fk(q_deg)[1]
    return T05[:3, :3] @ R_5C_UPRIGHT @ Rz, T05[:3, 3].copy()

def min_jerk(tau):
    tau = min(max(tau, 0.0), 1.0)
    return tau ** 3 * (10 - 15 * tau + 6 * tau ** 2)

AX_DEG_S_PER_UNIT = 0.111 * 6

class SyncWriter:
    def __init__(self, robot):
        import dynamixel_sdk as dxl
        self.dxl, self.robot = dxl, robot
        self.group = dxl.GroupSyncWrite(robot.port_handler, robot.packet_handler, robot.ADDR_MX_GOAL_POSITION, 4)

    def write(self, q_deg, speed_frac):
        r, g = self.robot, self.group
        g.clearParam()
        for i, dxl_id in enumerate(r.motor_ids):
            ticks = int(np.clip(round((q_deg[i] + r.joint_offsets[i]) / r.DEG_PER_TICK), 0, 1023))
            spd = int(np.clip(round(speed_frac[i] * 1023), 1, 1023))
            g.addParam(dxl_id, [ticks & 0xFF, ticks >> 8, spd & 0xFF, spd >> 8])
        if g.txPacket() != self.dxl.COMM_SUCCESS:
            raise IOError("sync write failed")

class Arm:
    def __init__(self, robot):
        self.robot = robot
        lim = np.asarray(getattr(robot, "joint_limits", JOINT_LIMITS), float)
        self.limits = np.column_stack([np.maximum(lim[:, 0], SAFE_JOINT_LIMITS[:, 0]),
                                       np.minimum(lim[:, 1], SAFE_JOINT_LIMITS[:, 1])])
        self.bias = np.zeros(4)
        self.goal = None
        self.aim_error = 0.0
        self.sag = SagModel()
        self.at_rest = None
        self.read_s = 0.03
        self.dt = 1.0 / STREAM_HZ
        self.sync = None
        if hasattr(robot, "port_handler"):
            try:
                self.sync = SyncWriter(robot)
            except Exception as e:
                print(f"(sync write not available - smooth moves use move_j instead: {e})")

    def q(self):
        last = None
        for _ in range(3):
            try:
                return np.asarray(self.robot.read_joint_angles(), float)
            except Exception as e:
                last = e
                time.sleep(0.05)
        raise RobotProblem(explain_servo_error(last))

    def clip(self, q):
        return np.clip(np.asarray(q, float), self.limits[:, 0], self.limits[:, 1])

    def send(self, q, speed):
        try:
            self.robot.set_speed([speed] * 4)
            self.robot.move_j(*self.clip(q), wait=False)
            self.goal = self.clip(q)
        except (IOError, OSError) as e:
            raise RobotProblem(explain_servo_error(e))

    def setpoint(self, q, vel_deg_s):
        v = np.maximum(np.abs(vel_deg_s) * 1.25, SPEED_FLOOR_DEG_S)
        frac = np.clip(v / (1023 * AX_DEG_S_PER_UNIT), 0.003, 1.0)
        try:
            if self.sync is not None:
                self.sync.write(self.clip(q), frac)
            else:
                self.robot.set_speed(list(frac))
                self.robot.move_j(*self.clip(q), wait=False)
            self.goal = self.clip(q)
        except (IOError, OSError) as e:
            raise RobotProblem(explain_servo_error(e))

    def play(self, q_of_t, T, watch_tol=None, check=None):
        end = T if callable(T) else (lambda: T)
        t0 = time.time()
        goal, k = q_of_t(0.0), 0
        while True:
            t = time.time() - t0
            if t >= end() - 1e-3:
                break
            k += 1
            do_check = check is not None and k % 3 == 0
            do_watch = bool(watch_tol) and k % 6 == 0
            reading = do_check or do_watch
            t_next = min(t + self.dt + (self.read_s if reading else 0.0), end())
            q_next = q_of_t(t_next)
            w = time.time()
            self.setpoint(q_next, (q_next - goal) / max(t_next - t, 1e-3))
            took = time.time() - w
            if took > 0.6 * self.dt:
                self.dt = min(0.2, took / 0.6)
            goal = q_next
            if reading:
                w = time.time()
                cur = self.q()
                self.read_s = 0.7 * self.read_s + 0.3 * min(time.time() - w, 0.3)
                now = time.time() - t0
                if do_watch:
                    lag = np.abs(cur - q_of_t(now))
                    if np.max(lag) > watch_tol:
                        self.setpoint(cur, np.full(4, 10.0))
                        j = int(np.argmax(lag))
                        raise RobotProblem(f"Joint {j + 1} can't follow (stuck near {cur[j]:.0f} deg) - something is "
                                           f"in the way or the arm cannot bend that far.")
                if do_check:
                    check(cur, now)
            pause = t0 + t_next - time.time()
            if pause > 0:
                time.sleep(pause)
        self.setpoint(q_of_t(end()), np.full(4, FINAL_DEG_S))

    def smooth_move(self, q, vmax=SMOOTH_JOINT_DEG_S, tol=2.5, timeout=6.0):
        q = self.clip(q)
        q0 = self.q()
        if self.goal is not None and np.max(np.abs(self.goal - q0)) < 6.0:
            q0 = self.goal.copy()
        dq = q - q0
        T = max(0.4, 1.875 * float(np.max(np.abs(dq))) / vmax)
        self.play(lambda t: q0 + dq * min_jerk(t / T), T, watch_tol=8.0)
        return self.wait(q, tol, timeout)

    def follow(self, path, length, v_mm_s, min_z=None, bias=None, watch=None):
        """Stream a Cartesian path; monitor descent and stop if contact is inferred."""
        T = max(0.4, 1.875 * length / v_mm_s)
        floor = (TABLE_Z_MM + 1.0 if min_z is None else min_z) - EXTRA_Z_MM
        if any(ik(*path(f), self.limits, min_z) is None for f in np.linspace(0, 1, int(length / STEP_MM) + 2)):
            raise RobotProblem("this path is out of reach")
        if bias is None:
            bias = lambda q, f: np.zeros(4)
        last = [ik(*path(0.0), self.limits, min_z)]
        self.aim_error = 0.0
        clock = {"lost": 0.0, "t": 0.0}
        deeper = {"want": 0.0, "used": 0.0, "t": 0.0}

        def f_of_t(t):
            return min_jerk((t - clock["lost"]) / T)

        def q_of_t(t):
            step = 4.0 * max(0.0, t - deeper["t"])
            deeper["used"] += float(np.clip(deeper["want"] - deeper["used"], -step, step))
            deeper["t"] = max(deeper["t"], t)
            f = f_of_t(t)
            p, pitch = path(f)
            q = ik(p + [0.0, 0.0, deeper["used"]], pitch, self.limits, floor)
            if q is not None:
                last[0] = q
            return last[0] + bias(last[0], f)
        high, smallest = [], [np.inf]

        def check(cur, t):
            since, clock["t"] = t - clock["t"], t
            want, pitch = path(f_of_t(max(t - LAG_TIME_S, 0.0)))
            if want[2] > watch + WATCH_MM:
                return
            tip = fk(cur)[0][:3, 3]
            gap = tip[2] - want[2]
            smallest[0] = min(smallest[0], gap)
            self.aim_error = float(np.clip(smallest[0], 0.0, AIM_ERROR_MM))
            behind = gap - self.aim_error
            moving = t - clock["lost"] < T
            if behind > LAG_OK_MM and moving and clock["lost"] < MAX_WAIT_S:
                clock["lost"] += since
            if abs(behind) > LAG_OK_MM and moving:
                deeper["want"] = float(np.clip(deeper["want"] - np.clip(0.4 * behind, -0.5, 0.5), -EXTRA_Z_MM, 1.0))
            if behind > LAG_OK_MM and deeper["want"] <= 0.1 - EXTRA_Z_MM:
                high.append(tip[2])
            else:
                high.clear()
            n_ = CONTACT_READINGS
            if len(high) >= n_ and high[-n_] - high[-1] < CONTACT_PROGRESS_MM:
                self.hold_here(cur, pitch, bias(cur, 1.0))
                raise Contact(float(tip[2]))
        self.play(q_of_t, lambda: T + clock["lost"], 8.0, check if watch is not None else None)
        if watch is not None:
            return True
        return self.wait(ik(*path(1.0), self.limits, -1e9), 2.5, 5.0)

    def smooth_line(self, p0, p1, pitch, v_mm_s, min_z=None, bias=None):
        p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
        return self.follow(lambda f: (p0 + (p1 - p0) * f, pitch), float(np.linalg.norm(p1 - p0)), v_mm_s, min_z, bias)

    def hold_here(self, cur, pitch, bias):
        tip = fk(cur)[0][:3, 3]
        q_up = ik(tip + [0.0, 0.0, 1.0], pitch, self.limits, -1e9)
        self.setpoint((cur if q_up is None else q_up) + bias, np.full(4, 10.0))

    def still(self, max_s=1.5):
        end = time.time() + max_s
        got = [self.q()]
        while time.time() < end:
            time.sleep(0.06)
            got.append(self.q())
            if np.max(np.abs(got[-1] - got[-2])) < 0.3:
                got.append(self.q())
                self.at_rest = np.mean(got[-3:], axis=0)
                return self.at_rest
        self.at_rest = np.mean(got[-2:], axis=0)
        return self.at_rest

    def finish(self, target, pitch, bias, min_z):
        target = np.asarray(target, float)
        fix = np.zeros(3)
        if self.goal is not None:
            fix = fk(self.goal - bias)[0][:3, 3] - target
        tip = fk(self.still())[0][:3, 3]
        for _ in range(FINISH_ROUNDS):
            err = target - tip
            side_ok = math.hypot(err[0], err[1]) < FINISH_TOL_MM
            high_ok = -1.5 <= err[2] <= 0.7
            if side_ok and high_ok:
                break
            corr = 0.7 * err
            if high_ok:
                corr[2] = 0.0
            if side_ok or not high_ok:
                corr[:2] = 0.0
            low = FINISH_Z_MM + self.aim_error
            fix = np.clip(fix + corr, [-FINISH_XY_MM, -FINISH_XY_MM, -low],
                          [FINISH_XY_MM, FINISH_XY_MM, FINISH_Z_MM + AIM_ERROR_MM])
            q = ik(target + fix, pitch, self.limits, -1e9)
            if q is None:
                break
            self.glide(q + bias)
            tip = fk(self.still())[0][:3, 3]
        if tip[2] - target[2] > CONTACT_MM:
            self.hold_here(self.q(), pitch, bias)
            raise Contact(float(tip[2]))
        return tip

    def settle(self, q, tol=FINE_TOL_DEG, rounds=4):
        q = np.asarray(q, float)
        cmd, best = q.copy(), None
        for i in range(rounds + 1):
            cur = self.still()
            err = q - cur
            worst = float(np.max(np.abs(err)))
            if best is None or worst < best[0]:
                best = (worst, cmd.copy())
            if worst < tol or i == rounds:
                break
            cmd = np.clip(cmd + err, q - 4.0, q + 4.0)
            self.glide(cmd)
        if best[0] > 2.0:
            self.send(cur + self.bias, SPEED_SLOW)
            self.bias = np.zeros(4)
            return False
        if not np.array_equal(best[1], cmd):
            self.glide(best[1])
        self.bias = best[1] - q
        return best[0] < tol

    def glide(self, q):
        q = self.clip(q)
        q0 = self.goal if self.goal is not None else self.q()
        dq = q - q0
        T = max(0.25, 1.875 * float(np.max(np.abs(dq))) / SETTLE_DEG_S)
        self.play(lambda t: q0 + dq * min_jerk(t / T), T)

    def wait(self, q, tol=2.5, timeout=10.0):
        q = np.asarray(q, float)
        end = time.time() + timeout
        cur = self.q()
        best, last_progress = float(np.max(np.abs(cur - q))), time.time()
        while time.time() < end:
            if np.all(np.abs(cur - q) < tol):
                return True
            time.sleep(0.05)
            cur = self.q()
            remaining = float(np.max(np.abs(cur - q)))
            if remaining < best - 0.5:
                best, last_progress = remaining, time.time()
            elif time.time() - last_progress > 0.6:
                break
        if np.all(np.abs(cur - q) < tol):
            return True
        err = cur - q
        if np.any(np.abs(err) > BLOCKED_DEG):
            j = int(np.argmax(np.abs(err)))
            self.send(cur, SPEED_SLOW)
            raise RobotProblem(f"Joint {j + 1} got stuck at {cur[j]:.0f} deg (it was told {q[j]:.0f} deg) - something "
                               f"is in the way or the arm cannot bend that far.\n   -> Make the range of joint {j + 1} "
                               f"in SAFE_JOINT_LIMITS smaller (or change LOOK_Q234), then run again.")
        return False

class Eye:
    def __init__(self):
        index, driver, how = vision.find_robot_camera()
        print(f"Robot camera: number {index} with {driver.upper()} ({how})")
        self.cap = vision.open_camera(index, driver)
        if self.cap is None:
            raise RuntimeError("The robot camera sends no pictures - is the robot switched on? (see vision.py)")
        frame = None
        while frame is None:
            _ok, frame = self.cap.read()
        self.h, self.w = frame.shape[:2]
        self.K, self.dist, source = vision.load_intrinsics(self.w, self.h, "robot")
        print(f"Camera calibration: f = {self.K[0, 0]:.0f} px ({source})")
        if source.startswith("GUESSED"):
            print("WARNING: the camera is not calibrated - run calibrate_focal.py first, positions will be off.")

    def grab(self, n=1, settle=SETTLE_S):
        time.sleep(settle)
        for _ in range(15):
            t = time.time()
            self.cap.read()
            if time.time() - t > 0.02:
                break
        out = []
        while len(out) < n:
            ok, f = self.cap.read()
            if ok and f is not None:
                out.append(cv2.undistort(f, self.K, self.dist) if np.any(self.dist != 0) else f)
        return out

    def close(self):
        self.cap.release()

def table_view(img, q, K, roll=None):
    R0c, o = camera_pose(q, roll)
    phi = math.radians(q[0])
    u = np.array([math.cos(phi), math.sin(phi), 0.0])
    v = np.array([-math.sin(phi), math.cos(phi), 0.0])
    p0 = np.array([0.0, 0.0, TABLE_Z_MM])
    Rc0 = R0c.T
    cols = [Rc0 @ u, Rc0 @ v, Rc0 @ (p0 - o)]
    G = K @ np.column_stack(cols)
    k = TOP_PX_PER_MM
    a_max, b_max = AREA_FORWARD_MM[1], AREA_SIDEWAYS_MM[1]
    S = np.array([[0, -k, k * b_max], [-k, 0, k * a_max], [0, 0, 1]])
    size = (int(k * (AREA_SIDEWAYS_MM[1] - AREA_SIDEWAYS_MM[0])), int(k * (AREA_FORWARD_MM[1] - AREA_FORWARD_MM[0])))
    top = cv2.warpPerspective(img, S @ np.linalg.inv(G), size, borderMode=cv2.BORDER_CONSTANT,
                              borderValue=(255, 255, 255))
    bs = b_max - np.arange(size[0]) / k
    as_ = a_max - np.arange(size[1]) / k
    depth = as_[:, None] * cols[0][2] + bs[None, :] * cols[1][2] + cols[2][2]
    top[depth < 30] = 255

    def to_robot(cx, cy):
        a, b = a_max - cy / k, b_max - cx / k
        return a * u[:2] + b * v[:2]
    return top, to_robot

def rings_in_picture(img, q, K, roll=None):
    top, to_robot = table_view(img, q, K, roll)
    rings, _bw = vision.find_rings(top, TOP_PX_PER_MM, RING_MIN_MM, RING_MAX_MM)
    out = []
    for cx, cy, r_out, r_in in rings:
        x, y = to_robot(cx, cy)
        if math.hypot(x, y) < MIN_RING_DISTANCE_MM:
            continue
        out.append({"x": float(x), "y": float(y), "d_out": 2 * r_out / TOP_PX_PER_MM,
                    "d_in": None if r_in is None else 2 * r_in / TOP_PX_PER_MM})
    return out, top

def merge(detections):
    groups = []
    for d in detections:
        for g in groups:
            if math.hypot(d["x"] - g["x"], d["y"] - g["y"]) < MERGE_MM:
                g["members"].append(d)
                g["x"] = float(np.mean([m["x"] for m in g["members"]]))
                g["y"] = float(np.mean([m["y"] for m in g["members"]]))
                break
        else:
            groups.append({"x": d["x"], "y": d["y"], "members": [d]})
    rings = []
    for g in groups:
        if len(g["members"]) < MIN_SEEN:
            continue
        m = g["members"]
        d_in = [x["d_in"] for x in m if x["d_in"] is not None]
        rings.append({"x": float(np.median([x["x"] for x in m])), "y": float(np.median([x["y"] for x in m])),
                      "d_out": float(np.median([x["d_out"] for x in m])),
                      "d_in": float(np.median(d_in)) if d_in else None, "seen": len(m)})
    rings.sort(key=lambda r: math.atan2(r["y"], r["x"]))
    return rings

def draw_rings_on_picture(img, rings, q, K, color=(255, 0, 255)):
    R0c, o = camera_pose(q)
    t = np.linspace(0, 2 * np.pi, 60)
    for r in rings:
        pts = np.column_stack([r["x"] + r["d_out"] / 2 * np.cos(t), r["y"] + r["d_out"] / 2 * np.sin(t),
                               np.full_like(t, TABLE_Z_MM)])
        pc = (pts - o) @ R0c
        if np.any(pc[:, 2] <= 1):
            continue
        px, _ = cv2.projectPoints(pc, np.zeros(3), np.zeros(3), K, np.zeros(5))
        cv2.polylines(img, [np.int32(px.reshape(-1, 2))], True, color, 2)
        c = px.reshape(-1, 2).mean(axis=0)
        cv2.putText(img, f"({r['x']:.0f}, {r['y']:.0f})", (int(c[0]) + 10, int(c[1])), cv2.FONT_HERSHEY_SIMPLEX,
                    0.5, color, 2)
    return img

def draw_map(rings, heading_deg=None, done=()):
    size, scale = 560, 1.1
    c = np.array([size // 2, size // 2 + 60])
    img = np.full((size, size, 3), 255, np.uint8)
    to_px = lambda x, y: (int(c[0] - y * scale), int(c[1] - x * scale))
    cv2.circle(img, tuple(c), int(190 * scale), (220, 220, 220), 1)
    cv2.circle(img, tuple(c), int(MIN_RING_DISTANCE_MM * scale), (220, 220, 220), 1)
    cv2.putText(img, "approx. reach", to_px(195, -60), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (160, 160, 160), 1)
    cv2.circle(img, tuple(c), int(25 * scale), (80, 80, 80), -1)
    cv2.arrowedLine(img, tuple(c), to_px(60, 0), (0, 0, 255), 2)
    cv2.arrowedLine(img, tuple(c), to_px(0, 60), (0, 160, 0), 2)
    if heading_deg is not None:
        h = math.radians(heading_deg)
        cv2.line(img, tuple(c), to_px(250 * math.cos(h), 250 * math.sin(h)), (255, 160, 0), 1)
    for i, r in enumerate(rings):
        col = (0, 170, 0) if r.get("reachable") else (0, 0, 220)
        if i in done:
            col = (200, 120, 0)
        cv2.circle(img, to_px(r["x"], r["y"]), max(3, int(r["d_out"] / 2 * scale)), col, 2)
        cv2.putText(img, str(i + 1), to_px(r["x"] + 8, r["y"] - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.6, col, 2)
    cv2.putText(img, "green = reachable, red = out of reach, blue = done", (8, size - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (90, 90, 90), 1)
    return img

_saved = [0]

def show(name, img):
    if LOG_DIR:
        _saved[0] += 1
        cv2.imwrite(os.path.join(LOG_DIR, f"{_saved[0]:03d}_{name.split()[0]}.png"), img)
    if SHOW:
        cv2.imshow(name, img)
        if (cv2.waitKey(1) & 0xFF) in (ord("q"), 27):
            raise Abort()

def plan_point(arm, xy, z=None):
    """Find a reachable pitch and vertical approach for a target in millimeters."""
    if math.hypot(*xy) < MIN_RING_DISTANCE_MM:
        return None
    z = TABLE_Z_MM + POINT_HEIGHT_MM if z is None else z
    min_z = min(TABLE_Z_MM + 1.0, z - 1.0)
    target = np.array([xy[0], xy[1], z])
    up = np.array([0.0, 0.0, 1.0])
    out = np.array([xy[0], xy[1], 0.0]) / math.hypot(*xy) * REACH_MARGIN_MM
    for pitch in PITCHES_DEG:
        qs = []
        for s in np.arange(0.0, HIGH_MM + 1e-9, STEP_MM):
            p = target + s * up
            q = ik(p, pitch, arm.limits, min_z)
            if q is None or ik(p + out, pitch, arm.limits, min_z) is None or ik(p - out, pitch, arm.limits, min_z) is None:
                break
            qs.append(q)
        length = (len(qs) - 1) * STEP_MM
        if qs and length >= MIN_VERTICAL_MM:
            return {"pitch": pitch, "target": target, "q_top": qs[-1], "min_z": min_z}
    return None

def bezier(p0, c1, c2, p3, u):
    return (1 - u) ** 3 * p0 + 3 * (1 - u) ** 2 * u * c1 + 3 * (1 - u) * u ** 2 * c2 + u ** 3 * p3

def approach_path(q_start, target, pitch):
    p0 = fk(q_start)[0][:3, 3]
    pitch0 = q_start[1] + 90.0 + q_start[2] + q_start[3]
    target = np.asarray(target, float)
    drop = min(APPROACH_DROP_MM, max(0.0, 0.6 * (p0[2] - target[2])))
    c2 = target + [0.0, 0.0, drop]
    c1 = p0 + 0.5 * (c2 - p0)
    us = np.linspace(0.0, 1.0, 401)
    pts = np.array([bezier(p0, c1, c2, target, u) for u in us])
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    togo = np.concatenate([np.cumsum(seg[::-1])[::-1], [0.0]])
    x = np.clip((WATCH_MM + 20.0 - togo) / 20.0, 0.0, 1.0)
    weight = 1.0 + (SLOW_END - 1.0) * x * x * (3.0 - 2.0 * x)
    cum = np.concatenate([[0.0], np.cumsum(seg * (weight[:-1] + weight[1:]) / 2.0)])

    def path(f):
        u = float(np.interp(f * cum[-1], cum, us))
        return bezier(p0, c1, c2, target, u), pitch0 + (pitch - pitch0) * min_jerk(f)
    return path, float(cum[-1])

def gravity_levers(q):
    q1, q2, q3, q4 = np.radians(q)
    T1 = dh(q1, D1, 0, math.pi / 2)
    T2 = T1 @ dh(q2 + math.pi / 2, 0, A2, 0)
    T3 = T2 @ dh(q3, 0, A3, 0)
    T4 = T3 @ dh(q4, 0, A4, 0)
    shoulder, elbow, wrist, tip = T1[:3, 3], T2[:3, 3], T3[:3, 3], T4[:3, 3]
    cam = (T4 @ np.append(CAM_IN_4, 1.0))[:3]
    out = np.array([math.cos(q1), math.sin(q1), 0.0])
    parts = [((shoulder + elbow) / 2, 0.3, 1), (elbow, 1.0, 1), ((elbow + wrist) / 2, 0.3, 2), (wrist, 1.0, 2),
             ((wrist + tip) / 2, 0.3, 3), (cam, 1.0, 3)]
    pivots = [None, shoulder, elbow, wrist]
    lev = np.zeros(4)
    for j in (1, 2, 3):
        lev[j] = sum(m * (p - pivots[j]) @ out for p, m, k in parts if k >= j)
    return lev

class SagModel:
    def __init__(self):
        self.bl = np.zeros(4)
        self.ll = np.full(4, 30.0 ** 2)

    def add(self, q_cmd, q_meas):
        b = np.clip(np.asarray(q_cmd, float) - np.asarray(q_meas, float), -4.0, 4.0)
        lev = gravity_levers(q_meas)
        self.bl[1:] += b[1:] * lev[1:]
        self.ll[1:] += lev[1:] ** 2

    def __call__(self, q):
        return np.clip(self.bl / self.ll * gravity_levers(q), -4.0, 4.0)

def approach(arm, plan, target, bias, watch=None):
    start = arm.goal if arm.goal is not None else arm.q()
    path, length = approach_path(start, target, plan["pitch"])
    try:
        return arm.follow(path, length, APPROACH_MM_S, plan["min_z"], bias, watch)
    except RobotProblem as e:
        if "out of reach" not in str(e):
            raise
    arm.smooth_move(plan["q_top"])
    path, length = approach_path(arm.goal, target, plan["pitch"])
    return arm.follow(path, length, APPROACH_MM_S, plan["min_z"], bias, watch)

def point_into(arm, plan, paper_z=None, hole_mm=None):
    target, pitch, min_z = plan["target"], plan["pitch"], plan["min_z"]
    q_meas = arm.still()
    arm.sag.add(q_meas if arm.goal is None else arm.goal, q_meas)
    sag = arm.sag
    first, blend = None, True
    for attempt in (1, 2):
        try:
            ramp = (lambda q, f: sag(q) * min_jerk(min(1.0, 2.0 * f))) if blend else (lambda q, f: sag(q))
            approach(arm, plan, target, ramp, watch=target[2])
            tip = arm.finish(target, pitch, sag(ik(target, pitch, arm.limits, -1e9)), min_z)
            if abs(tip[2] - target[2]) < 1.5:
                arm.sag.add(arm.goal, arm.at_rest)
            print("   reached the target height" + (" on the 2nd try (the 1st time a servo just hesitated)"
                                                    if attempt == 2 else "")
                  + (f"  (tip {abs(tip[2] - target[2]):.1f} mm {'above' if tip[2] > target[2] else 'below'} it)"
                     if abs(tip[2] - target[2]) >= 0.5 else ""))
            break
        except Contact as c:
            if attempt == 2:
                report_stop(c.z, first, target, paper_z, hole_mm)
                break
            first, blend = c.z, False
            print(f"   the tip stopped going down {c.z - target[2]:.1f} mm above the target - lifting "
                  f"{RETRY_MM:.0f} mm and trying once more")
            here = fk(arm.still())[0][:3, 3]
            try:
                arm.smooth_line(here, here + [0.0, 0.0, RETRY_MM], pitch, LIFT_MM_S, min(min_z, here[2] - 1),
                                bias=lambda q, f: sag(q))
            except RobotProblem:
                break
        except RobotProblem as e:
            print(f"   did not get all the way down ({e})")
            break
    time.sleep(HOLD_S)
    lift_vertically(arm, pitch, sag, min_z)

def report_stop(z, first, target, paper_z, hole_mm=None):
    above = z - target[2]
    paper = TABLE_Z_MM if paper_z is None else paper_z
    twice = first is not None and abs(z - first) < 1.0
    print(f"   STOPPED {above:.1f} mm above the target, {z - paper:.1f} mm above the paper (as taught)"
          + (" - both tries at the same height, so it is resting on something" if twice else ""))
    if z - paper > 1.5:
        need = ("" if hole_mm is None else f" - with a {STYLUS_DIAMETER_MM:.0f} mm stylus in a {hole_mm:.0f} mm hole "
                f"it must come down within {(hole_mm - STYLUS_DIAMETER_MM) / 2:.1f} mm of the centre")
        print("   -> look where the tip is when it stops:\n"
              f"      * on top of the ring (is the ring about {z - paper:.0f} mm thick?): it came down off-centre. "
              f"Teach more rings (3-4, spread out){need}.\n"
              "      * on the paper: the taught depth is too deep - teach again, lowering until the stylus JUST "
              "touches the paper.\n"
              f"      * in the air, touching nothing: a servo didn't follow - raise EXTRA_Z_MM (now {EXTRA_Z_MM:.0f}) "
              "to 3-4 at the top of ring_task.py.")
    else:
        print("   -> it is at the paper: the target is below the paper. Teach again (lower until the stylus JUST "
              "touches the paper), or raise POINT_ABOVE_TAUGHT_MM.")

def lift_vertically(arm, pitch, sag=None, min_z=None):
    here = fk(arm.q())[0][:3, 3]
    top = here + [0.0, 0.0, LIFT_MM]
    low = min(here[2] - 1.0, TABLE_Z_MM + 1.0 if min_z is None else min_z)
    try:
        arm.smooth_line(here, top, pitch, LIFT_MM_S, low, bias=None if sag is None else (lambda q, f: sag(q)))
    except RobotProblem:
        q_top = ik(top, pitch, arm.limits, min_z=-1e9)
        if q_top is not None:
            arm.smooth_move(q_top)

def lift_to_safety(arm):
    try:
        q = arm.q()
        pitch = q[1] + 90.0 + q[2] + q[3]
        try:
            lift_vertically(arm, pitch, min_z=-1e9)
        except RobotProblem:
            pass
        arm.smooth_move([q[0], *LOOK_Q234])
    except Exception as e:
        print("Could not move to a safe pose:", e)

def scan(arm, eye, q1_list=None):
    detections = []
    for q1 in (q1_list or SCAN_Q1_DEG):
        q = [q1, *LOOK_Q234]
        arm.smooth_move(q)
        imgs = eye.grab(PICTURES_PER_VIEW)
        qm = arm.q()
        found = []
        for img in imgs:
            f, _top = rings_in_picture(img, qm, eye.K)
            found += f
        detections += found
        last = rings_in_picture(imgs[-1], qm, eye.K)[0]
        vis = draw_rings_on_picture(imgs[-1].copy(), last, qm, eye.K)
        cv2.putText(vis, f"scan: base {q1:+.0f} deg, {len(last)} ring(s)", (10, 25), cv2.FONT_HERSHEY_SIMPLEX,
                    0.7, (0, 255, 255), 2)
        show("robot camera", vis)
        show("map (robot in the middle)", draw_map(merge(detections), q1))
        print(f"  base {q1:+4.0f} deg: {len(last)} ring(s) in view")
    return merge(detections)

def image_centre_on_table(q):
    R0c, o = camera_pose(q)
    view = R0c[:, 2]
    if view[2] > -1e-6:
        return None
    return (o + (TABLE_Z_MM - o[2]) / view[2] * view)[:2]

def close_look(arm, eye, ring):
    cx, cy = ring.get("cam_x", ring["x"]), ring.get("cam_y", ring["y"])
    aim = np.array([cx, cy], float)
    for pitch in CLOSE_PITCHES_DEG:
        for d in CLOSE_DISTANCES_MM:
            if close_pose(arm, aim, pitch, d) is None:
                continue
            found, off = None, None
            for attempt in range(CENTER_TRIES):
                q = close_pose(arm, aim, pitch, d)
                if q is None:
                    break
                arm.smooth_move(q)
                imgs = eye.grab(5)
                qm = arm.q()
                ref = found if found is not None else (cx, cy)
                pts = []
                for img in imgs:
                    rs, _ = rings_in_picture(img, qm, eye.K)
                    near = [f for f in rs if math.hypot(f["x"] - ref[0], f["y"] - ref[1]) < 30]
                    if near:
                        best = min(near, key=lambda f: math.hypot(f["x"] - ref[0], f["y"] - ref[1]))
                        pts.append((best["x"], best["y"]))
                vis = imgs[-1].copy()
                if len(pts) < 2:
                    break
                found = tuple(float(v) for v in np.median(pts, axis=0))
                draw_rings_on_picture(vis, [dict(ring, x=found[0], y=found[1])], qm, eye.K, (0, 255, 0))
                cv2.drawMarker(vis, (int(eye.K[0, 2]), int(eye.K[1, 2])), (0, 255, 255), cv2.MARKER_CROSS, 20, 1)
                cv2.putText(vis, f"close-up ({d} mm, camera pitch {pitch} deg)", (10, 25), cv2.FONT_HERSHEY_SIMPLEX,
                            0.7, (0, 255, 255), 2)
                show("robot camera", vis)
                centre = image_centre_on_table(qm)
                if centre is None:
                    break
                off = np.array(found) - centre
                if np.linalg.norm(off) <= CENTER_TOL_MM:
                    break
                aim = aim + off
            if found is None:
                print("   ring not seen in the close-up - using the scan position")
                return None
            centred = "" if off is None else f", {np.linalg.norm(off):.1f} mm from the middle of the picture"
            print(f"   close-up: camera sees it at ({found[0]:.1f}, {found[1]:.1f}) mm  (moved "
                  f"{math.hypot(found[0] - cx, found[1] - cy):.1f} mm from the scan estimate{centred})")
            return found
    print("   no reachable close-up pose - using the scan position")
    return None

def close_pose(arm, aim, pitch, d):
    target = np.array([aim[0], aim[1], TABLE_Z_MM])
    R04 = tool_rotation(math.atan2(aim[1], aim[0]), pitch)
    cam = target - d * R04[:, 0]
    return ik(cam - R04 @ CAM_IN_4, pitch, arm.limits)

def run(arm, eye, point=True):
    corr, depth = load_correction()
    if depth is not None:
        depth += POINT_ABOVE_TAUGHT_MM
        print(f"The stylus will go down to z = {depth:.1f} mm ({POINT_ABOVE_TAUGHT_MM:.0f} mm above the taught depth)")
    print("1) Scanning ...")
    rings = scan(arm, eye)
    for r in rings:
        r["cam_x"], r["cam_y"] = r["x"], r["y"]
        r["x"], r["y"] = corrected((r["cam_x"], r["cam_y"]), corr)
        r["reachable"] = plan_point(arm, (r["x"], r["y"]), depth) is not None
    print(f"\n2) Found {len(rings)} ring(s):")
    for i, r in enumerate(rings):
        hole = "-" if r["d_in"] is None else f"{r['d_in']:.0f}"
        print(f"   {i + 1}: ({r['x']:6.1f}, {r['y']:6.1f}) mm, {math.hypot(r['x'], r['y']):5.0f} mm from the base, "
              f"diameter {r['d_out']:.0f} mm (hole {hole}), seen {r['seen']}x -> "
              f"{'REACHABLE' if r['reachable'] else 'out of reach'}")
    show("map (robot in the middle)", draw_map(rings))
    done = []
    if point:
        targets = [i for i, r in enumerate(rings) if r["reachable"]]
        if not targets:
            print("No ring the arm can reach.")
        for n, i in enumerate(targets):
            r = rings[i]
            print(f"\n3.{n + 1}) Ring {i + 1}:")
            better = close_look(arm, eye, r)
            if better:
                r["cam_x"], r["cam_y"] = better
                r["x"], r["y"] = corrected(better, corr)
            tx, ty = r["x"], r["y"]
            plan = plan_point(arm, (tx, ty), depth)
            if plan is None:
                print("   not reachable after all - skipped")
                continue
            note = "" if corr is None else f"  (camera saw ({r['cam_x']:.1f}, {r['cam_y']:.1f}), taught correction applied)"
            if r["d_in"] is not None:
                margin = (r["d_in"] - STYLUS_DIAMETER_MM) / 2
                print(f"   hole {r['d_in']:.0f} mm, stylus {STYLUS_DIAMETER_MM:.0f} mm -> it must land within {margin:.1f} mm "
                      "of the centre" + ("   (tight! a bigger hole is easier)" if margin < 4 else ""))
            print(f"   stylus pitch {plan['pitch']} deg, pointing into ({tx:.1f}, {ty:.1f}) mm{note} ...")
            if corr is not None and corr.get("pitch") is not None and plan["pitch"] != corr["pitch"]:
                print(f"   (taught with the stylus at {corr['pitch']} deg - at another angle it can be a few mm less "
                      f"precise, e.g. if the stylus isn't exactly 50 mm long. Closer to the robot = straight down.)")
            point_into(arm, plan, None if depth is None else depth - POINT_ABOVE_TAUGHT_MM, r["d_in"])
            done.append(i)
            show("map (robot in the middle)", draw_map(rings, done=done))
    arm.smooth_move([0.0, *LOOK_Q234])
    print("\nDone.")
    return rings

def heading_axes(x, y):
    phi = math.atan2(y, x)
    return np.array([math.cos(phi), math.sin(phi)]), np.array([-math.sin(phi), math.cos(phi)])

def load_correction():
    """Load compatible teaching samples, preferring centered close-ups."""
    if not os.path.exists(CORRECTION_FILE):
        print("(no taught correction yet - run  python ring_task.py --teach  if the stylus misses the rings)")
        return None, None
    with open(CORRECTION_FILE) as fh:
        d = json.load(fh)
    if not correction_settings_match(d):
        print("WARNING: the taught correction was made with other settings or an older version of this program "
              "- not used. Run --teach again (python ring_task.py --forget-teach first).")
        return None, None
    samples = d["samples"]
    centred = [p for p in samples if p.get("look") == "centred"]
    if centred:
        if len(centred) < len(samples):
            print(f"(using the {len(centred)} ring(s) taught with the ring centred in the close-up; "
                  f"{len(samples) - len(centred)} older one(s) ignored)")
        samples = centred
    else:
        print("NOTE: these rings were taught before the close-up centred the ring in the picture. For the best "
              "precision teach again:\n      python ring_task.py --forget-teach   then   python ring_task.py --teach  "
              "(3-4 rings, spread out)")
    d = dict(d, samples=samples)
    s = np.array([[p["away"], p["left"]] for p in samples])
    r = np.array([math.hypot(*p["at"]) for p in samples])
    mid = np.median(s, axis=0) if len(s) >= 3 else s.mean(axis=0)
    const = {"r0": 0.0, "away": np.array([mid[0], 0.0]), "left": np.array([mid[1], 0.0])}
    corr, how = const, f"{mid[0]:+.1f} mm away from the base, {mid[1]:+.1f} mm to the left"
    if len(s) >= 4 and r.max() - r.min() >= 50:
        A_ = np.column_stack([np.ones_like(r), r - r.mean()])
        away, left = np.linalg.lstsq(A_, s[:, 0], rcond=None)[0], np.linalg.lstsq(A_, s[:, 1], rcond=None)[0]
        lin = {"r0": float(r.mean()), "away": away, "left": left}
        rms = lambda c: float(np.sqrt(np.mean([np.sum((s[i] - correction_at(p["at"], c)) ** 2)
                                               for i, p in enumerate(d["samples"])])))
        if rms(lin) < 0.5 * rms(const):
            corr = lin
            how = (f"{away[0]:+.1f} mm away ({100 * away[1]:+.1f} per 10 cm further out), {left[0]:+.1f} mm left "
                   f"({100 * left[1]:+.1f} per 10 cm)")
    fit = np.array([correction_at(p["at"], corr) for p in d["samples"]])
    worst = float(np.max(np.linalg.norm(s - fit, axis=1)))
    print(f"Using the taught correction from {len(s)} ring(s): {how}")
    if len(s) > 1:
        print(f"   the taught rings agree with it to within {worst:.1f} mm")
        if worst > 2.5 and len(s) >= 3:
            i = int(np.argmax(np.linalg.norm(s - fit, axis=1)))
            print(f"   (the ring taught at ({samples[i]['at'][0]:.0f}, {samples[i]['at'][1]:.0f}) is the odd one out)")
    if len(s) == 1:
        print("   only ONE ring taught - how precisely you judged the middle that one time decides everything. "
              "Teach 2-3 more\n   (python ring_task.py --teach, rings near ~12 cm, far ~18 cm, left, right): "
              "the middle value of them is used.")
    elif len(s) < 3:
        print("   tip: teach 3-4 rings spread out (near ~12 cm, far ~18 cm, left, right) for the best result")
    pitches = [p["pitch"] for p in samples if "pitch" in p]
    corr["pitch"] = max(set(pitches), key=pitches.count) if pitches else None
    depths = [p["tip_z"] for p in samples if "tip_z" in p]
    return corr, (float(np.median(depths)) if depths else None)

def correction_settings_match(d):
    return (d.get("version") == CORRECTION_VERSION and d.get("camera_roll") == CAMERA_ROLL_DEG
            and abs(d.get("table_z", TABLE_Z_MM) - TABLE_Z_MM) <= 0.5
            and tuple(d.get("look_q234", LOOK_Q234)) == tuple(LOOK_Q234))

def correction_at(xy, corr):
    dr = math.hypot(*xy) - corr["r0"]
    return np.array([corr["away"][0] + corr["away"][1] * dr, corr["left"][0] + corr["left"][1] * dr])

def ik_explain(p, pitch_deg, limits, min_z):
    if p[2] < min_z:
        return None, f"that is {min_z - p[2]:.0f} mm below the lowest allowed height"
    q = ik(p, pitch_deg, np.array([[-360, 360]] * 4, float), min_z=-1e9)
    if q is None:
        return None, "the arm can't reach that far"
    for i in range(4):
        if not limits[i, 0] <= q[i] <= limits[i, 1]:
            return None, (f"joint {i + 1} would need {q[i]:.0f} deg (allowed {limits[i, 0]:.0f} .. "
                          f"{limits[i, 1]:.0f} in SAFE_JOINT_LIMITS)")
    return q, ""

def corrected(xy, corr):
    if corr is None:
        return float(xy[0]), float(xy[1])
    u, v = heading_axes(*xy)
    da, dl = correction_at(xy, corr)
    p = np.array(xy, float) + da * u + dl * v
    return float(p[0]), float(p[1])

def teach(arm, eye):
    print("Put ONE ring flat on the table in front of the robot, 12-18 cm from the base.")
    rings = scan(arm, eye, TEACH_Q1_DEG)
    reach = [r for r in rings if plan_point(arm, (r["x"], r["y"])) is not None]
    if not rings:
        print("No ring seen. Put it about 15 cm straight in front of the robot (not closer than ~12 cm - the camera"
              " looks a bit ahead of the arm), dark ring on a light surface, and try again.")
        return
    if not reach:
        print("The ring was seen but is out of reach - move it a bit closer to the robot and try again.")
        return
    ring = min(reach, key=lambda r: math.hypot(r["x"] - 150, r["y"]))
    better = close_look(arm, eye, ring)
    est = np.array(better if better else (ring["x"], ring["y"]))
    plan = plan_point(arm, est)
    pitch = plan["pitch"]
    u, v = heading_axes(*est)
    target = np.array([est[0], est[1], TABLE_Z_MM + POINT_HEIGHT_MM + 15.0])
    q_meas = arm.still()
    arm.sag.add(q_meas if arm.goal is None else arm.goal, q_meas)
    approach(arm, plan, target, lambda q, f: arm.sag(q) * min_jerk(min(1.0, 2.0 * f)))
    floor = TABLE_Z_MM - TEACH_BELOW_TABLE_MM
    help_lines = ["Move the stylus into the MIDDLE of the ring:",
                  "  w / s = away from / towards the robot", "  a / d = to the robot's left / right",
                  "  r / f = up / down", "  1 / 5 = step 1 mm or 5 mm",
                  "  go down until the stylus JUST touches the paper inside the ring (don't press)",
                  "  ENTER = it is in the middle now      ESC = cancel"]
    print("\n".join(help_lines) + "\n(click on the 'teach' window first)")
    step, accepted = 1.0, False
    while True:
        off = target[:2] - est
        panel = np.zeros((300, 720, 3), np.uint8)
        lines = help_lines + ["", f"moved from the camera's estimate: {off @ u:+.1f} mm away, {off @ v:+.1f} mm left",
                              f"tip height z = {target[2]:.0f} mm  (TABLE_Z_MM = {TABLE_Z_MM:.0f}), "
                              f"stylus angle {pitch} deg, step {step:.0f} mm"]
        for i, t in enumerate(lines):
            cv2.putText(panel, t, (10, 22 + 26 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
        cv2.imshow("teach", panel)
        key = cv2.waitKey(50) & 0xFF
        d = {ord("w"): (step, 0, 0), ord("s"): (-step, 0, 0), ord("a"): (0, step, 0), ord("d"): (0, -step, 0),
             ord("r"): (0, 0, step), ord("f"): (0, 0, -step)}.get(key)
        if key in (ord("1"), ord("5")):
            step = float(chr(key))
        elif key in (13, 10):
            accepted = True
            tip = fk(arm.still())[0][:3, 3]
            break
        elif key in (27, ord("q")):
            break
        elif d:
            new = target + np.append(d[0] * u + d[1] * v, d[2])
            q, why = ik_explain(new, pitch, arm.limits, floor)
            if q is None:
                for p2 in sorted(range(-90, -25, 5), key=lambda a: abs(a - pitch)):
                    q2, _ = ik_explain(new, p2, arm.limits, floor)
                    if q2 is not None:
                        print(f"   (stylus angle changed from {pitch} to {p2} deg to get there)")
                        q, pitch = q2, p2
                        break
            if q is None:
                print(f"   can't go there: {why}")
            else:
                target = new
                try:
                    arm.smooth_move(q, vmax=15.0, timeout=3)
                    arm.settle(q)
                except RobotProblem:
                    print("   the stylus is touching something - go back up a little (r)")
    try:
        cv2.destroyWindow("teach")
    except cv2.error:
        pass
    try:
        lift_vertically(arm, pitch, lambda q, b=arm.bias.copy(): b, min_z=-1e9)
    except RobotProblem:
        pass
    arm.smooth_move([0.0, *LOOK_Q234])
    if not accepted:
        print("Cancelled - nothing saved.")
        return
    off = tip[:2] - est
    sample = {"away": float(off @ u), "left": float(off @ v), "at": [float(est[0]), float(est[1])],
              "tip_z": float(tip[2]), "pitch": pitch, "look": "centred" if better else "scan",
              "time": time.strftime("%Y-%m-%d %H:%M")}
    d = {"samples": []}
    if os.path.exists(CORRECTION_FILE):
        with open(CORRECTION_FILE) as fh:
            d = json.load(fh)
        if not correction_settings_match(d):
            d = {"samples": []}
    d["samples"].append(sample)
    d.update(version=CORRECTION_VERSION, camera_roll=CAMERA_ROLL_DEG, table_z=TABLE_Z_MM,
             look_q234=list(LOOK_Q234))
    with open(CORRECTION_FILE, "w") as fh:
        json.dump(d, fh, indent=2)
    same = [p for p in d["samples"] if p.get("look") == sample["look"]]
    print(f"Saved: the stylus had to go {sample['away']:+.1f} mm away from the base and {sample['left']:+.1f} mm "
          f"to the left of where the camera saw the ring centre ({len(same)} ring(s) taught so far).")
    if math.hypot(sample["away"], sample["left"]) > 60:
        print("WARNING: that is a lot - did you run --check-camera and set CAMERA_ROLL_DEG and TABLE_Z_MM?")
    print(f"The stylus tip went down to z = {tip[2]:.1f} mm - the task will now go down to this height.")
    if tip[2] < TABLE_Z_MM - 3:
        print(f"NOTE: that is {TABLE_Z_MM - tip[2]:.0f} mm below TABLE_Z_MM = {TABLE_Z_MM:.0f}: either the table is "
              f"lower than the program thinks (--check-camera measures it with the marker) or the stylus is longer "
              f"than the 50 mm in the model. With the stylus pointing straight down the taught depth takes care of it.")
    print("Tip: teach 3-4 rings spread out (near, far, left, right) - run --teach again for each. They are averaged,\n"
          "     which evens out how precisely you judged the middle each time.")

def check_camera(arm, eye):
    print("Put the ArUco marker flat on the table straight in front of the robot, about 150 mm from the base, "
          "and keep it still.")
    samples = []
    for q1 in CHECK_Q1_DEG:
        arm.smooth_move([q1, *LOOK_Q234])
        imgs = eye.grab(3)
        qm = arm.q()
        seen = 0
        for img in imgs:
            found = vision.detect(img)
            if not found:
                continue
            pose = vision.marker_pose(found[1][0], MARKER_SIZE_MM, eye.K, np.zeros(5))
            if pose is not None:
                samples.append((qm, pose[1].ravel()))
                seen += 1
        vis = imgs[-1].copy()
        found = vision.detect(vis)
        if found:
            cv2.aruco.drawDetectedMarkers(vis, found[1], found[2])
        cv2.putText(vis, f"camera check: base {q1:+.0f} deg, marker seen {seen}/3", (10, 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        show("robot camera", vis)
        print(f"  base {q1:+4.0f} deg: marker seen in {seen}/3 pictures")
    arm.smooth_move([0.0, *LOOK_Q234])
    if len(samples) < 6 or len({round(s[0][0]) for s in samples}) < 3:
        print("The marker must be visible from at least 3 of the base angles - move it to the middle and retry.")
        return None
    print("\nMarker position in the robot frame, for each possible camera mounting:")
    results = []
    for roll in (0, 90, 180, 270):
        pts = []
        for q, t in samples:
            R0c, o = camera_pose(q, roll)
            pts.append(o + R0c @ t)
        pts = np.array(pts)
        mean = pts.mean(axis=0)
        spread = float(np.max(np.linalg.norm(pts[:, :2] - mean[:2], axis=1)))
        results.append((spread, roll, mean))
        print(f"   CAMERA_ROLL_DEG = {roll:3d}:  marker at ({mean[0]:6.1f}, {mean[1]:6.1f}, {mean[2]:6.1f}) mm,"
              f"  disagreement between the views {spread:6.1f} mm")
    spread, roll, mean = min(results, key=lambda r: r[0])
    print(f"\n==> Set at the top of ring_task.py:   CAMERA_ROLL_DEG = {roll}    TABLE_Z_MM = {int(round(mean[2]))}")
    print(f"    (marker found at x = {mean[0]:.0f} mm in front, y = {mean[1]:.0f} mm to the left of the base axis - "
          "check roughly with a ruler/your eye)")
    if spread > 15:
        print("WARNING: even the best mounting disagrees by more than 15 mm. Check the camera calibration "
              "(calibrate_focal.py), the joint zero positions (joint_offsets in MyRobot.py) and CAM_IN_4.")
    return roll, mean

def main():
    global SHOW, LOG_DIR
    ap = argparse.ArgumentParser()
    ap.add_argument("--check-camera", action="store_true", help="check camera mounting + table height (marker)")
    ap.add_argument("--scan-only", action="store_true", help="find the rings, but don't point")
    ap.add_argument("--teach", action="store_true", help="nudge the stylus into a ring -> camera/stylus correction")
    ap.add_argument("--forget-teach", action="store_true", help="delete the taught correction")
    ap.add_argument("--no-gui", action="store_true")
    args = ap.parse_args()
    SHOW = not args.no_gui
    LOG_DIR = os.path.join(HERE, "runs", time.strftime("%Y%m%d_%H%M%S"))
    os.makedirs(LOG_DIR, exist_ok=True)

    if args.forget_teach:
        if os.path.exists(CORRECTION_FILE):
            os.remove(CORRECTION_FILE)
        print("Taught correction deleted.")
        return
    try:
        from MyRobot import MyRobot
    except ImportError as e:
        print("Could not import MyRobot.py - put ring_task.py in the same folder as MyRobot.py.\n", e)
        return
    eye = Eye()
    robot = MyRobot()
    if not getattr(robot, "init_status", 1):
        print("Robot did not start (COM port / power?)")
        eye.close()
        return
    arm = Arm(robot)
    try:
        arm.q()
        if args.check_camera:
            check_camera(arm, eye)
        elif args.teach:
            teach(arm, eye)
        else:
            run(arm, eye, point=not args.scan_only)
    except (Abort, KeyboardInterrupt):
        print("\nStopped - moving the arm up to a safe pose.")
        lift_to_safety(arm)
    except RobotProblem as e:
        print(f"\nSTOPPED: {e}")
    finally:
        eye.close()
        if SHOW:
            cv2.destroyAllWindows()
        print(f"Pictures saved in {LOG_DIR}")

if __name__ == "__main__":
    main()
