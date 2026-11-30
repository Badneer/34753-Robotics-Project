"""
ring_task.py - Problem 11d: the robot swivels around its base, looks for rings (circles) on the table with
its camera, and puts the stylus tip into the middle of every ring it can reach.

    python ring_task.py --check-camera    DO THIS FIRST: checks the camera mounting + table height with the
                                          ArUco marker lying on the table in front of the robot
    python ring_task.py --scan-only       swivel and report the rings found (the arm does not point)
    python ring_task.py --teach           teach where the stylus really goes: you nudge the stylus into a ring
                                          with the keyboard; the correction is saved and used from then on
    python ring_task.py --repeat-test     measures the same ring 5 times: shows how repeatable arm + camera are
    python ring_task.py                   the whole task

Put this file in the same folder as MyRobot.py, aruco_test.py and camera_focal_robot.json
(the result of calibrate_focal.py). Keys in the windows: q = stop.

How it works (for the report)
  1. Scan: for q1 = -75 ... +75 deg the arm takes the look pose (camera high, looking forward and down).
  2. Each picture -> where is the camera? Forward kinematics T_0^5(q) of the MEASURED joint angles (Problem 1)
     plus the camera mounting R_5c. The table is the plane z0 = TABLE_Z_MM, so the plane -> picture mapping is
     the homography  [u, v, 1] ~ K [R_c0 u, R_c0 v, R_c0 (p0 - o)] [a, b, 1].  The picture is warped to a
     top view of the table, where a ring is a real circle -> ring detection (aruco_test.find_rings) ->
     ring centre (a, b) on the table -> robot frame (x0, y0).
  3. Rings seen in several pictures are merged. Inverse kinematics (Problem 2) decides which are reachable
     with the stylus pointing down.
  4. Close-up: the camera is moved to look straight down at the ring from close by, and moved again until the
     ring is in the middle of the picture. There the measurement doesn't depend on the focal length, the lens
     distortion or the table height - only on the camera pose, which is the same for every ring, so the taught
     camera -> stylus correction (--teach) fits every ring.
  5. Pointing: ONE smooth motion from the close-up pose into the middle of the ring - a curve (cubic Bezier) that
     ends going straight down, so the tip can't drag the paper sideways; fast in the middle, slow for the last
     WATCH_MM. The servo sag (under the arm's weight the servos stop a little short) is compensated on the way with
     a model that is learned while the robot runs (SagModel). Going down, the measured tip height is checked: if
     it stops going down, it rests on something. At the bottom, standing still, the measured joint angles ->
     forward kinematics -> real tip position is compared with the target and the rest is corrected with a few
     slow glides. It holds, and goes straight back up.
  Smooth motion: every move follows a minimum-jerk (quintic) time scaling s = 10t^3 - 15t^4 + 6t^5 - zero speed and
  acceleration at both ends - and is streamed to the servos ~30 times per second (joint moves in joint space,
  paths in space through IK at every step), all 4 servos in one SYNC WRITE packet with matching speeds.
"""
import argparse
import json
import math
import os
import sys
import time

os.environ.setdefault("OPENCV_LOG_LEVEL", "SILENT")
os.environ.setdefault("OPENCV_VIDEOIO_MSMF_ENABLE_HW_TRANSFORMS", "0")
import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
for _p in (os.path.join(HERE, "..", "src"), os.path.join(HERE, "src")):      # DynamixelSDK/python/src
    if os.path.isdir(os.path.join(_p, "dynamixel_sdk")) and _p not in sys.path:
        sys.path.insert(0, _p)
import aruco_test as A          # robot camera, calibration, ring detection

# =============================================================================== CONFIG
TABLE_Z_MM = 0.0            # height of the table surface in the robot frame {0} (--check-camera measures it)
CAMERA_ROLL_DEG = 0         # how the camera picture is turned on the arm: 0, 90, 180 or 270 (--check-camera)

LOOK_Q234 = (30.0, -100.0, -90.0)          # q2, q3, q4 of the scan pose: camera ~145 mm high, looking forward
                                           # and down. (-127 deg for q4 jammed the wrist on the real robot.)
# Joint ranges used for ALL planning - kept inside what the real arm can do without hitting itself.
# If a joint gets blocked (the program then says which one and where), make its range smaller here.
SAFE_JOINT_LIMITS = np.array([[-90, 90], [-100, 100], [-125, 125], [-110, 110]], float)
BLOCKED_DEG = 4.0                          # a joint further than this from its goal (and not moving) = blocked
SCAN_Q1_DEG = [-75, -50, -25, 0, 25, 50, 75]
CHECK_Q1_DEG = [-15, -7, 0, 7, 15]         # base angles used by --check-camera
PICTURES_PER_VIEW = 3
SETTLE_S = 0.5                             # wait after a move before taking pictures

AREA_FORWARD_MM = (40.0, 300.0)            # table area searched in each picture: distance from the base ...
AREA_SIDEWAYS_MM = (-170.0, 170.0)         # ... and sideways, relative to where the camera is pointing
TOP_PX_PER_MM = 2.0
RING_MIN_MM, RING_MAX_MM = 12.0, 90.0      # accepted ring diameters
MIN_RING_DISTANCE_MM = 70.0                # ignore 'rings' closer to the base (the robot's own parts)
MERGE_MM = 20.0                            # detections closer than this are the same ring
MIN_SEEN = 2                               # a ring must be seen in at least this many pictures

CLOSE_PITCHES_DEG = [-90, -75, -60]        # close-up: camera looks along the stylus direction
CLOSE_DISTANCES_MM = [100, 85, 120, 150]   # camera -> ring distance. 100 mm straight down works for rings 9-20 cm
                                           # from the base -> every close-up looks the same (good for --teach)
CENTER_TOL_MM = 2.0                        # close-up: move the camera until the ring is this close to the middle
CENTER_TRIES = 3                           # of the picture (at most this many looks)
FINE_TOL_DEG = 0.4                         # final positioning: every joint within this of its goal
CORRECTION_VERSION = 2                     # corrections taught with an older version are not used
PITCHES_DEG = [-90, -80, -70, -60, -50, -40]   # stylus angle for pointing: steepest that can be reached
POINT_HEIGHT_MM = 5.0                      # final tip height above the table (inside the ring) - before --teach
POINT_ABOVE_TAUGHT_MM = 1.5                # after --teach: stop this much above the taught depth (the servos land
                                           # within ~+-2 mm, so it doesn't press on the paper). 0 = exactly there
HIGH_MM = 100.0                            # the stylus must be able to go straight down onto the target from up to
MIN_VERTICAL_MM = 30.0                     # this high, and at least from this high (far rings: steep stylus)
REACH_MARGIN_MM = 4.0                      # that line must also be reachable this much further out / closer in
                                           # (room for small corrections; keeps the arm away from full stretch)
STEP_MM = 2.0                              # paths are checked with IK every STEP_MM
HOLD_S = 1.0                               # time the stylus stays in the ring
SPEED_SLOW = 0.05                          # servo speed for single corrections (stop pushing, hold)

# Smooth motion (minimum-jerk trajectories, streamed to the servos)
SMOOTH_JOINT_DEG_S = 60.0                  # top joint speed of joint moves (scan, close-up)
APPROACH_MM_S = 70.0                       # top speed of the ONE smooth motion into the ring
APPROACH_DROP_MM = 40.0                    # the motion ends going straight down; this sets how long that part is
WATCH_MM = 15.0                            # the last this-many mm above the target: check the tip really goes down
SLOW_END = 3.0                             # ... and move this many times slower there (gentle if it lands on something)
LIFT_MM, LIFT_MM_S = 40.0, 60.0            # afterwards: straight up this far, at this top speed
SETTLE_DEG_S = 8.0                         # small corrections glide at this joint speed
FINAL_DEG_S = 6.0                          # end of every smooth move: the last bit at this speed (no snap)
STREAM_HZ = 30.0                           # new targets per second during a smooth move
SPEED_FLOOR_DEG_S = 4.0                    # slowest servo speed used in smooth moves (a joint that lags a little
                                           # can still catch up - at the slowest speed it would only creep)
LAG_TIME_S = 0.15                          # the servos normally run this far behind their goal (not a problem)

# Going down into the ring: a servo that hesitates, or a tip resting on something?
LAG_OK_MM = 1.5                            # if the tip falls more than this behind (a servo hesitating in its dead
EXTRA_Z_MM = 2.0                           # band), the motion waits for it and aims up to EXTRA_Z_MM deeper
MAX_WAIT_S = 2.0                           # (waiting at most this long in total)
AIM_ERROR_MM = 5.0                         # the sag compensation can be this much off: a tip that stays the SAME
                                           # distance above the plan is not resting on anything (a growing gap is)
CONTACT_READINGS = 3                       # even then the tip doesn't go down in this many readings in a row
CONTACT_PROGRESS_MM = 1.0                  # (less than this over them) = it is resting on something
CONTACT_MM = 3.0                           # at the bottom: still this much too high after the corrections = resting
RETRY_MM = 3.0                             # it stopped above the target: lift this much and try once more
FINISH_ROUNDS = 4                          # at the bottom, standing still: correct what is left, at most this often
FINISH_TOL_MM = 0.6                        # ... errors smaller than this are left (the servos move in 0.29 deg steps)
FINISH_XY_MM = 5.0                         # ... never more than this sideways
FINISH_Z_MM = 2.5                          # ... and never aim more than this below the target height (+ the aim
                                           # error seen on the way down)
STYLUS_DIAMETER_MM = 5.0                   # MEASURE your stylus - used to say how precise the pointing must be
MARKER_SIZE_MM = 40.0
CORRECTION_FILE = os.path.join(HERE, "ring_correction.json")   # written by --teach
TEACH_Q1_DEG = [-25, 0, 25]                # quick scan used by --teach
TEACH_BELOW_TABLE_MM = 60.0                # in --teach you may go this far below TABLE_Z_MM (if it is off)
# =======================================================================================

# Robot geometry (Figure 1 / your DH table): theta2 = q2 + 90 deg
D1, A2, A3, A4 = 50.0, 93.0, 93.0, 50.0
CAM_IN_4 = np.array([-15.0, 45.0, 0.0])    # camera centre in frame 4 [mm]
JOINT_LIMITS = np.array([[-90, 90], [-180, 180], [-140, 140], [-140, 140]], float)
R_5C_UPRIGHT = np.array([[0.0, 0.0, 1.0],  # camera frame (x right, y down, z = viewing direction) in frame 5:
                         [0.0, -1.0, 0.0],  # the camera looks along x5 (the stylus direction)
                         [1.0, 0.0, 0.0]])
SHOW = True
LOG_DIR = None


class Abort(Exception):
    pass


class RobotProblem(Exception):
    """A servo is blocked or reports an error - stop the task with a clear message."""


class Contact(RobotProblem):
    """The stylus tip could not go further down (resting on something). z = tip height where it stopped."""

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


# ------------------------------------------------------------------------------ kinematics
def dh(theta, d, a, alpha):
    ct, st, ca, sa = math.cos(theta), math.sin(theta), math.cos(alpha), math.sin(alpha)
    return np.array([[ct, -st * ca, st * sa, a * ct], [st, ct * ca, -ct * sa, a * st],
                     [0, sa, ca, d], [0, 0, 0, 1.0]])


def fk(q_deg):
    """T_0^4 (stylus tip) and T_0^5 (camera) for joint angles [deg]."""
    q1, q2, q3, q4 = np.radians(q_deg)
    T04 = dh(q1, D1, 0, math.pi / 2) @ dh(q2 + math.pi / 2, 0, A2, 0) @ dh(q3, 0, A3, 0) @ dh(q4, 0, A4, 0)
    T45 = np.eye(4)
    T45[:3, 3] = CAM_IN_4
    return T04, T04 @ T45


def ik(p, pitch_deg, limits=JOINT_LIMITS, min_z=None):
    """Tip at p [mm] with stylus pitch [deg] (elbow up). None if out of reach, past a joint limit or below
    min_z (default: 1 mm above the table)."""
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
    """R_0^4 for base angle phi [rad] and stylus pitch [deg]: x4 = stylus, z4 = joint axes."""
    th = math.radians(pitch_deg)
    x4 = np.array([math.cos(phi) * math.cos(th), math.sin(phi) * math.cos(th), math.sin(th)])
    z4 = np.array([math.sin(phi), -math.cos(phi), 0.0])
    return np.column_stack([x4, np.cross(z4, x4), z4])


def camera_pose(q_deg, roll_deg=None):
    """Camera orientation R_0c (columns = picture right, picture down, viewing direction) and position o."""
    roll = math.radians(CAMERA_ROLL_DEG if roll_deg is None else roll_deg)
    Rz = np.array([[math.cos(roll), -math.sin(roll), 0], [math.sin(roll), math.cos(roll), 0], [0, 0, 1]])
    T05 = fk(q_deg)[1]
    return T05[:3, :3] @ R_5C_UPRIGHT @ Rz, T05[:3, 3].copy()


# ------------------------------------------------------------------------------ robot + camera
def min_jerk(tau):
    """Minimum-jerk time scaling (quintic polynomial) s(tau), tau 0..1: starts and stops with zero speed AND zero
    acceleration -> no jolts. Peak speed = 1.875 x the average speed."""
    tau = min(max(tau, 0.0), 1.0)
    return tau ** 3 * (10 - 15 * tau + 6 * tau ** 2)


AX_DEG_S_PER_UNIT = 0.111 * 6              # AX-12A moving speed: 1 unit = 0.111 rpm = 0.666 deg/s


class SyncWriter:
    """Goal position + moving speed of all 4 servos in ONE packet (Dynamixel SYNC WRITE to addresses 30-33),
    so they really start together, and without waiting for 4 answers."""

    def __init__(self, robot):
        import dynamixel_sdk as dxl
        self.dxl, self.robot = dxl, robot
        self.group = dxl.GroupSyncWrite(robot.port_handler, robot.packet_handler, robot.ADDR_MX_GOAL_POSITION, 4)

    def write(self, q_deg, speed_frac):
        r, g = self.robot, self.group
        g.clearParam()
        for i, dxl_id in enumerate(r.motor_ids):
            ticks = int(np.clip(round((q_deg[i] + r.joint_offsets[i]) / r.DEG_PER_TICK), 0, 1023))
            spd = int(np.clip(round(speed_frac[i] * 1023), 1, 1023))          # 0 would mean 'full speed'
            g.addParam(dxl_id, [ticks & 0xFF, ticks >> 8, spd & 0xFF, spd >> 8])
        if g.txPacket() != self.dxl.COMM_SUCCESS:
            raise IOError("sync write failed")


class Arm:
    """Wrapper around your MyRobot: smooth moves, moves with a timeout, reading the joint angles."""

    def __init__(self, robot):
        self.robot = robot
        lim = np.asarray(getattr(robot, "joint_limits", JOINT_LIMITS), float)
        self.limits = np.column_stack([np.maximum(lim[:, 0], SAFE_JOINT_LIMITS[:, 0]),
                                       np.minimum(lim[:, 1], SAFE_JOINT_LIMITS[:, 1])])
        self.bias = np.zeros(4)                    # extra aim found by settle() (servo sag)
        self.goal = None                           # the last goal sent to the servos
        self.aim_error = 0.0                       # the last descent: how much too high the arm aimed (see follow)
        self.sag = SagModel()                      # extra aim against servo sag, learned while it runs
        self.at_rest = None                        # the last joint angles measured standing still
        self.read_s = 0.03                         # how long reading the 4 joint angles takes (measured)
        self.dt = 1.0 / STREAM_HZ
        self.sync = None
        if hasattr(robot, "port_handler"):
            try:
                self.sync = SyncWriter(robot)
            except Exception as e:
                print(f"(sync write not available - smooth moves use move_j instead: {e})")

    def q(self):
        last = None
        for _ in range(3):                         # a single bad reading can happen - try again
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

    # ---- smooth motion
    def setpoint(self, q, vel_deg_s):
        """One step of a smooth move: goal position + a speed that brings each joint there just in time."""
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
        """Stream the trajectory q(t), 0 <= t <= T, to the servos.
        Every few steps the joint angles are read (that takes a while: 4 servos one after the other, ~16 ms each on
        Windows). The goal sent just before a reading is set far enough ahead that the servos keep moving smoothly
        while the program waits for the answer - no stop-and-go.
        watch_tol: if a joint lags more than this (blocked) stop right there instead of pushing.
        check(q_measured, t): called with the measured joint angles ~every 3rd step; may raise Contact."""
        end = T if callable(T) else (lambda: T)            # T() may grow while it runs (waiting for the arm)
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
            if took > 0.6 * self.dt:               # the cable is slower than expected -> fewer, longer steps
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
                        self.setpoint(cur, np.full(4, 10.0))          # stay here, don't push
                        j = int(np.argmax(lag))
                        raise RobotProblem(f"Joint {j + 1} can't follow (stuck near {cur[j]:.0f} deg) - something is "
                                           f"in the way or the arm cannot bend that far.")
                if do_check:
                    check(cur, now)
            pause = t0 + t_next - time.time()
            if pause > 0:
                time.sleep(pause)
        self.setpoint(q_of_t(end()), np.full(4, FINAL_DEG_S))      # (gently, no snap at the end)

    def smooth_move(self, q, vmax=SMOOTH_JOINT_DEG_S, tol=2.5, timeout=6.0):
        """Joint move with a minimum-jerk profile; all joints start and stop together."""
        q = self.clip(q)
        q0 = self.q()
        if self.goal is not None and np.max(np.abs(self.goal - q0)) < 6.0:
            q0 = self.goal.copy()     # start from what the servos are aiming at now (it may include the extra aim
        dq = q - q0                   # against sag): starting from the measured angles would let the arm drop first
        T = max(0.4, 1.875 * float(np.max(np.abs(dq))) / vmax)
        self.play(lambda t: q0 + dq * min_jerk(t / T), T, watch_tol=8.0)
        return self.wait(q, tol, timeout)

    def follow(self, path, length, v_mm_s, min_z=None, bias=None, watch=None):
        """Stylus tip along a path with ONE minimum-jerk speed profile over its whole length: it starts and ends
        smoothly and never stops on the way. path(f) -> (point, pitch) for f = 0..1; IK at every step.
        bias(q, f) = extra aim against servo sag (or None).
        watch = target height: in the last WATCH_MM, check that the tip really goes down. A tip that stays the same
        distance above the plan only means the arm aims a little too high (self.aim_error, corrected at the bottom
        by finish()). If that distance GROWS by more than LAG_OK_MM (a servo hesitating in its dead band) the
        motion waits for it and aims a little deeper (at most EXTRA_Z_MM). If even then it doesn't go down, it is
        resting on something: hold there without pushing and raise Contact. Nothing else is corrected while moving
        (that made the arm shake)."""
        T = max(0.4, 1.875 * length / v_mm_s)
        floor = (TABLE_Z_MM + 1.0 if min_z is None else min_z) - EXTRA_Z_MM
        if any(ik(*path(f), self.limits, min_z) is None for f in np.linspace(0, 1, int(length / STEP_MM) + 2)):
            raise RobotProblem("this path is out of reach")              # (checked before moving at all)
        if bias is None:
            bias = lambda q, f: np.zeros(4)
        last = [ik(*path(0.0), self.limits, min_z)]
        self.aim_error = 0.0                                 # how much too high the arm aims (see check)
        clock = {"lost": 0.0, "t": 0.0}                      # time spent waiting for the arm
        deeper = {"want": 0.0, "used": 0.0, "t": 0.0}        # extra aim downwards (blended in gently)

        def f_of_t(t):
            return min_jerk((t - clock["lost"]) / T)

        def q_of_t(t):
            step = 4.0 * max(0.0, t - deeper["t"])            # at most 4 mm/s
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
            want, pitch = path(f_of_t(max(t - LAG_TIME_S, 0.0)))  # where the tip should be by now (normal lag)
            if want[2] > watch + WATCH_MM:
                return
            tip = fk(cur)[0][:3, 3]
            gap = tip[2] - want[2]                           # how far the tip is above where it should be by now
            smallest[0] = min(smallest[0], gap)              # a gap that stays the same: the arm aims a bit too high
            self.aim_error = float(np.clip(smallest[0], 0.0, AIM_ERROR_MM))    # (sag estimate off) - no problem
            behind = gap - self.aim_error                    # a GROWING gap: a servo hesitates, or it rests on something
            moving = t - clock["lost"] < T
            if behind > LAG_OK_MM and moving and clock["lost"] < MAX_WAIT_S:
                clock["lost"] += since                       # wait for the arm ...
            if abs(behind) > LAG_OK_MM and moving:           # ... and aim a little deeper (or less deep)
                deeper["want"] = float(np.clip(deeper["want"] - np.clip(0.4 * behind, -0.5, 0.5), -EXTRA_Z_MM, 1.0))
            if behind > LAG_OK_MM and deeper["want"] <= 0.1 - EXTRA_Z_MM:
                high.append(tip[2])                          # even aiming deeper it doesn't go down ...
            else:
                high.clear()
            n_ = CONTACT_READINGS
            if len(high) >= n_ and high[-n_] - high[-1] < CONTACT_PROGRESS_MM:
                self.hold_here(cur, pitch, bias(cur, 1.0))   # ... it is resting on something
                raise Contact(float(tip[2]))
        self.play(q_of_t, lambda: T + clock["lost"], 8.0, check if watch is not None else None)
        if watch is not None:
            return True                     # the caller finishes standing still (finish())
        return self.wait(ik(*path(1.0), self.limits, -1e9), 2.5, 5.0)

    def smooth_line(self, p0, p1, pitch, v_mm_s, min_z=None, bias=None):
        """Straight line p0 -> p1 with the stylus at a fixed pitch (see follow)."""
        p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
        return self.follow(lambda f: (p0 + (p1 - p0) * f, pitch), float(np.linalg.norm(p1 - p0)), v_mm_s, min_z, bias)

    def hold_here(self, cur, pitch, bias):
        """Resting on something: stop pushing - aim 1 mm above where the tip really is (and keep the extra aim
        against sag, otherwise the arm would sag onto it even more)."""
        tip = fk(cur)[0][:3, 3]
        q_up = ik(tip + [0.0, 0.0, 1.0], pitch, self.limits, -1e9)
        self.setpoint((cur if q_up is None else q_up) + bias, np.full(4, 10.0))

    def still(self, max_s=1.5):
        """Wait until the arm has stopped moving, then return the joint angles (average of a few readings taken
        while it stands still - one reading can be one servo step off)."""
        end = time.time() + max_s
        got = [self.q()]
        while time.time() < end:
            time.sleep(0.06)
            got.append(self.q())
            if np.max(np.abs(got[-1] - got[-2])) < 0.3:      # less than one servo step: standing still
                got.append(self.q())
                self.at_rest = np.mean(got[-3:], axis=0)
                return self.at_rest
        self.at_rest = np.mean(got[-2:], axis=0)
        return self.at_rest

    def finish(self, target, pitch, bias, min_z):
        """At the bottom, standing still: compare where the tip really is (forward kinematics of the measured
        joint angles) with the target and correct what is left - a servo that stopped a little short, sag - in at
        most FINISH_ROUNDS small, slow glides. If the tip still stays more than CONTACT_MM too high, it is resting
        on something -> hold there without pushing and raise Contact."""
        target = np.asarray(target, float)
        fix = np.zeros(3)                                  # where the servos are aiming now, relative to the target
        if self.goal is not None:                          # (the descent may have aimed a little deeper)
            fix = fk(self.goal - bias)[0][:3, 3] - target
        tip = fk(self.still())[0][:3, 3]
        for _ in range(FINISH_ROUNDS):
            err = target - tip                             # err[2] > 0: the tip is lower than the target
            side_ok = math.hypot(err[0], err[1]) < FINISH_TOL_MM
            high_ok = -1.5 <= err[2] <= 0.7                # a bit high is fine (the target is above the paper)
            if side_ok and high_ok:
                break
            corr = 0.7 * err                               # 0.7: a servo that was stuck jumps a bit when it
            if high_ok:                                    # lets go - don't overshoot
                corr[2] = 0.0
            if side_ok or not high_ok:                     # sideways only at the right height: never close to the
                corr[:2] = 0.0                             # paper, never while resting on something
            low = FINISH_Z_MM + self.aim_error              # (the arm aims that much too high: allow for it)
            fix = np.clip(fix + corr, [-FINISH_XY_MM, -FINISH_XY_MM, -low],
                          [FINISH_XY_MM, FINISH_XY_MM, FINISH_Z_MM + AIM_ERROR_MM])     # (up is always safe)
            q = ik(target + fix, pitch, self.limits, -1e9)
            if q is None:
                break
            self.glide(q + bias)
            tip = fk(self.still())[0][:3, 3]
        if tip[2] - target[2] > CONTACT_MM:
            self.hold_here(self.q(), pitch, bias)
            raise Contact(float(tip[2]))
        return tip

    # ---- fine positioning / simple moves
    def settle(self, q, tol=FINE_TOL_DEG, rounds=4):
        """Fine positioning. Under the arm's weight the servos stop 1-2 deg short of their goal. Read where they
        really are and aim past the goal by that amount, a few times, keeping the best attempt. The extra aim is
        remembered in self.bias. Only if a joint stays far off (resting on something) does it stop pushing."""
        q = np.asarray(q, float)
        cmd, best = q.copy(), None
        for i in range(rounds + 1):
            cur = self.still()                                   # measure only when the arm has stopped moving
            err = q - cur
            worst = float(np.max(np.abs(err)))
            if best is None or worst < best[0]:
                best = (worst, cmd.copy())
            if worst < tol or i == rounds:
                break
            cmd = np.clip(cmd + err, q - 4.0, q + 4.0)           # never aim more than 4 deg past the goal
            self.glide(cmd)
        if best[0] > 2.0:                                        # still far off: something is in the way
            self.send(cur + self.bias, SPEED_SLOW)               # -> stop pushing (but hold the arm up)
            self.bias = np.zeros(4)
            return False
        if not np.array_equal(best[1], cmd):
            self.glide(best[1])                                  # back to the best attempt
        self.bias = best[1] - q
        return best[0] < tol

    def glide(self, q):
        """A small correction as a short smooth move (instead of a sudden jump)."""
        q = self.clip(q)
        q0 = self.goal if self.goal is not None else self.q()
        dq = q - q0
        T = max(0.25, 1.875 * float(np.max(np.abs(dq))) / SETTLE_DEG_S)
        self.play(lambda t: q0 + dq * min_jerk(t / T), T)

    def wait(self, q, tol=2.5, timeout=10.0):
        """Wait until the joints are at q. True = arrived. A joint that stops short (blocked) is told to stay where
        it is (so the servo does not keep pushing and overload) and RobotProblem is raised."""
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
            if remaining < best - 0.5:                     # real progress (not just reading jitter)
                best, last_progress = remaining, time.time()
            elif time.time() - last_progress > 0.6:        # no progress for 0.6 s -> stuck
                break
        if np.all(np.abs(cur - q) < tol):
            return True
        err = cur - q
        if np.any(np.abs(err) > BLOCKED_DEG):
            j = int(np.argmax(np.abs(err)))
            self.send(cur, SPEED_SLOW)                     # stop pushing
            raise RobotProblem(f"Joint {j + 1} got stuck at {cur[j]:.0f} deg (it was told {q[j]:.0f} deg) - something "
                               f"is in the way or the arm cannot bend that far.\n   -> Make the range of joint {j + 1} "
                               f"in SAFE_JOINT_LIMITS smaller (or change LOOK_Q234), then run again.")
        return False


class Eye:
    """The robot camera with its calibration (from aruco_test.py / calibrate_focal.py)."""

    def __init__(self):
        index, driver, how = A.find_robot_camera()
        print(f"Robot camera: number {index} with {driver.upper()} ({how})")
        self.cap = A.open_camera(index, driver)
        if self.cap is None:
            raise RuntimeError("The robot camera sends no pictures - is the robot switched on? (see aruco_test.py)")
        frame = None
        while frame is None:
            _ok, frame = self.cap.read()
        self.h, self.w = frame.shape[:2]
        self.K, self.dist, source = A.load_intrinsics(self.w, self.h, "robot")
        print(f"Camera calibration: f = {self.K[0, 0]:.0f} px ({source})")
        if source.startswith("GUESSED"):
            print("WARNING: the camera is not calibrated - run calibrate_focal.py first, positions will be off.")

    def grab(self, n=1, settle=SETTLE_S):
        """n fresh pictures taken after the arm has settled, lens distortion removed."""
        time.sleep(settle)
        for _ in range(15):                    # throw away pictures that were waiting in the USB buffer
            t = time.time()
            self.cap.read()
            if time.time() - t > 0.02:         # had to wait for this one -> it is fresh
                break
        out = []
        while len(out) < n:
            ok, f = self.cap.read()
            if ok and f is not None:
                out.append(cv2.undistort(f, self.K, self.dist) if np.any(self.dist != 0) else f)
        return out

    def close(self):
        self.cap.release()


# ------------------------------------------------------------------------------ vision
def table_view(img, q, K, roll=None):
    """Top view of the table area in front of the camera + helpers to convert back to the robot frame."""
    R0c, o = camera_pose(q, roll)
    phi = math.radians(q[0])
    u = np.array([math.cos(phi), math.sin(phi), 0.0])          # forward (away from the base)
    v = np.array([-math.sin(phi), math.cos(phi), 0.0])         # sideways (to the left)
    p0 = np.array([0.0, 0.0, TABLE_Z_MM])
    Rc0 = R0c.T
    cols = [Rc0 @ u, Rc0 @ v, Rc0 @ (p0 - o)]
    G = K @ np.column_stack(cols)                               # table (a, b, 1) -> picture
    k = TOP_PX_PER_MM
    a_max, b_max = AREA_FORWARD_MM[1], AREA_SIDEWAYS_MM[1]
    S = np.array([[0, -k, k * b_max], [-k, 0, k * a_max], [0, 0, 1]])  # table (a, b) -> top-view pixel
    size = (int(k * (AREA_SIDEWAYS_MM[1] - AREA_SIDEWAYS_MM[0])), int(k * (AREA_FORWARD_MM[1] - AREA_FORWARD_MM[0])))
    top = cv2.warpPerspective(img, S @ np.linalg.inv(G), size, borderMode=cv2.BORDER_CONSTANT,
                              borderValue=(255, 255, 255))
    bs = b_max - np.arange(size[0]) / k
    as_ = a_max - np.arange(size[1]) / k
    depth = as_[:, None] * cols[0][2] + bs[None, :] * cols[1][2] + cols[2][2]
    top[depth < 30] = 255                                       # not in front of the camera

    def to_robot(cx, cy):
        a, b = a_max - cy / k, b_max - cx / k
        return a * u[:2] + b * v[:2]
    return top, to_robot


def rings_in_picture(img, q, K, roll=None):
    """Rings lying on the table in this picture -> list of dicts with robot-frame x, y and diameters [mm]."""
    top, to_robot = table_view(img, q, K, roll)
    rings, _bw = A.find_rings(top, TOP_PX_PER_MM, RING_MIN_MM, RING_MAX_MM)
    out = []
    for cx, cy, r_out, r_in in rings:
        x, y = to_robot(cx, cy)
        if math.hypot(x, y) < MIN_RING_DISTANCE_MM:
            continue
        out.append({"x": float(x), "y": float(y), "d_out": 2 * r_out / TOP_PX_PER_MM,
                    "d_in": None if r_in is None else 2 * r_in / TOP_PX_PER_MM})
    return out, top


def merge(detections):
    """Detections of the same ring (closer than MERGE_MM) -> one ring with the median position."""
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
    rings.sort(key=lambda r: math.atan2(r["y"], r["x"]))        # in the order the base passes them
    return rings


# ------------------------------------------------------------------------------ drawing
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
    """Top-down map of the work area: robot in the middle, forward (x0) up, left (y0) left."""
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
    if LOG_DIR:                                   # every picture is kept for the report
        _saved[0] += 1
        cv2.imwrite(os.path.join(LOG_DIR, f"{_saved[0]:03d}_{name.split()[0]}.png"), img)
    if SHOW:
        cv2.imshow(name, img)
        if (cv2.waitKey(1) & 0xFF) in (ord("q"), 27):
            raise Abort()


# ------------------------------------------------------------------------------ motion planning
def plan_point(arm, xy, z=None):
    """Can the stylus come STRAIGHT DOWN onto the ring at xy, with the stylus at a fixed angle, from up to HIGH_MM
    above it (at least MIN_VERTICAL_MM)? Steepest stylus angle first. z = final tip height (default
    POINT_HEIGHT_MM above the table; after --teach: the taught depth). Returns the plan (stylus angle, target,
    joint angles at the top of that vertical line, lowest allowed height) or None (out of reach)."""
    if math.hypot(*xy) < MIN_RING_DISTANCE_MM:
        return None
    z = TABLE_Z_MM + POINT_HEIGHT_MM if z is None else z
    min_z = min(TABLE_Z_MM + 1.0, z - 1.0)
    target = np.array([xy[0], xy[1], z])
    up = np.array([0.0, 0.0, 1.0])
    out = np.array([xy[0], xy[1], 0.0]) / math.hypot(*xy) * REACH_MARGIN_MM      # 'further out' (radially)
    for pitch in PITCHES_DEG:
        qs = []
        for s in np.arange(0.0, HIGH_MM + 1e-9, STEP_MM):        # from the target upwards, as far as it goes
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
    """ONE smooth curve from the stylus pose q_start to the target: a cubic Bezier curve whose second control
    point is straight above the target, so the curve ends going straight down (the tip enters the ring
    vertically and cannot drag the paper sideways). Returns path(f) -> (point, pitch) for f = 0..1, and the length
    [mm] that sets the duration. The last WATCH_MM count SLOW_END times longer, so one min-jerk profile over
    this length is fast in the middle and enters the ring slowly (the speed changes smoothly in between)."""
    p0 = fk(q_start)[0][:3, 3]
    pitch0 = q_start[1] + 90.0 + q_start[2] + q_start[3]
    target = np.asarray(target, float)
    drop = min(APPROACH_DROP_MM, max(0.0, 0.6 * (p0[2] - target[2])))
    c2 = target + [0.0, 0.0, drop]                   # straight above the target -> vertical at the end
    c1 = p0 + 0.5 * (c2 - p0)
    us = np.linspace(0.0, 1.0, 401)
    pts = np.array([bezier(p0, c1, c2, target, u) for u in us])
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    togo = np.concatenate([np.cumsum(seg[::-1])[::-1], [0.0]])      # distance left to the target along the curve
    x = np.clip((WATCH_MM + 20.0 - togo) / 20.0, 0.0, 1.0)
    weight = 1.0 + (SLOW_END - 1.0) * x * x * (3.0 - 2.0 * x)        # the last WATCH_MM count SLOW_END times longer
    cum = np.concatenate([[0.0], np.cumsum(seg * (weight[:-1] + weight[1:]) / 2.0)])

    def path(f):
        u = float(np.interp(f * cum[-1], cum, us))
        return bezier(p0, c1, c2, target, u), pitch0 + (pitch - pitch0) * min_jerk(f)
    return path, float(cum[-1])


def gravity_levers(q):
    """How much weight each joint carries (relative): sum of mass x horizontal distance of the parts beyond it.
    Masses (relative): servo at the elbow and at the wrist 1, camera 1, each link 0.3."""
    q1, q2, q3, q4 = np.radians(q)
    T1 = dh(q1, D1, 0, math.pi / 2)
    T2 = T1 @ dh(q2 + math.pi / 2, 0, A2, 0)
    T3 = T2 @ dh(q3, 0, A3, 0)
    T4 = T3 @ dh(q4, 0, A4, 0)
    shoulder, elbow, wrist, tip = T1[:3, 3], T2[:3, 3], T3[:3, 3], T4[:3, 3]
    cam = (T4 @ np.append(CAM_IN_4, 1.0))[:3]
    out = np.array([math.cos(q1), math.sin(q1), 0.0])                     # away from the base
    parts = [((shoulder + elbow) / 2, 0.3, 1), (elbow, 1.0, 1), ((elbow + wrist) / 2, 0.3, 2), (wrist, 1.0, 2),
             ((wrist + tip) / 2, 0.3, 3), (cam, 1.0, 3)]                  # (position, mass, first joint it hangs on)
    pivots = [None, shoulder, elbow, wrist]
    lev = np.zeros(4)
    for j in (1, 2, 3):
        lev[j] = sum(m * (p - pivots[j]) @ out for p, m, k in parts if k >= j)
    return lev


class SagModel:
    """Under the arm's weight the servos stop a little short of their goal (they are P-controllers: the error
    grows with the load). Model: extra aim for joint j = c_j x the weight it carries (gravity_levers). c_j is
    fitted (least squares) to every measurement taken standing still, commanded - measured: at each close-up and
    at the bottom of each ring already done. Those last ones are taken in poses like the next target, so the
    model gets better ring by ring (a single close-up measurement is scaled up 2-3x, and so is its error)."""

    def __init__(self):
        self.bl = np.zeros(4)                       # sum of (commanded - measured) x lever
        self.ll = np.full(4, 30.0 ** 2)             # sum of lever^2 (+ a little, so tiny levers don't blow up)

    def add(self, q_cmd, q_meas):
        b = np.clip(np.asarray(q_cmd, float) - np.asarray(q_meas, float), -4.0, 4.0)
        lev = gravity_levers(q_meas)
        self.bl[1:] += b[1:] * lev[1:]              # (the base joint carries no weight)
        self.ll[1:] += lev[1:] ** 2

    def __call__(self, q):
        return np.clip(self.bl / self.ll * gravity_levers(q), -4.0, 4.0)


def approach(arm, plan, target, bias, watch=None):
    """One smooth motion along approach_path from where the servos are aiming now to target. If that curve
    can't be followed (it would leave the reach), first a joint move to straight above the ring."""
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
    """ONE smooth motion from where the arm is (above the ring after the close-up) into the middle of the ring:
    a curve that ends going straight down, fast in the middle and slow at the end, with the servo sag compensated
    on the way (measured standing still at the close-up). Then a last small correction standing still, hold,
    and straight up again. If the tip stops going down above the target it lifts RETRY_MM and tries once more:
    stopping twice at the same height means it really is resting on something (the ring's edge = off-centre)."""
    target, pitch, min_z = plan["target"], plan["pitch"], plan["min_z"]
    q_meas = arm.still()                              # the arm stands still after the close-up pictures
    arm.sag.add(q_meas if arm.goal is None else arm.goal, q_meas)
    sag = arm.sag
    first, blend = None, True
    for attempt in (1, 2):
        try:
            ramp = (lambda q, f: sag(q) * min_jerk(min(1.0, 2.0 * f))) if blend else (lambda q, f: sag(q))
            approach(arm, plan, target, ramp, watch=target[2])     # the extra aim is blended in on the way
            tip = arm.finish(target, pitch, sag(ik(target, pitch, arm.limits, -1e9)), min_z)
            if abs(tip[2] - target[2]) < 1.5:
                arm.sag.add(arm.goal, arm.at_rest)     # standing still at the target, free: teaches the sag model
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
            here = fk(arm.still())[0][:3, 3]               # (it has lifted 1 mm to stop pushing)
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
    """Straight up LIFT_MM from wherever the tip really is, in one smooth motion (out of the ring without
    dragging the paper). sag = the extra aim against servo sag (see SagModel)."""
    here = fk(arm.q())[0][:3, 3]
    top = here + [0.0, 0.0, LIFT_MM]
    low = min(here[2] - 1.0, TABLE_Z_MM + 1.0 if min_z is None else min_z)
    try:
        arm.smooth_line(here, top, pitch, LIFT_MM_S, low, bias=None if sag is None else (lambda q, f: sag(q)))
    except RobotProblem:                      # can't go straight up from here (edge of the reach): a joint move
        q_top = ik(top, pitch, arm.limits, min_z=-1e9)
        if q_top is not None:
            arm.smooth_move(q_top)


def lift_to_safety(arm):
    """After a stop: first straight up from wherever the tip is, then the look pose."""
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


# ------------------------------------------------------------------------------ the task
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
    """Where the middle of the picture (the camera's optical axis) hits the table, for joint angles q."""
    R0c, o = camera_pose(q)
    view = R0c[:, 2]
    if view[2] > -1e-6:
        return None
    return (o + (TABLE_Z_MM - o[2]) / view[2] * view)[:2]


def close_look(arm, eye, ring):
    """Look at the ring from close by (camera along the stylus direction) and measure it again. The camera is moved
    until the ring is in the MIDDLE of the picture (at most CENTER_TRIES looks). In the middle of the picture the
    measurement doesn't depend on the focal length, the lens distortion or the table height - only on where the
    camera is, and that is the same for every ring (the taught correction takes care of it)."""
    cx, cy = ring.get("cam_x", ring["x"]), ring.get("cam_y", ring["y"])     # where the camera saw it
    aim = np.array([cx, cy], float)                                          # where the camera should look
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
                off = np.array(found) - centre                    # ring <-> middle of the picture, on the table
                if np.linalg.norm(off) <= CENTER_TOL_MM:
                    break
                aim = aim + off                                   # move the camera so the ring comes to the middle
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
    """Joint angles that put the camera d mm from the table point aim (x, y), looking along the stylus direction."""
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
    for r in rings:                       # keep what the camera saw; x, y = where the stylus must go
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


# ------------------------------------------------------------------------------ teach (camera -> stylus correction)
def heading_axes(x, y):
    """Unit vectors 'away from the base' and 'to the left' at the point (x, y)."""
    phi = math.atan2(y, x)
    return np.array([math.cos(phi), math.sin(phi)]), np.array([-math.sin(phi), math.cos(phi)])


def load_correction():
    """Taught correction (away, left) [mm] and taught tip height z [mm] - or (None, None). Rings taught with the
    ring centred in the close-up are used if there are any (older ones then are ignored). With 3 or more rings the
    MEDIAN is used, so one badly judged ring doesn't pull the result away."""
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
        # many rings at different distances: does a correction that changes with distance fit clearly better?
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
    """(away, left) correction [mm] at the camera estimate xy."""
    dr = math.hypot(*xy) - corr["r0"]
    return np.array([corr["away"][0] + corr["away"][1] * dr, corr["left"][0] + corr["left"][1] * dr])


def ik_explain(p, pitch_deg, limits, min_z):
    """Like ik(), but also says WHY a position can't be reached."""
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
    """Camera estimate of a ring centre -> where the stylus must go (taught correction applied)."""
    if corr is None:
        return float(xy[0]), float(xy[1])
    u, v = heading_axes(*xy)
    da, dl = correction_at(xy, corr)
    p = np.array(xy, float) + da * u + dl * v
    return float(p[0]), float(p[1])


jog_state = {}      # current teach target (also handy for testing)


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
    approach(arm, plan, target, lambda q, f: arm.sag(q) * min_jerk(min(1.0, 2.0 * f)))   # one smooth motion
    floor = TABLE_Z_MM - TEACH_BELOW_TABLE_MM
    help_lines = ["Move the stylus into the MIDDLE of the ring:",
                  "  w / s = away from / towards the robot", "  a / d = to the robot's left / right",
                  "  r / f = up / down", "  1 / 5 = step 1 mm or 5 mm",
                  "  go down until the stylus JUST touches the paper inside the ring (don't press)",
                  "  ENTER = it is in the middle now      ESC = cancel"]
    print("\n".join(help_lines) + "\n(click on the 'teach' window first)")
    step, accepted = 1.0, False
    while True:
        jog_state["target"] = target.copy()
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
            tip = fk(arm.still())[0][:3, 3]      # where the tip REALLY is (measured joint angles), not just the goal
            break
        elif key in (27, ord("q")):
            break
        elif d:
            new = target + np.append(d[0] * u + d[1] * v, d[2])
            q, why = ik_explain(new, pitch, arm.limits, floor)
            if q is None:                       # try a slightly different stylus angle - the tip still gets there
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
        lift_vertically(arm, pitch, lambda q, b=arm.bias.copy(): b, min_z=-1e9)   # straight up, no dragging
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
            d = {"samples": []}                               # settings/version changed -> start over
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


def repeat_test(arm, eye, rounds=5):
    """How repeatable are the arm + camera? Measures the SAME ring several times, coming from a different side each
    time (like in a real run). Nothing should move in between - so the spread is what the robot itself adds."""
    print("Put ONE ring flat in front of the robot, 12-18 cm from the base, and don't touch anything until it's done.")
    rings = scan(arm, eye, TEACH_Q1_DEG)
    if not rings:
        print("No ring seen - put it about 15 cm straight in front of the robot and try again.")
        return
    ring = min(rings, key=lambda r: math.hypot(r["x"] - 150, r["y"]))
    pts = []
    for i in range(rounds):
        arm.smooth_move([(-40, 40, -20, 20, 0)[i % 5], *LOOK_Q234])       # away, and back from another side
        p = close_look(arm, eye, ring)
        if p is not None:
            pts.append(p)
    if len(pts) < 2:
        print("The ring was not seen often enough in the close-ups.")
        return
    pts = np.array(pts)
    dev = np.linalg.norm(pts - pts.mean(axis=0), axis=1)
    print(f"\nThe same ring measured {len(pts)} times: the measurements are within {dev.max():.1f} mm of their average "
          f"(typical {np.sqrt(np.mean(dev ** 2)):.1f} mm).")
    if dev.max() < 1.0:
        print("-> The arm + camera are repeatable. If the stylus still misses the middle, it's the teaching (teach "
              "4-5 rings carefully, looking straight down at the stylus) or the stylus itself (is it loose?).")
    elif dev.max() < 2.0:
        print("-> OK (the servos only move in steps of 0.29 deg, which is about 0.5-1 mm at the tip).")
    else:
        print("-> Something moves that shouldn't: is the camera firmly fixed (does its cable pull on it)? Loose "
              "screws or brackets on the arm? Is the robot standing firmly? Did the paper/ring move?")
    arm.smooth_move([0.0, *LOOK_Q234])


def check_camera(arm, eye):
    """The ArUco marker lies still on the table. Its position in the robot frame is measured from several base
    angles: with the right camera mounting all measurements agree. Also gives the table height."""
    print("Put the ArUco marker flat on the table straight in front of the robot, about 150 mm from the base, "
          "and keep it still.")
    samples = []
    for q1 in CHECK_Q1_DEG:
        arm.smooth_move([q1, *LOOK_Q234])
        imgs = eye.grab(3)
        qm = arm.q()
        seen = 0
        for img in imgs:
            found = A.detect(img)
            if not found:
                continue
            pose = A.marker_pose(found[1][0], MARKER_SIZE_MM, eye.K, np.zeros(5))
            if pose is not None:
                samples.append((qm, pose[1].ravel()))
                seen += 1
        vis = imgs[-1].copy()
        found = A.detect(vis)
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
    ap.add_argument("--repeat-test", action="store_true", help="measure the same ring 5 times: how repeatable is it?")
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
        arm.q()                                    # are all servos OK before we start?
        if args.check_camera:
            check_camera(arm, eye)
        elif args.teach:
            teach(arm, eye)
        elif args.repeat_test:
            repeat_test(arm, eye)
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
