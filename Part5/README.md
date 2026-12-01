# Part 5 — Find a ring and touch its center

Problem 11d uses the arm-mounted camera to locate a ring and guide the stylus into
its middle. The team has confirmed this behavior on the robot. The saved camera
calibration and taught correction are kept unchanged.

## Files

| File | Purpose |
| --- | --- |
| `ring_task.py` | Scan, localize, plan, and move the stylus |
| `MyRobot.py` | Communication with the four AX-12A joint servos |
| `vision.py` | Camera access, calibration loading, marker and ring detection |
| `calibrate_focal.py` | Camera calibration using a tilted ArUco marker |
| `camera_preview.py` | View a camera without moving the arm |
| `camera_focal_robot.json` | Saved camera intrinsics |
| `ring_correction.json` | Saved camera-to-stylus correction and taught height |
| [THEORY.md](THEORY.md) | Calculations and method for the report |

## Setup

From the repository root, create and activate a virtual environment:

```sh
python -m venv .venv
```

Windows PowerShell: `.\.venv\Scripts\Activate.ps1`

Linux/macOS: `source .venv/bin/activate`

Then install the dependencies and enter Part5:

```sh
python -m pip install -r Part5/requirements.txt
cd Part5
```

Use `opencv-contrib-python` for ArUco and GUI support; avoid installing another
OpenCV package in the same environment. The requirements give compatible ranges,
not the exact versions from the robot laptop.

Connect robot power, the servo USB interface, and the camera. Close other programs
using the camera or servo port. Keep the base, camera, stylus, and paper fixed.

| Setting | Location | Current value |
| --- | --- | --- |
| Servo port | `DYNAMIXEL_PORT` environment variable or `MyRobot.DEVICENAME` | `COM9` |
| Protocol / baud rate | `MyRobot.py` | 1.0 / 1,000,000 |
| Joint IDs / zero offsets | `MyRobot.__init__` | IDs 1–4 / 150° each |
| Camera index / backend | Top of `vision.py` | Index 0; MSMF on Windows, ANY elsewhere |
| Table height / camera roll | Top of `ring_task.py` | 0 mm / 0° |

To change the serial port, use `$env:DYNAMIXEL_PORT = "COM9"` in PowerShell or
`export DYNAMIXEL_PORT=/dev/ttyACM0` in a Linux shell, with your actual port.

Check the camera with `python camera_preview.py`. To try another index, run
`python camera_preview.py 1`. Set the working index in `vision.py`. On Windows,
try `--driver dshow` if MSMF fails, then set the backend in `vision.py` too.
Press **q** or **Esc** to close the preview.

## Run the working task

Keep the supplied JSON files when using the same physical setup. Place a dark
ring on light, flat paper approximately **120–180 mm in front of the base**.
Start near 150 mm. The hole should be wider than the stylus. No ArUco marker is
needed during a normal run.

```sh
python ring_task.py --scan-only
python ring_task.py
```

The first command moves the arm through the scan and shows detected rings and
reachability. Confirm that the map matches the ring. The second runs the full
sequence: scan, close-up, correction, approach, touch, hold, and lift. If a close-up
is unavailable, the task uses the scan estimate. It returns to the look pose.

Images are saved in `runs/YYYYMMDD_HHMMSS/`, which is ignored by Git. Observe the
physical touch and record a video for the report; a completion message alone does
not measure touch accuracy.

Constructing `MyRobot` commands the arm toward joint zero. All task modes except
`--forget-teach` move the robot. Keep the motion area clear. Press **q** or **Esc**
in a task image window, or Ctrl+C, to request a stop. A keyboard stop attempts to
lift the arm; servo errors stop the task. Shutdown does not disable servo torque.

Use `python ring_task.py --no-gui` to suppress task windows while retaining image
saving; stop it with Ctrl+C. Teaching requires a GUI. Select one task mode per run.

## Recalibrate after changing the setup

Back up the two JSON files first. For the existing working setup, recalibration
is not part of the ordinary run procedure.

1. **Camera intrinsics:** use a marker with a 40 mm black-square side, excluding
   its white border. Run `python calibrate_focal.py --size 40`. Keep the camera
   stationary and tilt the marker left/right/up/down at different image positions.
   Hold still for automatic capture; **q** finishes early. This writes
   `camera_focal_robot.json`. Use the default camera selection: passing an explicit
   camera index writes a different file which the task does not load.
2. **Mounting and table:** put the marker flat about 150 mm in front of the robot.
   Run `python ring_task.py --check-camera`. Review the printed camera roll and
   table height, then edit `CAMERA_ROLL_DEG` and `TABLE_Z_MM` in `ring_task.py`.
   The command does not save these values automatically.
3. **Stylus correction:** after backing up the old correction, run
   `python ring_task.py --forget-teach`, then `python ring_task.py --teach`.
   Place one ring 120–180 mm in front of the base. Focus the teaching window.
   Use **w/s** away/toward the base, **a/d** left/right, **r/f** up/down, and
   **1/5** for 1/5 mm steps. Press **Enter** when centered and just touching the
   paper, or **Esc** to cancel. Repeat teaching for 3–4 placements near/far/left/right.
4. Repeat scan-only and then the full task.

Teaching appends compatible samples and prefers centered close-up samples. The
normal target is 1.5 mm above the median taught tip height. Without a usable
correction, the nominal target is 5 mm above the modeled table and may stop above
the paper. Table/mounting changes can invalidate the saved correction.

If no ring is found, check lighting, camera selection, and placement; accepted
diameters are 12–90 mm. If the stylus consistently misses, check mounting and
teaching. Variable results call for checking loose brackets, stylus, base, and
paper. Keep the existing joint limits and contact checks when troubleshooting.
