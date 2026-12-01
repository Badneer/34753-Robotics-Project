# Method for Problem 11d

The task combines the camera model, measured joint angles, forward and inverse
kinematics, and a taught residual correction. All task positions and dimensions
are in **millimeters** and joint angles are in **degrees** at the Python interfaces.

## Frames and robot geometry

Frame 0 is fixed to the robot base. At base angle zero, +x points forward, +y left,
and +z upward. Frame 4 is at the modeled stylus tip; its x-axis points along the
stylus. Frame 5 has the same orientation as frame 4 and its origin at the camera
center. The optical camera frame c uses x right, y down, and z forward.

`ring_task.fk` uses standard Denavit–Hartenberg transforms:

| Link | theta | d (mm) | a (mm) | alpha |
| --- | --- | --- | --- | --- |
| 1 | q1 | 50 | 0 | 90° |
| 2 | q2 + 90° | 0 | 93 | 0° |
| 3 | q3 | 0 | 93 | 0° |
| 4 | q4 | 0 | 50 | 0° |

Thus `T04 = A1 A2 A3 A4` and `T05 = T04 T45`, where `T45` translates by
`CAM_IN_4 = [-15, 45, 0]` mm. The optical rotation is
`R0c = R05 R_5C_UPRIGHT Rz(camera_roll)`; `camera_pose` returns this rotation and
the camera center `o` in frame 0. Positions are inferred from **measured** servo
angles, not just commanded angles. Joint zero offsets are in `MyRobot.py`.
The +90° shoulder convention here must be retained when comparing with earlier
symbolic calculations.

## Camera calibration and the table plane

`calibrate_focal.py` estimates one shared focal length `fx = fy = f` and the first
radial distortion coefficient `k1` from views of a tilted square marker. It holds
the principal point at the image center and other distortion coefficients at zero.
`vision.load_intrinsics` scales f by the ratio of current to calibration image
width. Use the same image geometry/aspect ratio as calibration.

The task removes lens distortion before localization. With calibrated matrix K,
robot-to-camera rotation `Rc0 = R0c.T`, and a table point

```text
p(a,b) = p0 + a*u + b*v
p0 = [0, 0, TABLE_Z_MM]
u  = [cos(q1), sin(q1), 0]      forward at the current base heading
v  = [-sin(q1), cos(q1), 0]     left at the current base heading
```

the undistorted image projection is the planar homography:

```text
lambda * [pixel_x, pixel_y, 1] = G * [a, b, 1]
G = K * [Rc0*u, Rc0*v, Rc0*(p0-o)]
```

`table_view` uses this mapping to warp the table into a top view at 2 pixels/mm.
This supplies metric positions from one image because the ring is assumed to lie
on a **known plane**; it is not general monocular depth recovery. Raised or tilted
rings violate the model. The ArUco marker is used for intrinsics and the optional
mounting/table check, but is not required in the normal scan.

## Ring detection and close-up refinement

`vision.find_rings` blurs the top view, tries Otsu and adaptive thresholds,
extracts contours, and filters by size, circularity, and radial consistency.
Concentric inner and outer contours are grouped to estimate a center and hole.
The main task accepts contour diameters of 12–90 mm. A circular contour without a
resolved hole can still be returned, so visual confirmation remains useful.

The scan uses base angles `[-75, -50, -25, 0, 25, 50, 75]` degrees with
`q2,q3,q4 = [30,-100,-90]` degrees and three pictures per view. Detections within
20 mm are grouped; a group needs at least two picture detections, and its final
position and diameters use medians. These detections need not come from distinct
base poses. Rings closer than 70 mm to the base are excluded. Rings very close
together can merge into one detection.

For each reachable ring, `close_look` tries a downward-looking pose, initially
100 mm from the target at −90° pitch, with alternate distances and pitches if
needed. It uses five pictures per look and up to three centering attempts.
Centering reduces sensitivity to image-scale and distortion errors, particularly
with a vertical optical axis, but mounting and kinematic errors remain. If the
close-up cannot be obtained, the implementation retains the scan estimate.

## Inverse kinematics and reachability

For target `(x,y,z)` and stylus pitch `psi`, the elbow-up solution is computed from:

```text
q1 = atan2(y, x)
rw = hypot(x,y) - A4*cos(psi)
zw = z - A4*sin(psi) - D1
c3 = (rw^2 + zw^2 - A2^2 - A3^2) / (2*A2*A3)
s3 = -sqrt(1-c3^2)
q3 = atan2(s3, c3)
theta2 = atan2(zw,rw) - atan2(A3*s3, A2+A3*c3)
q2 = theta2 - 90 degrees
q4 = psi - theta2 - q3
```

The equations use radians internally. Unreachable geometry, configured joint
limits, and minimum tip height reject a candidate. `Arm` intersects the driver's
joint limits with `SAFE_JOINT_LIMITS`. `plan_point` tries pitches from −90° toward
−40° and checks the vertical approach in 2 mm steps, including a 4 mm radial
margin. It requires at least 30 mm of reachable vertical approach and seeks up
to 100 mm. These checks do not constitute a full obstacle-collision model.

## Taught correction and endpoint height

Teaching measures the residual between the close-up ring estimate and the
stylus tip when the operator has centered it and just touched the paper. The XY
residual is stored in radial coordinates: **away from the base** and **left around
the base**. At a new target, the correction is rotated back into base XY using
that target's heading.

`load_correction` first checks the correction version, camera roll, table height,
and scan pose. It prefers samples labeled `centred`. Three or more samples use
the componentwise median; one or two use the mean. With enough samples spanning
distance, the implementation can select a linear radial correction if its fit
improves substantially. The endpoint height is the median taught tip z plus
`POINT_ABOVE_TAUGHT_MM = 1.5`. Without teaching it is the table height plus 5 mm.

The committed sample set contains 13 historical samples, of which the three
`centred` samples are currently selected. Their median correction is approximately
**−4.97 mm away, −17.82 mm left** and median taught tip z is **−18.28 mm**. The
normal target is therefore about **−16.78 mm** in the model. These negative
heights are empirical model coordinates, not a command to physically penetrate
the table by that distance. They depend on this robot's geometry and teaching
and must not be transferred blindly to a changed setup.

## Motion and feedback

Joint moves and Cartesian paths use minimum-jerk time scaling:

```text
s(tau) = 10*tau^3 - 15*tau^4 + 6*tau^5,   0 <= tau <= 1
```

The approach is a cubic Bezier curve with its last control point above the target,
so the final tangent is vertical. The last part is slowed. IK supplies streamed
joint targets, nominally at 30 Hz, with synchronized servo writes when available.
If the curved approach leaves the reachable region, the code can first move to
the planned pose above the ring.

`SagModel` learns residual servo-angle offsets during the run, using measured
settled angles and a simplified gravity-lever model. Small final corrections
reduce the remaining modeled tip error. Descent monitoring infers a possible
contact from stalled height progress, can lift and retry once, then holds and
lifts vertically. This feedback uses servo encoders and the same kinematic model;
it is not an independent force or physical endpoint measurement.

For hole diameter D and stylus diameter d, the ideal radial clearance is
`(D-d)/2`. Localization, kinematic, servo, and teaching errors must fit inside that
clearance. The software's inferred target height therefore complements observation
of the physical touch.
