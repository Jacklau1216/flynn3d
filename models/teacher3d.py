import numpy as np
import math
from core.utils3d import wrap_pi


class PIDState:
    def __init__(self):
        self.integral = 0.0
        self.last_error = 0.0
        self.z_integral = 0.0
        self.z_last_error = 0.0


def pid_line_follower(
    xyz: np.ndarray,          # Current [x, y, z]
    yaw: float,               # Current heading (rad)
    start_xyz: np.ndarray,    # Point A (segment start [x, y, z])
    target_wp: np.ndarray,    # Point B (target waypoint [x, y, z])
    state: PIDState,          # Persistent PID memory
    dt: float = 0.02,         # Time step
    return_yaw_rate: bool = True,
    max_yaw_rate: float = 2.0,
    max_v_z: float = 1.0,
) -> np.ndarray:
    """
    3D Stanley + Altitude PD line follower for MuJoCoTwoCam3DEnv.

    Returns:
        If return_yaw_rate=True (default, plugs directly into env.step):
            np.ndarray([v_fwd, yaw_rate_norm, v_z_norm]) in [-1, 1]
        If return_yaw_rate=False:
            np.ndarray([v_fwd, steering_angle, v_z_norm])
    """
    xyz = np.asarray(xyz, dtype=np.float32)
    target_wp = np.asarray(target_wp, dtype=np.float32)
    if start_xyz is None:
        start_xyz = xyz.copy()
    else:
        start_xyz = np.asarray(start_xyz, dtype=np.float32)
    if state is None:
        state = PIDState()

    # --- 1. Horizontal (XY) Stanley Controller ---
    path_xy = target_wp[:2] - start_xyz[:2]
    robot_xy = xyz[:2] - start_xyz[:2]
    path_xy_len = float(np.linalg.norm(path_xy))

    if path_xy_len > 1e-4:
        path_unit_xy = path_xy / path_xy_len
        # 2D cross-track error
        cte = float(path_unit_xy[0] * robot_xy[1] - path_unit_xy[1] * robot_xy[0])
        target_yaw = math.atan2(path_xy[1], path_xy[0])
        # Progress along XY segment in [0, 1] for 3D altitude interpolation
        s = float(np.clip(np.dot(robot_xy, path_unit_xy) / path_xy_len, 0.0, 1.0))
    else:
        cte = 0.0
        target_yaw = yaw
        s = 1.0

    # Forward speed (slow down when turning sharply or nearly vertical move)
    heading_err = wrap_pi(target_yaw - yaw)
    if path_xy_len > 0.15 and abs(heading_err) < math.radians(60):
        # speed_cap = min(1.0, path_xy_len * 0.95)  # slows down near goal -> zero orbiting
        speed_cap = 1.0
        v_fwd = float(np.clip(speed_cap * math.cos(heading_err), 0.05, 1.0))
        # print(f"v_fwd: {v_fwd:.3f}, heading_err: {math.degrees(heading_err):.1f} speed_cap: {speed_cap:.3f}, path_xy: {path_xy_len:.3f}")
    else:
        v_fwd = 0.1

    k_cte = 1.0
    cte_correction = math.atan2(k_cte * -cte, max(v_fwd, 0.1))
    steering_angle = wrap_pi(heading_err + cte_correction)

    # --- 2. Vertical (Z) Altitude Controller ---
    # Track interpolated Z along the 3D segment blended toward target_wp[2]
    lookahead_s = min(1.0, s + 0.25)
    # desired_z = (1.0 - lookahead_s) * start_xyz[2] + lookahead_s * target_wp[2]
    desired_z = float(target_wp[2])
    z_err = desired_z - float(xyz[2])
    kp_z = 2.5
    kd_z = 0.15
    z_deriv = (z_err - state.z_last_error) / max(dt, 1e-6)
    state.z_last_error = z_err
    v_z_norm = float(np.clip((kp_z * z_err + kd_z * z_deriv) / max(max_v_z, 1e-6), -1.0, 1.0))

    if return_yaw_rate:
        kp_yaw = 2.0
        yaw_rate_norm = float(np.clip((kp_yaw * steering_angle) / max(max_yaw_rate, 1e-6), -1.0, 1.0))
        return np.array([v_fwd, yaw_rate_norm, v_z_norm], dtype=np.float32)

    return np.array([v_fwd, steering_angle, v_z_norm], dtype=np.float32)
