import numpy as np
import math
import torch
from typing import Tuple, Optional
import mujoco

from core.utils3d import wrap_pi
from core.vfhplus3d import VFHPlusPlanner
from models.teacher3d import pid_line_follower, PIDState


# ----------------------------
# Teacher: Fast 3D VFH+ Planner (with Path Caching) + 3D Stanley/PD + 3D Recovery
# ----------------------------
class PlannerAnalyticTeacher:
    def __init__(
        self,
        arena_half_extent: float,
        z_min: float = 0.3,
        z_max: float = 3.7,
        cell_size: float = 0.25,
        robot_radius: float = 0.18,
        safety_margin: float = 0.15,
        obstacle_box_half: Tuple[float, float] = (0.4, 0.4),
        obstacle_cylinder_radius: float = 0.4,
        k_nearest_obs: int = 5,
        device: str = "cpu",
        recovery_turn_steps: int = 5,
        recovery_back_steps: int = 40,
        recovery_forward_steps: int = 6,
        recovery_cooldown_steps: int = 15,
        stuck_min_progress: float = 0.002,
        stuck_requires_forward_cmd: bool = True,
        include_collision_flag: bool = False,
        replan_interval: int = 5,
    ):
        self.device = torch.device(device)
        self.k = int(k_nearest_obs)
        self.include_collision_flag = bool(include_collision_flag)
        self.obstacle_disc_r = float(obstacle_cylinder_radius)
        self.z_min = float(z_min)
        self.z_max = float(z_max)
        self.replan_interval = max(1, int(replan_interval))

        # Fast 3D VFH+ Planner
        self.planner = VFHPlusPlanner(
            arena_half_extent=float(arena_half_extent),
            z_min=self.z_min,
            z_max=self.z_max,
            robot_radius=robot_radius,
            safety_dist=safety_margin,
            goal_threshold=max(0.3, float(cell_size)),
        )

        self._prev_bad_contact = False
        self._rec_phase = None
        self._rec_step_count = 0
        self._rec_turn_dir = 1.0
        self._rec_z_dir = 0.0
        self.contact_point = None
        self.contact_angle = 0.0

        self.recovery_turn_steps = int(recovery_turn_steps)
        self.recovery_back_steps = int(recovery_back_steps)
        self.recovery_forward_steps = int(recovery_forward_steps)
        self.stuck_min_progress = float(stuck_min_progress)
        self.pid_state = PIDState()

        self._xyz_prev = None
        self._path = None
        self._step_counter = 0

    @staticmethod
    def _get_base_xyz_yaw(env) -> Tuple[np.ndarray, float]:
        xyz = env._base_xyz().astype(np.float32)
        yaw = float(env._base_yaw())
        return xyz, yaw

    @staticmethod
    def _get_goal_xyz(env) -> np.ndarray:
        return np.array(env._goal_xyz, dtype=np.float32)

    @staticmethod
    def _get_obstacles_xy(env) -> np.ndarray:
        return np.array(env._obstacle_xy[: env.n_obstacles], dtype=np.float32)

    @staticmethod
    def _get_h_obstacles_pose(env) -> Optional[np.ndarray]:
        if hasattr(env, "_h_obstacle_pose") and getattr(env, "n_horiz_obstacles", 0) > 0:
            return np.array(env._h_obstacle_pose[: env.n_horiz_obstacles], dtype=np.float32)
        return None

    def _bad_contact_edge(self, env):
        bad, self.contact_point, self.contact_angle = env._has_collision()
        if self.contact_angle is None:
            self.contact_angle = 0.0
        rising = bad and (not self._prev_bad_contact)
        self._prev_bad_contact = bad
        return bad, rising

    def _choose_recovery_dirs(self, xyz: np.ndarray) -> Tuple[float, float]:
        turn_dir = -1.0 if self.contact_angle > 0 else 1.0
        z_dir = 0.0
        if self.contact_point is not None and len(self.contact_point) >= 3:
            dz = float(self.contact_point[2] - xyz[2])
            if dz > 0.05:
                z_dir = -0.4
            elif dz < -0.05:
                z_dir = 0.4
            else:
                mid_z = 0.5 * (self.z_min + self.z_max)
                z_dir = 0.2 if xyz[2] < mid_z else -0.2
        return turn_dir, z_dir

    def _recovery_action(self, phase: str, turn_dir: float, z_dir: float) -> np.ndarray:
        if phase == "turn":
            v, w, vz = 0.0, float(np.clip(0.8 * turn_dir, -1.0, 1.0)), z_dir
        elif phase == "back":
            v, w, vz = -0.35, float(np.clip(0.1 * turn_dir, -1.0, 1.0)), z_dir
        else:
            v, w, vz = 0.7, 0.0, 0.0
        return np.array([v, w, vz], dtype=np.float32)

    def _start_recovery(self, xyz: np.ndarray):
        self._rec_turn_dir, self._rec_z_dir = self._choose_recovery_dirs(xyz)
        self._rec_phase = "back"
        self._rec_step_count = 0
        self._path = None  # Force replan after recovery

    def _step_recovery(self):
        a = self._recovery_action(self._rec_phase, self._rec_turn_dir, self._rec_z_dir)
        replan = False
        self._rec_step_count += 1
        if self._rec_step_count < self.recovery_back_steps:
            self._rec_phase = "back"
        elif self._rec_step_count < self.recovery_back_steps + self.recovery_turn_steps:
            self._rec_phase = "turn"
        else:
            self._rec_phase = None
            self._rec_step_count = 0
            replan = True
        return a, replan

    def _should_trigger_recovery(self, env) -> bool:
        if self._rec_phase is not None:
            return False
        _, rising = self._bad_contact_edge(env)
        return rising

    def teleport_robot_safely(self, env, max_tries: int = 20) -> bool:
        """Teleport robot to a random nearby 3D position within arena bounds."""
        curr_xyz, curr_yaw = self._get_base_xyz_yaw(env)
        arena = self.planner.arena_half_extent - 0.5

        for _ in range(max_tries):
            pos_noise = np.array(
                [
                    np.random.uniform(-0.6, 0.6),
                    np.random.uniform(-0.6, 0.6),
                    np.random.uniform(-0.3, 0.3),
                ],
                dtype=np.float32,
            )
            yaw_noise = np.random.uniform(-math.pi / 2, math.pi / 2)
            test_xyz = curr_xyz + pos_noise
            test_yaw = wrap_pi(curr_yaw + yaw_noise)

            if (
                abs(test_xyz[0]) < arena
                and abs(test_xyz[1]) < arena
                and (self.z_min + 0.2) < test_xyz[2] < (self.z_max - 0.2)
            ):
                qpos = env.data.qpos.copy()
                qvel = env.data.qvel.copy()
                env.place_robot(test_xyz[0], test_xyz[1], test_xyz[2], test_yaw, qpos, qvel)
                mujoco.mj_forward(env.model, env.data)
                self._path = None
                return True
        return False

    def act(self, env) -> np.ndarray:
        xyz, yaw = self._get_base_xyz_yaw(env)
        goal = self._get_goal_xyz(env)
        obs_xy = self._get_obstacles_xy(env)
        h_obs_pose = self._get_h_obstacles_pose(env)
        dt = env.model.opt.timestep * env.frame_skip

        if self._rec_phase is not None:
            a_cmd, _ = self._step_recovery()
        else:
            xy_dist_to_goal = float(np.linalg.norm(goal[:2] - xyz[:2]))
            if xy_dist_to_goal < 1.0:
                # Directly climb/descend to goal (avoids VFH+ pitch clamp & circling)
                self._path = [xyz, goal]
                start_wp = xyz
                wp = goal
            else:
                # Replan only every replan_interval steps or when close to active waypoint
                self._step_counter += 1
                need_replan = (
                    self._path is None
                    or len(self._path) < 2
                    or (self._step_counter % self.replan_interval == 0)
                    or float(np.linalg.norm(self._path[1] - xyz)) < 0.35
                )
                if need_replan:
                    self._path = self.planner.plan(
                        start_xyz=xyz,
                        goal_xyz=goal,
                        obstacles_xy=obs_xy,
                        obstacle_radius=self.obstacle_disc_r,
                        current_yaw=yaw,
                        h_obstacles_pose=h_obs_pose,
                    )

                if self._path is None or len(self._path) < 2:
                    start_wp = xyz
                    wp = goal
                else:
                    start_wp = self._path[0]
                    wp = self._path[1]

            # Compute 3D action: [v_fwd, yaw_rate, v_z] in [-1, 1]
            a_cmd = pid_line_follower(
                xyz=xyz,
                yaw=yaw,
                start_xyz=start_wp,
                target_wp=wp,
                state=self.pid_state,
                dt=dt,
                return_yaw_rate=True,
            )

            # Visualization
            env.path_to_draw = self._path if self._path is not None else [xyz, wp]
            env.target_to_draw = wp

        # Check for new collisions / stalls to trigger 3D recovery
        # (Pass `xyz` too if you updated `_should_trigger_recovery(self, env, xyz)`)
        if self._should_trigger_recovery(env):
            self._start_recovery(xyz)
            a_cmd, _ = self._step_recovery()

        self._xyz_prev = xyz.copy()
        return a_cmd

    def reset_pid(self):
        self.pid_state = PIDState()

    def reset(self):
        self._xyz_prev = None
        self._prev_bad_contact = False
        self._rec_phase = None
        self._rec_step_count = 0
        self._rec_z_dir = 0.0
        self._step_counter = 0
        self.pid_state = PIDState()
        self._path = None
        if hasattr(self.planner, "prev_steering_yaw"):
            self.planner.prev_steering_yaw = 0.0
        if hasattr(self.planner, "prev_steering_pitch"):
            self.planner.prev_steering_pitch = 0.0
        if hasattr(self.planner, "prev_path_dir"):
            self.planner.prev_path_dir = None
