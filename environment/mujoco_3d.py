import math
from pathlib import Path
import numpy as np
import gymnasium as gym
from gymnasium import spaces

import mujoco
from mujoco import MjModel, MjData, Renderer
import glfw
import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def wrap_pi(a: float) -> float:
    return (a + math.pi) % (2 * math.pi) - math.pi


def action_3d_to_ctrl(
    action: np.ndarray,
    yaw: float,
    max_v_xy: float = 1.5,
    max_yaw_rate: float = 2.0,
    max_v_z: float = 1.0,
) -> np.ndarray:
    """Map normalized 3D action [v_forward, yaw_rate, v_z] in [-1, 1] to [vx, vy, vz, yaw_rate]."""
    v_fwd = float(np.clip(action[0], -1.0, 1.0)) * max_v_xy
    yaw_rate = float(np.clip(action[1], -1.0, 1.0)) * max_yaw_rate
    v_z = float(np.clip(action[2], -1.0, 1.0)) * max_v_z

    vx = v_fwd * math.cos(yaw)
    vy = v_fwd * math.sin(yaw)
    return np.array([vx, vy, v_z, yaw_rate], dtype=np.float32)


class MuJoCoTwoCam3DEnv(gym.Env):
    """3D flying agent with two stereo cameras, vertical & horizontal obstacles (MuJoCo 3.x)."""

    metadata = {"render_modes": ["human", "rgb_array"]}

    TEXTURE_XML_BY_MODE = {
        "checker": "mujoco_model_random_obstacles_3d.xml",
        "realistic": "mujoco_model_random_obstacles_3d_realistic.xml",
    }

    def __init__(
        self,
        width=84,
        height=84,
        max_episode_steps=600,
        n_obstacles=20,
        n_horiz_obstacles=10,
        goal_radius=0.8,
        goal_bonus=10.0,
        ctrl_penalty=1e-3,
        contact_penalty=0.5,
        arena_half_extent=5.0,
        arena_z_min=0.3,
        arena_z_max=3.7,
        seed=None,
        render_mode=None,
        explore_binsize=0.25,
        time_penalty=5e-3,
        prog_scale=5.0,
        frame_skip=10,
        stall_threshold=0.002,
        stall_limit=50,
        end_on_collision=False,
        texture_mode="checker",
    ):
        super().__init__()

        if texture_mode not in self.TEXTURE_XML_BY_MODE:
            raise ValueError(
                f"Unknown texture_mode={texture_mode!r}; expected one of "
                f"{sorted(self.TEXTURE_XML_BY_MODE)}"
            )
        self.texture_mode = texture_mode

        self.W, self.H = int(width), int(height)
        self.max_steps = int(max_episode_steps)

        if n_obstacles > 20:
            raise ValueError(f"n_obstacles={n_obstacles} exceeds XML placeholders (20).")
        if n_horiz_obstacles > 10:
            raise ValueError(f"n_horiz_obstacles={n_horiz_obstacles} exceeds XML placeholders (10).")

        self.n_obstacles = int(n_obstacles)
        self.n_horiz_obstacles = int(n_horiz_obstacles)
        self.goal_radius, self.goal_bonus = float(goal_radius), float(goal_bonus)
        self.ctrl_penalty, self.contact_penalty = float(ctrl_penalty), float(contact_penalty)
        self.arena = float(arena_half_extent)
        self.z_min = float(arena_z_min)
        self.z_max = float(arena_z_max)
        self.render_mode = render_mode
        self.explore_binsize = float(explore_binsize)
        self.time_penalty = float(time_penalty)
        self.prog_scale = float(prog_scale)
        self.frame_skip = int(frame_skip)
        self.stall_threshold = float(stall_threshold)
        self.stall_limit = int(stall_limit)
        self.end_on_collision = bool(end_on_collision)

        xml_name = self.TEXTURE_XML_BY_MODE[texture_mode]
        self.model = mujoco.MjModel.from_xml_path(str(Path(__file__).with_name(xml_name)))
        self.data = MjData(self.model)

        # Offscreen renderer for stereo cameras
        self.renderer = Renderer(self.model, self.W, self.H)

        # Manual GLFW viewer setup
        self.window = None
        self._view_cam = mujoco.MjvCamera()
        self._view_opt = mujoco.MjvOption()
        self._view_scn = mujoco.MjvScene(self.model, maxgeom=10000)
        self._view_ctx = None

        mujoco.mjv_defaultCamera(self._view_cam)
        mujoco.mjv_defaultOption(self._view_opt)
        self._view_cam.distance = 18.0
        self._view_cam.lookat[:] = [0, 0, 1.5]
        self._view_cam.elevation = -45
        self._view_cam.azimuth = 90

        self.path_to_draw = None
        self.target_to_draw = None

        self.np_random, _ = gym.utils.seeding.np_random(seed)

        # --- Robot & Goal IDs ---
        self.base_body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "base")
        self.goal_site_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "goal_site")
        self.cam_left_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_CAMERA, "cam_left")
        self.cam_right_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_CAMERA, "cam_right")

        self.base_x_jid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "base_x")
        self.base_y_jid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "base_y")
        self.base_z_jid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "base_z")
        self.base_yaw_jid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "base_yaw")

        self._base_x_adr = self.model.jnt_qposadr[self.base_x_jid]
        self._base_y_adr = self.model.jnt_qposadr[self.base_y_jid]
        self._base_z_adr = self.model.jnt_qposadr[self.base_z_jid]
        self._base_yaw_adr = self.model.jnt_qposadr[self.base_yaw_jid]
        self._base_z0 = float(self.model.body_pos[self.base_body_id, 2])

        # --- Vertical Obstacle IDs ---
        self._obstacle_xy = np.zeros((self.n_obstacles, 2), np.float32)
        self.obstacle_ids = [
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, f"obstacle{i}")
            for i in range(self.n_obstacles)
        ]
        self.obstacle_x_joint_ids = [
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, f"obstacle{i}_x")
            for i in range(self.n_obstacles)
        ]
        self.obstacle_y_joint_ids = [
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, f"obstacle{i}_y")
            for i in range(self.n_obstacles)
        ]
        self._obstacle_x_qposadr = np.array(
            [self.model.jnt_qposadr[jid] for jid in self.obstacle_x_joint_ids], dtype=np.int32
        )
        self._obstacle_y_qposadr = np.array(
            [self.model.jnt_qposadr[jid] for jid in self.obstacle_y_joint_ids], dtype=np.int32
        )

        # --- Horizontal Obstacle IDs ---
        self._h_obstacle_pose = np.zeros((self.n_horiz_obstacles, 4), np.float32)  # [x, y, z, yaw]
        self.h_obstacle_ids = [
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, f"h_obstacle{i}")
            for i in range(self.n_horiz_obstacles)
        ]
        self.h_obstacle_body_ids = [
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, f"h_obstacle{i}_body")
            for i in range(self.n_horiz_obstacles)
        ]
        self.h_obs_x_jids = [
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, f"h_obstacle{i}_x")
            for i in range(self.n_horiz_obstacles)
        ]
        self.h_obs_y_jids = [
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, f"h_obstacle{i}_y")
            for i in range(self.n_horiz_obstacles)
        ]
        self.h_obs_z_jids = [
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, f"h_obstacle{i}_z")
            for i in range(self.n_horiz_obstacles)
        ]
        self.h_obs_yaw_jids = [
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, f"h_obstacle{i}_yaw")
            for i in range(self.n_horiz_obstacles)
        ]
        self._h_obs_x_adr = np.array([self.model.jnt_qposadr[j] for j in self.h_obs_x_jids], dtype=np.int32)
        self._h_obs_y_adr = np.array([self.model.jnt_qposadr[j] for j in self.h_obs_y_jids], dtype=np.int32)
        self._h_obs_z_adr = np.array([self.model.jnt_qposadr[j] for j in self.h_obs_z_jids], dtype=np.int32)
        self._h_obs_yaw_adr = np.array([self.model.jnt_qposadr[j] for j in self.h_obs_yaw_jids], dtype=np.int32)
        self._h_obs_z0 = np.array(
            [self.model.body_pos[bid, 2] for bid in self.h_obstacle_body_ids], dtype=np.float32
        )

        # --- Spaces ---
        self.k_nearest = 5
        # Action: [v_forward, yaw_rate, v_z] in [-1, 1]
        self.action_space = spaces.Box(-1.0, 1.0, (3,), np.float32)
        self.observation_space = spaces.Dict(
            {
                "cam_left": spaces.Box(0, 255, (self.H, self.W, 3), np.uint8),
                "cam_right": spaces.Box(0, 255, (self.H, self.W, 3), np.uint8),
                "sensors": spaces.Dict(
                    {
                        "vec_to_goal": spaces.Box(-np.inf, np.inf, (3,), np.float32),
                        "collision": spaces.Box(0.0, 1.0, (1,), np.float32),
                        "wind_direction": spaces.Box(-1.0, 1.0, (3,), np.float32),
                    }
                ),
                # 3(pos) + 2(yaw cos/sin) + 1(speed) + 3(goal) + 5*3(k nearest obs) = 24
                "privileged": spaces.Box(-np.inf, np.inf, (24,), np.float32),
            }
        )

        # State
        self._goal_xyz = np.zeros(3, np.float32)
        self._prev_xyz = np.zeros(3, np.float32)
        self._speed = 0.0
        self._t = 0
        self.visited = set()
        self._last_action = np.zeros(3, np.float32)

        self.reset(seed=seed)

    # ---------------- Placement Helpers ----------------
    def place_obstacles(self, qpos, min_spacing=1.5, wall_margin=0.6, max_attempts=1024, lock_eps=1e-4):
        if not self.obstacle_ids:
            return
        lo, hi = -self.arena + wall_margin, self.arena - wall_margin
        placed = []
        for idx in range(self.n_obstacles):
            for _ in range(max_attempts):
                ox = self.np_random.uniform(lo, hi)
                oy = self.np_random.uniform(lo, hi)
                if all(np.hypot(ox - px, oy - py) >= min_spacing for px, py in placed):
                    qpos[self._obstacle_x_qposadr[idx]] = ox
                    qpos[self._obstacle_y_qposadr[idx]] = oy
                    self._obstacle_xy[idx] = [ox, oy]
                    self.model.jnt_range[self.obstacle_x_joint_ids[idx], :] = [ox - lock_eps, ox + lock_eps]
                    self.model.jnt_range[self.obstacle_y_joint_ids[idx], :] = [oy - lock_eps, oy + lock_eps]
                    placed.append((ox, oy))
                    break
            else:
                raise RuntimeError("Failed to place vertical obstacles.")

    def place_horizontal_obstacles(self, qpos, wall_margin=1.5, lock_eps=1e-4):
        if not self.h_obstacle_ids:
            return
        lo, hi = -self.arena + wall_margin, self.arena - wall_margin
        for idx in range(self.n_horiz_obstacles):
            ox = self.np_random.uniform(lo, hi)
            oy = self.np_random.uniform(lo, hi)
            oz = self.np_random.uniform(self.z_min + 0.5, self.z_max - 0.5)
            oyaw = self.np_random.uniform(-math.pi, math.pi)

            dz = oz - float(self._h_obs_z0[idx])
            qpos[self._h_obs_x_adr[idx]] = ox
            qpos[self._h_obs_y_adr[idx]] = oy
            qpos[self._h_obs_z_adr[idx]] = dz
            qpos[self._h_obs_yaw_adr[idx]] = oyaw

            self.model.jnt_range[self.h_obs_x_jids[idx], :] = [ox - lock_eps, ox + lock_eps]
            self.model.jnt_range[self.h_obs_y_jids[idx], :] = [oy - lock_eps, oy + lock_eps]
            self.model.jnt_range[self.h_obs_z_jids[idx], :] = [dz - lock_eps, dz + lock_eps]
            self.model.jnt_range[self.h_obs_yaw_jids[idx], :] = [oyaw - lock_eps, oyaw + lock_eps]

            self._h_obstacle_pose[idx] = [ox, oy, oz, oyaw]

    def place_robot(self, x, y, z, yaw, qpos, qvel):
        qpos[self._base_x_adr] = x
        qpos[self._base_y_adr] = y
        qpos[self._base_z_adr] = z - self._base_z0
        qpos[self._base_yaw_adr] = yaw
        self.data.qpos[:] = qpos
        self.data.qvel[:] = qvel * 0.0

    # ---------------- Core API ----------------
    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self._t = 0
        qpos = self.data.qpos.copy()
        qvel = self.data.qvel.copy()

        self.place_obstacles(qpos, min_spacing=1.5)
        self.place_horizontal_obstacles(qpos, wall_margin=1.5)

        def sample_xyz(xy_margin=1.2, h_xy_margin=1.5, h_z_margin=0.45):
            for _ in range(512):
                px = self.np_random.uniform(-self.arena + 1.2, self.arena - 1.2)
                py = self.np_random.uniform(-self.arena + 1.2, self.arena - 1.2)
                pz = self.np_random.uniform(self.z_min + 0.3, self.z_max - 0.3)

                # Clear of vertical obstacles
                if any(np.hypot(px - ox, py - oy) < xy_margin for ox, oy in self._obstacle_xy):
                    continue
                # Clear of horizontal beams
                too_close_h = False
                for hx, hy, hz, _ in self._h_obstacle_pose:
                    if abs(pz - hz) < h_z_margin and np.hypot(px - hx, py - hy) < h_xy_margin:
                        too_close_h = True
                        break
                if too_close_h:
                    continue
                return px, py, pz
            return 0.0, 0.0, 1.5

        x, y, z = sample_xyz()
        yaw = self.np_random.uniform(-math.pi, math.pi)
        self.place_robot(x, y, z, yaw, qpos, qvel)

        # Randomize obstacle colors
        for gid in self.obstacle_ids + self.h_obstacle_ids:
            self.model.geom_rgba[gid, :] = [
                self.np_random.uniform(0.2, 1.0),
                self.np_random.uniform(0.2, 1.0),
                self.np_random.uniform(0.2, 1.0),
                1.0,
            ]

        gx, gy, gz = 0.0, 0.0, 1.5
        for _ in range(1024):
            gx, gy, gz = sample_xyz()
            if np.linalg.norm([gx - x, gy - y, gz - z]) > self.arena * 2.0 / 3.0:
                break

        self._goal_xyz[:] = [gx, gy, gz]
        self.model.site_pos[self.goal_site_id, :3] = [gx, gy, gz]

        mujoco.mj_forward(self.model, self.data)

        self._prev_xyz[:] = [x, y, z]
        self._speed = 0.0
        self._last_action[:] = 0.0
        self._stall_steps = 0
        self._reset_exploration()

        obs = self._get_obs()
        if self.render_mode == "human":
            self.render()

        return obs, {"dist_to_goal": self._dist_to_goal(self._prev_xyz)}

    def step(self, action):
        self._t += 1
        action = np.asarray(action, dtype=np.float32)
        yaw = self._base_yaw()
        ctrl = action_3d_to_ctrl(action, yaw)
        self.data.ctrl[:] = ctrl

        for _ in range(self.frame_skip):
            mujoco.mj_step(self.model, self.data)

        xyz = self._base_xyz()
        prev_d = self._dist_to_goal(self._prev_xyz)
        new_d = self._dist_to_goal(xyz)
        dt = self.model.opt.timestep * self.frame_skip
        dist_moved = float(np.linalg.norm(xyz - self._prev_xyz))
        self._speed = dist_moved / max(dt, 1e-6)

        # Stall detection
        if dist_moved < self.stall_threshold and (abs(action[0]) > 0.05 or abs(action[2]) > 0.05):
            self._stall_steps += 1
        else:
            self._stall_steps = 0

        has_col = self._has_collision()[0]
        r_prog = ((prev_d - new_d) / self.arena) * self.prog_scale
        r_explore = self._explore_bonus(xyz, binsize=self.explore_binsize)
        r_ctrl = -self.ctrl_penalty * float(abs(action[1]) + abs(action[2]))
        r_time = -self.time_penalty
        r_col = -self.contact_penalty if has_col else 0.0
        r_danger = self._danger_penalty(safety_margin=0.6, ratio=0.3)

        reward = r_prog + r_explore + r_ctrl + r_time + r_col + r_danger
        goal_reached = new_d < self.goal_radius
        stalled = self._stall_steps >= self.stall_limit
        done = goal_reached or stalled or (has_col and self.end_on_collision)

        if goal_reached:
            reward += self.goal_bonus

        trunc = self._t >= self.max_steps
        self._prev_xyz[:] = xyz
        self._last_action[:] = action

        obs = self._get_obs()
        info = {
            "dist_to_goal": new_d,
            "goal_visible": False,
            "stalled": bool(stalled),
        }

        if self.render_mode == "human":
            self.render()

        return obs, float(np.clip(reward, -50.0, 50.0)), bool(done), bool(trunc), info

    # ---------------- Observations & State ----------------
    def _base_xyz(self) -> np.ndarray:
        return np.array(self.data.xpos[self.base_body_id, :3], dtype=np.float32)

    def _base_xy(self) -> np.ndarray:
        return self._base_xyz()[:2]

    def _base_yaw(self) -> float:
        return float(wrap_pi(self.data.qpos[self._base_yaw_adr]))

    def _dist_to_goal(self, xyz) -> float:
        return float(np.linalg.norm(self._goal_xyz - xyz))

    def _render_camera(self, cam_name):
        self.renderer.update_scene(self.data, camera=cam_name)
        return self.renderer.render()

    def _get_obs(self):
        return {
            "cam_left": self._render_camera("cam_left"),
            "cam_right": self._render_camera("cam_right"),
            "sensors": self._sensor_vec(),
            "privileged": self._get_privileged_obs(),
        }

    def _sensor_vec(self):
        xyz = self._base_xyz()
        dxyz = self._goal_xyz - xyz
        has_collision, collision_pos, collision_angle = self._has_collision()

        cam_left_pos = np.array(self.data.cam_xpos[self.cam_left_id], dtype=np.float32)
        cam_right_pos = np.array(self.data.cam_xpos[self.cam_right_id], dtype=np.float32)
        vec_left_to_goal = self._goal_xyz - cam_left_pos
        vec_right_to_goal = self._goal_xyz - cam_right_pos

        # 3D wind direction: unit vector to goal in robot's yaw frame
        yaw = self._base_yaw()
        c, s = math.cos(-yaw), math.sin(-yaw)
        dx_rel = c * dxyz[0] - s * dxyz[1]
        dy_rel = s * dxyz[0] + c * dxyz[1]
        dz_rel = dxyz[2]
        wind_vec = np.array([dx_rel, dy_rel, dz_rel], dtype=np.float32)
        norm = float(np.linalg.norm(wind_vec))
        if norm > 1e-6:
            wind_vec /= norm

        return {
            "vec_to_goal": dxyz.astype(np.float32),
            "collision": has_collision,
            "collision_pos": collision_pos,
            "collision_angle": collision_angle,
            "vec_left_to_goal": vec_left_to_goal,
            "vec_right_to_goal": vec_right_to_goal,
            "wind_direction": wind_vec,
        }

    def _get_privileged_obs(self):
        xyz = self._base_xyz()
        yaw = self._base_yaw()
        c, s = math.cos(yaw), math.sin(yaw)

        # Combine vertical (at robot's z) and horizontal obstacle centers
        v_obs = np.column_stack([self._obstacle_xy, np.full(self.n_obstacles, xyz[2], dtype=np.float32)])
        h_obs = self._h_obstacle_pose[:, :3]
        all_obs = np.vstack([v_obs, h_obs]) if len(h_obs) else v_obs

        dists = np.linalg.norm(all_obs - xyz, axis=1)
        idx = np.argsort(dists)[: self.k_nearest]
        nearest_obs = all_obs[idx]
        if len(nearest_obs) < self.k_nearest:
            pad = np.zeros((self.k_nearest - len(nearest_obs), 3), dtype=np.float32)
            nearest_obs = np.vstack([nearest_obs, pad])

        priv = np.concatenate(
            [
                xyz,
                np.array([c, s, self._speed], dtype=np.float32),
                self._goal_xyz,
                nearest_obs.flatten(),
            ]
        )
        return priv.astype(np.float32)

    # ---------------- Collisions & Rewards ----------------
    def _has_collision(self):
        robot_tokens = ("base",)
        for i in range(int(getattr(self.data, "ncon", 0))):
            con = self.data.contact[i]
            n1 = self.model.geom(int(con.geom1)).name.lower()
            n2 = self.model.geom(int(con.geom2)).name.lower()
            if not n1 and not n2:
                continue
            is_robot1 = any(tok in n1 for tok in robot_tokens)
            is_robot2 = any(tok in n2 for tok in robot_tokens)
            # Any contact between robot and environment (obstacles, walls, floor, ceiling)
            if (is_robot1 or is_robot2) and not (is_robot1 and is_robot2):
                contact_point = con.pos.copy()
                xyz = self._base_xyz()
                yaw = self._base_yaw()
                dx, dy = contact_point[0] - xyz[0], contact_point[1] - xyz[1]
                contact_angle = wrap_pi(math.atan2(dy, dx) - yaw)
                return True, contact_point, contact_angle
        return False, None, None

    def _bin_of(self, xyz, binsize=0.25):
        return (
            int(np.floor(xyz[0] / binsize)),
            int(np.floor(xyz[1] / binsize)),
            int(np.floor(xyz[2] / binsize)),
        )

    def _reset_exploration(self):
        self.visited = {self._bin_of(self._base_xyz(), self.explore_binsize)}

    def _explore_bonus(self, xyz, binsize=0.25):
        b = self._bin_of(xyz, binsize)
        if b not in self.visited:
            self.visited.add(b)
            return 0.1
        return 0.0

    def _danger_penalty(self, safety_margin=0.6, ratio=0.3):
        r_danger = 0.0
        xyz = self._base_xyz()
        x, y, z = xyz[0], xyz[1], xyz[2]
        vx, vy, vz = self.data.qvel[0], self.data.qvel[1], self.data.qvel[2]

        # 4 Arena walls
        if (self.arena - y) < safety_margin and vy > 0:
            r_danger -= ratio * vy
        if (y + self.arena) < safety_margin and vy < 0:
            r_danger -= ratio * abs(vy)
        if (self.arena - x) < safety_margin and vx > 0:
            r_danger -= ratio * vx
        if (x + self.arena) < safety_margin and vx < 0:
            r_danger -= ratio * abs(vx)

        # Floor & Ceiling
        if (self.z_max - z) < safety_margin and vz > 0:
            r_danger -= ratio * vz
        if (z - self.z_min) < safety_margin and vz < 0:
            r_danger -= ratio * abs(vz)

        # Nearest vertical obstacle
        if self.n_obstacles > 0:
            diffs = self._obstacle_xy - xyz[:2]
            dists = np.linalg.norm(diffs, axis=1)
            idx = int(np.argmin(dists))
            if dists[idx] < safety_margin:
                to_obs = diffs[idx] / (dists[idx] + 1e-8)
                crash_speed = vx * to_obs[0] + vy * to_obs[1]
                if crash_speed > 0:
                    r_danger -= ratio * crash_speed

        return float(r_danger)

    # ---------------- Manual Rendering ----------------
    def _setup_mouse_interaction(self):
        self._button_left_pressed = False
        self._button_right_pressed = False
        self._last_mouse_x = 0
        self._last_mouse_y = 0

        def mouse_button_callback(window, button, action, mods):
            self._button_left_pressed = button == glfw.MOUSE_BUTTON_LEFT and action == glfw.PRESS
            self._button_right_pressed = button == glfw.MOUSE_BUTTON_RIGHT and action == glfw.PRESS

        def cursor_pos_callback(window, xpos, ypos):
            dx = xpos - self._last_mouse_x
            dy = ypos - self._last_mouse_y
            self._last_mouse_x = xpos
            self._last_mouse_y = ypos
            if not (self._button_left_pressed or self._button_right_pressed):
                return
            action = (
                mujoco.mjtMouse.mjMOUSE_ZOOM
                if self._button_right_pressed
                else mujoco.mjtMouse.mjMOUSE_ROTATE_V
            )
            mujoco.mjv_moveCamera(
                self.model, action, dx / self.H, dy / self.H, self._view_scn, self._view_cam
            )

        def scroll_callback(window, xoffset, yoffset):
            mujoco.mjv_moveCamera(
                self.model, mujoco.mjtMouse.mjMOUSE_ZOOM, 0, -0.05 * yoffset, self._view_scn, self._view_cam
            )

        glfw.set_mouse_button_callback(self.window, mouse_button_callback)
        glfw.set_cursor_pos_callback(self.window, cursor_pos_callback)
        glfw.set_scroll_callback(self.window, scroll_callback)

    def render(self, mode="human"):
        mode = self.render_mode or mode
        if mode == "human":
            if not glfw:
                return
            if self.window is None:
                if not glfw.init():
                    raise Exception("Could not initialize GLFW")
                glfw.window_hint(glfw.VISIBLE, glfw.TRUE)
                glfw.window_hint(glfw.FOCUSED, glfw.TRUE)
                self.window = glfw.create_window(1024, 768, "MuJoCo 3D Manual Render", None, None)
                self._setup_mouse_interaction()
                if not self.window:
                    glfw.terminate()
                    raise Exception("Could not create GLFW window")
                glfw.set_window_pos(self.window, 100, 100)
                glfw.show_window(self.window)
                glfw.focus_window(self.window)
                glfw.make_context_current(self.window)
                self._view_ctx = mujoco.MjrContext(self.model, mujoco.mjtFontScale.mjFONTSCALE_150)

            if glfw.window_should_close(self.window):
                return

            glfw.make_context_current(self.window)
            viewport = mujoco.MjrRect(0, 0, 1024, 768)
            mujoco.mjv_updateScene(
                self.model,
                self.data,
                self._view_opt,
                None,
                self._view_cam,
                mujoco.mjtCatBit.mjCAT_ALL.value,
                self._view_scn,
            )

            # 3D path drawing
            if self.path_to_draw is not None and len(self.path_to_draw) > 1:
                for i in range(len(self.path_to_draw) - 1):
                    if self._view_scn.ngeom >= self._view_scn.maxgeom:
                        break
                    p1, p2 = self.path_to_draw[i], self.path_to_draw[i + 1]
                    p1_3d = np.array([p1[0], p1[1], p1[2] if len(p1) > 2 else 1.5], dtype=np.float64)
                    p2_3d = np.array([p2[0], p2[1], p2[2] if len(p2) > 2 else 1.5], dtype=np.float64)
                    mujoco.mjv_connector(
                        self._view_scn.geoms[self._view_scn.ngeom],
                        mujoco.mjtGeom.mjGEOM_LINE,
                        3.0,
                        p1_3d,
                        p2_3d,
                    )
                    self._view_scn.geoms[self._view_scn.ngeom].rgba[:] = [1.0, 0.0, 0.0, 1.0]
                    self._view_scn.ngeom += 1

            if self.target_to_draw is not None and self._view_scn.ngeom < self._view_scn.maxgeom:
                g = self._view_scn.geoms[self._view_scn.ngeom]
                t = self.target_to_draw
                mujoco.mjv_initGeom(
                    g,
                    type=mujoco.mjtGeom.mjGEOM_SPHERE,
                    size=np.array([0.15, 0.15, 0.15]),
                    pos=np.array([t[0], t[1], t[2] if len(t) > 2 else 1.5]),
                    mat=np.eye(3).flatten(),
                    rgba=np.array([0.0, 1.0, 0.0, 0.8], dtype=np.float32),
                )
                self._view_scn.ngeom += 1

            if glfw.get_current_context() != self.window:
                glfw.make_context_current(self.window)
            mujoco.mjr_render(viewport, self._view_scn, self._view_ctx)
            glfw.swap_buffers(self.window)
            glfw.poll_events()

        elif mode == "rgb_array":
            return self._render_camera("cam_left")

    def close(self):
        if self.window:
            try:
                glfw.destroy_window(self.window)
                glfw.terminate()
            except Exception:
                pass
            self.window = None


def main():
    env = MuJoCoTwoCam3DEnv(
        width=256,
        height=256,
        n_obstacles=20,
        n_horiz_obstacles=10,
        max_episode_steps=600,
        arena_half_extent=6.0,
        render_mode="human",
    )
    obs, info = env.reset()
    try:
        for _ in range(20000):
            # Demo: fly forward, gentle turn, slight climb
            action = np.array([0.7, 0.15, 0.1], dtype=np.float32)
            obs, reward, terminated, truncated, info = env.step(action)
            if terminated or truncated:
                obs, info = env.reset()
    finally:
        env.close()


if __name__ == "__main__":
    main()
