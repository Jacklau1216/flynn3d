import numpy as np
import math
from typing import List, Tuple, Optional
from core.utils3d import wrap_pi
import heapq
from dataclasses import dataclass, field


@dataclass(order=True)
class SearchNode:
    f_score: float
    g_score: float = field(compare=False)
    x: float = field(compare=False)
    y: float = field(compare=False)
    z: float = field(compare=False)
    yaw: float = field(compare=False)
    pitch: float = field(compare=False)
    depth: int = field(compare=False)
    parent: Optional["SearchNode"] = field(compare=False, default=None)


class VFHPlusPlanner:
    """Fast 3D VFH* (2D azimuth x elevation histogram + A* lookahead) for MuJoCoTwoCam3DEnv."""

    def __init__(
        self,
        arena_half_extent: float,
        z_min: float = 0.3,
        z_max: float = 3.7,
        robot_radius: float = 0.18,
        safety_dist: float = 0.1,
        active_window: float = 2.0,
        az_sector_angle: float = 5.0,
        el_sector_angle: float = 5.0,
        max_elevation_deg: float = 85.0,  # Enforced upper limit of 85.0 degrees to keep cos_el > 0
        u_max: float = 5.0,
        search_depth: int = 2.0,
        step_size: float = 0.2,
        goal_threshold: float = 0.4,
        max_nodes: int = 30,
    ):
        self.arena_half_extent = float(arena_half_extent)
        self.z_min = float(z_min)
        self.z_max = float(z_max)
        self.goal_threshold = float(goal_threshold)
        self.robot_radius = float(robot_radius)
        self.safety_dist = float(safety_dist)
        self.active_window = float(active_window)

        self.alpha_az = float(np.deg2rad(az_sector_angle))
        self.alpha_el = float(np.deg2rad(el_sector_angle))
        self.max_el = float(np.deg2rad(min(max_elevation_deg, 85.0)))  # Prevent backwards-facing rays

        self.num_az = int(round(2 * np.pi / self.alpha_az))
        self.num_el = int(round(2 * self.max_el / self.alpha_el)) + 1

        self.az_angles = np.linspace(-np.pi, np.pi, self.num_az, endpoint=False, dtype=np.float32)
        self.el_angles = np.linspace(-self.max_el, self.max_el, self.num_el, dtype=np.float32)

        el_grid, az_grid = np.meshgrid(self.el_angles, self.az_angles, indexing="ij")
        cos_el = np.cos(el_grid)
        self._ray_dirs = np.stack(
            [cos_el * np.cos(az_grid), cos_el * np.sin(az_grid), np.sin(el_grid)],
            axis=-1,
        ).astype(np.float32)

        self.u_max = float(u_max)
        self.primary_hist = np.zeros((self.num_el, self.num_az), dtype=np.float32)
        self.binary_hist = np.zeros((self.num_el, self.num_az), dtype=bool)

        # Precompute beam sampling offsets (increased to 9 points to eliminate gap-tunneling)
        self._beam_s_unit = np.linspace(-1.0, 1.0, 9, dtype=np.float32)

        # Heuristic weights
        self.mu1 = 10.0  # Target direction
        self.mu2 = 4.0   # Current heading alignment
        self.mu3 = 10.0  # Previous direction hysteresis
        self.mu4 = 15.0  # Path consistency

        self.smoothing_factor = 0.3
        self.max_angular_rate = np.deg2rad(10.0)

        self.prev_steering_yaw = 0.0
        self.prev_steering_pitch = 0.0
        self.prev_path_dir = None  # (yaw, pitch)

        self.search_depth = int(search_depth)
        self.step_size = float(step_size)
        self.max_nodes = int(max_nodes)

    def _update_histograms(
        self,
        start_xyz: np.ndarray,
        obstacles_xy: np.ndarray,
        obstacle_radius: float,
        h_obstacles_pose: Optional[np.ndarray] = None,
        h_obstacle_half_extents: Tuple[float, float, float] = (1.2, 0.15, 0.15),
    ):
        self.primary_hist.fill(0.0)
        sx, sy, sz = float(start_xyz[0]), float(start_xyz[1]), float(start_xyz[2])
        safe_r_v = self.robot_radius + self.safety_dist + float(obstacle_radius)

        # 1. Vertical cylinders (block azimuth across all elevations)
        if obstacles_xy is not None and len(obstacles_xy) > 0:
            dx = obstacles_xy[:, 0] - sx
            dy = obstacles_xy[:, 1] - sy
            dist = np.hypot(dx, dy)
            mask = dist <= self.active_window
            for d, dxi, dyi in zip(dist[mask], dx[mask], dy[mask]):
                beta = math.atan2(dyi, dxi)
                enlarge = np.pi / 2.0 if d < safe_r_v else math.asin(min(1.0, safe_r_v / d))
                m_val = max(0.0, (1.0 - d / self.active_window) * self.u_max)
                az_diff = np.abs(np.arctan2(np.sin(self.az_angles - beta), np.cos(self.az_angles - beta)))
                self.primary_hist[:, az_diff <= enlarge] += m_val

        # 2. Horizontal rotated beams (9 spheres sampled along beam axis)
        if h_obstacles_pose is not None and len(h_obstacles_pose) > 0:
            hx, hy, hz = h_obstacle_half_extents
            beam_r = max(hy, hz)
            safe_r_h = self.robot_radius + self.safety_dist + beam_r
            s_offsets = self._beam_s_unit * hx
            broadphase_r = self.active_window + hx + safe_r_h
            for (ox, oy, oz, oyaw) in h_obstacles_pose:
                if math.sqrt((ox - sx) ** 2 + (oy - sy) ** 2 + (oz - sz) ** 2) > broadphase_r:
                    continue
                c_y, s_y = math.cos(float(oyaw)), math.sin(float(oyaw))
                px = float(ox) + s_offsets * c_y
                py = float(oy) + s_offsets * s_y
                ddx, ddy, ddz = px - sx, py - sy, float(oz) - sz
                dists = np.sqrt(ddx ** 2 + ddy ** 2 + ddz ** 2)
                for d, vx, vy in zip(dists, ddx, ddy):
                    if d > self.active_window or d < 1e-6:
                        continue
                    enlarge = np.pi / 2.0 if d < safe_r_h else math.asin(min(1.0, safe_r_h / d))
                    m_val = max(0.0, (1.0 - d / self.active_window) * self.u_max)
                    cos_enlarge = math.cos(enlarge)
                    inv_d = 1.0 / d
                    dots = (
                        self._ray_dirs[:, :, 0] * (vx * inv_d)
                        + self._ray_dirs[:, :, 1] * (vy * inv_d)
                        + self._ray_dirs[:, :, 2] * (ddz * inv_d)
                    )
                    self.primary_hist[dots >= cos_enlarge] += m_val

        # 3. Arena walls, floor, and ceiling (only block within ~1 planning step, not 3.0m)
        A = self.arena_half_extent - self.robot_radius
        z_lo = self.z_min
        z_hi = self.z_max
        bound_window = max(self.step_size + 0.2, 0.8)

        rx = self._ray_dirs[:, :, 0]
        ry = self._ray_dirs[:, :, 1]
        rz = self._ray_dirs[:, :, 2]

        dist_bound = np.full((self.num_el, self.num_az), np.inf, dtype=np.float32)
        for comp, pos, lo, hi in [(rx, sx, -A, A), (ry, sy, -A, A), (rz, sz, z_lo, z_hi)]:
            pos_mask = comp > 1e-3
            neg_mask = comp < -1e-3
            if np.any(pos_mask):
                d = (hi - pos) / comp[pos_mask]
                dist_bound[pos_mask] = np.minimum(dist_bound[pos_mask], np.maximum(d, 0.0))
            if np.any(neg_mask):
                d = (lo - pos) / comp[neg_mask]
                dist_bound[neg_mask] = np.minimum(dist_bound[neg_mask], np.maximum(d, 0.0))

        in_win = dist_bound <= bound_window
        if np.any(in_win):
            self.primary_hist[in_win] += np.maximum(
                0.0, (1.0 - dist_bound[in_win] / bound_window) * self.u_max
            )

    def _binary_polar_histogram(self, threshold: float = 0.0):
        self.binary_hist = self.primary_hist > threshold

    def _find_candidate_directions(
        self, target_yaw: float, target_pitch: float, max_candidates: int = 5
    ) -> List[Tuple[float, float]]:
        is_free = ~self.binary_hist
        if not np.any(is_free):
            # Fallback: pick the least-occupied directions instead of freezing
            flat_order = np.argsort(self.primary_hist.ravel())[:max_candidates]
            el_idxs, az_idxs = np.unravel_index(flat_order, self.primary_hist.shape)
            return [(float(self.az_angles[a]), float(self.el_angles[e])) for e, a in zip(el_idxs, az_idxs)]

        free_el, free_az = np.where(is_free)
        az_cands = self.az_angles[free_az]
        el_cands = self.el_angles[free_el]

        # Calculate true 3D spherical distance (L2 instead of L1 Manhattan '+' bias)
        d_az = np.abs(np.arctan2(np.sin(az_cands - target_yaw), np.cos(az_cands - target_yaw)))
        d_el = np.abs(el_cands - target_pitch)
        
        # Scale azimuth deviation by cosine of elevation to project onto the spherical surface properly
        spherical_dist_sq = (d_az * np.cos(el_cands)) ** 2 + d_el ** 2
        order = np.argsort(spherical_dist_sq)[:max_candidates]
        cands = [(float(az_cands[i]), float(el_cands[i])) for i in order]

        # Prioritize exact target direction if free
        t_el = float(np.clip(target_pitch, -self.max_el, self.max_el))
        el_idx = int(np.argmin(np.abs(self.el_angles - t_el)))
        az_idx = int(
            np.argmin(np.abs(np.arctan2(np.sin(self.az_angles - target_yaw), np.cos(self.az_angles - target_yaw))))
        )
        if is_free[el_idx, az_idx]:
            cands.insert(0, (float(wrap_pi(target_yaw)), t_el))
        return cands

    def _astar_search(
        self,
        start_xyz: np.ndarray,
        goal_xyz: np.ndarray,
        obstacles_xy: np.ndarray,
        obstacle_radius: float,
        h_obstacles_pose: Optional[np.ndarray],
        start_yaw: float,
        start_pitch: float,
    ) -> Optional[List[np.ndarray]]:
        start_node = SearchNode(
            f_score=0.0,
            g_score=0.0,
            x=float(start_xyz[0]),
            y=float(start_xyz[1]),
            z=float(start_xyz[2]),
            yaw=start_yaw,
            pitch=start_pitch,
            depth=0,
            parent=None,
        )
        open_set = [start_node]
        closest_node = start_node
        min_dist = float("inf")
        closed_set = set()
        count = 0

        dist_to_goal = float(np.linalg.norm(goal_xyz - start_xyz))
        search_depth = max(1, min(self.search_depth, int(math.ceil(dist_to_goal / self.step_size))))

        while open_set and count < self.max_nodes:
            count += 1
            cur = heapq.heappop(open_set)
            state_key = (round(cur.x, 1), round(cur.y, 1), round(cur.z, 1), round(cur.yaw, 1), round(cur.pitch, 1))
            if state_key in closed_set:
                continue
            closed_set.add(state_key)

            d_goal = math.sqrt((goal_xyz[0] - cur.x) ** 2 + (goal_xyz[1] - cur.y) ** 2 + (goal_xyz[2] - cur.z) ** 2)
            if d_goal < min_dist:
                min_dist = d_goal
                closest_node = cur

            if d_goal < self.goal_threshold or cur.depth >= search_depth:
                return self._reconstruct_path(cur)

            pos = np.array([cur.x, cur.y, cur.z], dtype=np.float32)
            self._update_histograms(pos, obstacles_xy, obstacle_radius, h_obstacles_pose)
            self._binary_polar_histogram(threshold=0.0)

            dx = goal_xyz[0] - cur.x
            dy = goal_xyz[1] - cur.y
            dz = goal_xyz[2] - cur.z
            target_yaw = math.atan2(dy, dx)
            target_pitch = math.atan2(dz, max(1e-6, math.hypot(dx, dy)))

            candidates = self._find_candidate_directions(target_yaw, target_pitch, max_candidates=4)
            for cand_yaw, cand_pitch in candidates:
                cos_p = math.cos(cand_pitch)
                nx = cur.x + self.step_size * cos_p * math.cos(cand_yaw)
                ny = cur.y + self.step_size * cos_p * math.sin(cand_yaw)
                nz = float(np.clip(cur.z + self.step_size * math.sin(cand_pitch), self.z_min, self.z_max))

                child_key = (round(nx, 1), round(ny, 1), round(nz, 1), round(cand_yaw, 1), round(cand_pitch, 1))
                if child_key in closed_set:
                    continue

                # Spherical L2 Cost Calculations to eliminate "+" cross-line movement bias
                d_target_yaw = abs(wrap_pi(cand_yaw - target_yaw))
                d_target_pitch = abs(cand_pitch - target_pitch)
                d_target = math.sqrt((d_target_yaw * cos_p) ** 2 + d_target_pitch ** 2)

                d_curr_yaw = abs(wrap_pi(cand_yaw - cur.yaw))
                d_curr_pitch = abs(cand_pitch - cur.pitch)
                d_curr = math.sqrt((d_curr_yaw * cos_p) ** 2 + d_curr_pitch ** 2)

                prev_yaw = cur.parent.yaw if cur.parent else cur.yaw
                prev_pitch = cur.parent.pitch if cur.parent else cur.pitch
                d_prev_yaw = abs(wrap_pi(cand_yaw - prev_yaw))
                d_prev_pitch = abs(cand_pitch - prev_pitch)
                d_prev = math.sqrt((d_prev_yaw * cos_p) ** 2 + d_prev_pitch ** 2)

                if cur.depth == 0 and self.prev_path_dir is not None:
                    d_path_yaw = abs(wrap_pi(cand_yaw - self.prev_path_dir[0]))
                    d_path_pitch = abs(cand_pitch - self.prev_path_dir[1])
                    d_path = math.sqrt((d_path_yaw * cos_p) ** 2 + d_path_pitch ** 2)
                else:
                    d_path = 0.0

                edge_cost = self.step_size + 0.1 * (
                    self.mu1 * d_target
                    + self.mu2 * d_curr
                    + self.mu3 * d_prev
                    + self.mu4 * d_path
                )
                new_g = cur.g_score + edge_cost
                h = math.sqrt((goal_xyz[0] - nx) ** 2 + (goal_xyz[1] - ny) ** 2 + (goal_xyz[2] - nz) ** 2)

                heapq.heappush(
                    open_set,
                    SearchNode(
                        f_score=new_g + h,
                        g_score=new_g,
                        x=nx,
                        y=ny,
                        z=nz,
                        yaw=cand_yaw,
                        pitch=cand_pitch,
                        depth=cur.depth + 1,
                        parent=cur,
                    ),
                )

        return self._reconstruct_path(closest_node)

    def _reconstruct_path(self, node: SearchNode) -> List[np.ndarray]:
        path = []
        curr = node
        while curr is not None:
            path.append(np.array([curr.x, curr.y, curr.z], dtype=np.float32))
            curr = curr.parent
        return path[::-1]

    def plan(
        self,
        start_xyz: np.ndarray,
        goal_xyz: np.ndarray,
        obstacles_xy: np.ndarray,
        obstacle_radius: float,
        current_yaw: float,
        h_obstacles_pose: Optional[np.ndarray] = None,
    ) -> List[np.ndarray]:
        path = self._astar_search(
            start_xyz,
            goal_xyz,
            obstacles_xy,
            obstacle_radius,
            h_obstacles_pose,
            self.prev_steering_yaw,
            self.prev_steering_pitch,
        )
        if path is None or len(path) < 2:
            return [np.asarray(start_xyz, dtype=np.float32), np.asarray(start_xyz, dtype=np.float32)]

        p0, p1 = path[0], path[1]
        d = p1 - p0
        raw_yaw = math.atan2(d[1], d[0])
        raw_pitch = math.atan2(d[2], max(1e-6, math.hypot(d[0], d[1])))
        self.prev_path_dir = (raw_yaw, raw_pitch)

        yaw_delta = np.clip(
            self.smoothing_factor * wrap_pi(raw_yaw - self.prev_steering_yaw),
            -self.max_angular_rate,
            self.max_angular_rate,
        )
        pitch_delta = np.clip(
            self.smoothing_factor * (raw_pitch - self.prev_steering_pitch),
            -self.max_angular_rate,
            self.max_angular_rate,
        )
        self.prev_steering_yaw = wrap_pi(self.prev_steering_yaw + yaw_delta)
        self.prev_steering_pitch = float(
            np.clip(self.prev_steering_pitch + pitch_delta, -self.max_el, self.max_el)
        )
        return path
