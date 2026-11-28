from dataclasses import dataclass
import math
import heapq
from typing import List, Tuple, Optional
import numpy as np
from scipy.ndimage import distance_transform_edt


@dataclass
class GridSpec:
    arena_half_extent: float
    cell_size: float
    obstacle_inflate: float
    z_min: float = 0.3
    z_max: float = 3.7
    z_cell_size: Optional[float] = None


class AStarGridPlanner:
    """3D voxel-grid A* planner supporting vertical cylinders and rotated horizontal beams."""

    def __init__(self, spec: GridSpec):
        self.spec = spec
        self.z_cell_size = spec.z_cell_size if spec.z_cell_size is not None else spec.cell_size
        self._cached_occ = None
        self._cached_obstacles_hash = None
        self._W = None
        self._H = None
        self._D = None
        self._origin = None
        self._cached_clearance = None

    def _world_to_cell(self, xyz: np.ndarray) -> Tuple[int, int, int]:
        x, y, z = float(xyz[0]), float(xyz[1]), float(xyz[2])
        ox, oy, oz = self._origin
        c = int(round((x - ox) / self.spec.cell_size))
        r = int(round((y - oy) / self.spec.cell_size))
        k = int(round((z - oz) / self.z_cell_size))
        return c, r, k

    def _cell_to_world(self, c: int, r: int, k: int) -> np.ndarray:
        ox, oy, oz = self._origin
        x = ox + c * self.spec.cell_size
        y = oy + r * self.spec.cell_size
        z = oz + k * self.z_cell_size
        return np.array([x, y, z], dtype=np.float32)

    def _build_occupancy(
        self,
        obstacles_xy: np.ndarray,
        obstacle_radius: float,
        h_obstacles_pose: Optional[np.ndarray] = None,
        h_obstacle_half_extents: Tuple[float, float, float] = (1.2, 0.15, 0.15),
    ) -> np.ndarray:
        A = self.spec.arena_half_extent
        cs = self.spec.cell_size
        z_cs = self.z_cell_size
        C = float(self.spec.obstacle_inflate)

        W = int(math.floor((2 * A) / cs)) + 1
        H = int(math.floor((2 * A) / cs)) + 1
        D = int(math.floor((self.spec.z_max - self.spec.z_min) / z_cs)) + 1
        self._W, self._H, self._D = W, H, D
        self._origin = (-A, -A, self.spec.z_min)

        occ = np.zeros((D, H, W), dtype=np.uint8)
        xs = np.linspace(-A, A, W, dtype=np.float32)
        ys = np.linspace(-A, A, H, dtype=np.float32)
        zs = np.linspace(self.spec.z_min, self.spec.z_max, D, dtype=np.float32)

        # Arena walls, floor, and ceiling inflation
        bad_x = (xs < -A + C) | (xs > A - C)
        bad_y = (ys < -A + C) | (ys > A - C)
        bad_z = (zs < self.spec.z_min + C) | (zs > self.spec.z_max - C)
        if np.any(bad_x):
            occ[:, :, bad_x] = 1
        if np.any(bad_y):
            occ[:, bad_y, :] = 1
        if np.any(bad_z):
            occ[bad_z, :, :] = 1

        # 1. Vertical cylinders (span all Z)
        if obstacles_xy is not None and len(obstacles_xy) > 0:
            R = float(obstacle_radius + C)
            RR = R * R
            occ_2d = np.zeros((H, W), dtype=np.uint8)
            for (ox, oy) in obstacles_xy:
                dx = xs - float(ox)
                dy = ys - float(oy)
                dist2 = (dy[:, None] ** 2) + (dx[None, :] ** 2)
                occ_2d |= (dist2 <= RR).astype(np.uint8)
            occ |= occ_2d[None, :, :]

        # 2. Horizontal rotated boxes: [ox, oy, oz, oyaw]
        if h_obstacles_pose is not None and len(h_obstacles_pose) > 0:
            hx, hy, hz = h_obstacle_half_extents
            hx_inf, hy_inf, hz_inf = hx + C, hy + C, hz + C
            max_xy = math.hypot(hx_inf, hy_inf)
            for (ox, oy, oz, oyaw) in h_obstacles_pose:
                z_mask = np.abs(zs - float(oz)) <= hz_inf
                if not np.any(z_mask):
                    continue
                x_mask = np.abs(xs - float(ox)) <= max_xy
                y_mask = np.abs(ys - float(oy)) <= max_xy
                if not (np.any(x_mask) and np.any(y_mask)):
                    continue
                sub_x = xs[x_mask] - float(ox)
                sub_y = ys[y_mask] - float(oy)
                c_yaw, s_yaw = math.cos(-float(oyaw)), math.sin(-float(oyaw))
                lx = c_yaw * sub_x[None, :] - s_yaw * sub_y[:, None]
                ly = s_yaw * sub_x[None, :] + c_yaw * sub_y[:, None]
                in_box_2d = ((np.abs(lx) <= hx_inf) & (np.abs(ly) <= hy_inf)).astype(np.uint8)
                if np.any(in_box_2d):
                    zi = np.where(z_mask)[0]
                    yi = np.where(y_mask)[0]
                    xi = np.where(x_mask)[0]
                    occ[np.ix_(zi, yi, xi)] |= in_box_2d[None, :, :]

        free = occ == 0
        self._cached_clearance = distance_transform_edt(free, sampling=(z_cs, cs, cs)).astype(np.float32)
        return occ

    def _hash_obstacles(self, obstacles_xy: np.ndarray, h_obstacles_pose: Optional[np.ndarray]) -> int:
        parts = []
        if obstacles_xy is not None and len(obstacles_xy) > 0:
            parts.append(np.round(obstacles_xy.astype(np.float32) * 1000.0).astype(np.int32).tobytes())
        if h_obstacles_pose is not None and len(h_obstacles_pose) > 0:
            parts.append(np.round(h_obstacles_pose.astype(np.float32) * 1000.0).astype(np.int32).tobytes())
        return hash(b"|".join(parts))

    def plan(
        self,
        start_xyz: np.ndarray,
        goal_xyz: np.ndarray,
        obstacles_xy: np.ndarray,
        obstacle_radius: float,
        h_obstacles_pose: Optional[np.ndarray] = None,
        h_obstacle_half_extents: Tuple[float, float, float] = (1.2, 0.15, 0.15),
        max_expand: int = 50000,
        smooth_path: Optional[bool] = True,
    ) -> Optional[List[np.ndarray]]:
        obs_hash = self._hash_obstacles(obstacles_xy, h_obstacles_pose)
        if self._cached_occ is None or obs_hash != self._cached_obstacles_hash:
            self._cached_occ = self._build_occupancy(
                obstacles_xy, obstacle_radius, h_obstacles_pose, h_obstacle_half_extents
            )
            self._cached_obstacles_hash = obs_hash

        occ = self._cached_occ
        W, H, D = self._W, self._H, self._D
        start = self._world_to_cell(start_xyz)
        goal = self._world_to_cell(goal_xyz)

        def inb(c: int, r: int, k: int) -> bool:
            return 0 <= c < W and 0 <= r < H and 0 <= k < D

        def blocked(c: int, r: int, k: int) -> bool:
            return bool(occ[k, r, c])

        if not inb(*start) or not inb(*goal):
            return None

        def nearest_free(cell, max_rad=8):
            c0, r0, k0 = cell
            if inb(c0, r0, k0) and not blocked(c0, r0, k0):
                return cell
            for rad in range(1, max_rad + 1):
                for dc in range(-rad, rad + 1):
                    for dr in range(-rad, rad + 1):
                        for dk in range(-rad, rad + 1):
                            if max(abs(dc), abs(dr), abs(dk)) != rad:
                                continue
                            cc, rr, kk = c0 + dc, r0 + dr, k0 + dk
                            if inb(cc, rr, kk) and not blocked(cc, rr, kk):
                                return (cc, rr, kk)
            return None

        if blocked(*start):
            start = nearest_free(start)
        if blocked(*goal):
            goal = nearest_free(goal)
        if start is None or goal is None:
            return None

        cs, z_cs = self.spec.cell_size, self.z_cell_size
        nbr_steps = [
            (dc, dr, dk, math.sqrt((dc * cs) ** 2 + (dr * cs) ** 2 + (dk * z_cs) ** 2))
            for dc in (-1, 0, 1)
            for dr in (-1, 0, 1)
            for dk in (-1, 0, 1)
            if not (dc == 0 and dr == 0 and dk == 0)
        ]

        def h(c: int, r: int, k: int) -> float:
            return math.sqrt(
                ((goal[0] - c) * cs) ** 2
                + ((goal[1] - r) * cs) ** 2
                + ((goal[2] - k) * z_cs) ** 2
            )

        open_heap = [(h(*start), 0.0, start)]
        came = {start: None}
        gscore = {start: 0.0}
        expanded = 0
        sigma = max(1e-6, float(self.spec.obstacle_inflate))

        while open_heap and expanded < max_expand:
            _, gcur, cur = heapq.heappop(open_heap)
            if cur == goal:
                path_cells = []
                node = cur
                while node is not None:
                    path_cells.append(node)
                    node = came[node]
                path_cells.reverse()
                _path = [self._cell_to_world(c, r, k) for (c, r, k) in path_cells]
                return self.smooth_path(_path) if smooth_path else _path

            expanded += 1
            cc, rr, kk = cur
            for dc, dr, dk, step in nbr_steps:
                nc, nr, nk = cc + dc, rr + dr, kk + dk
                if not inb(nc, nr, nk) or blocked(nc, nr, nk):
                    continue
                d_clear = float(self._cached_clearance[nk, nr, nc])
                soft = 0.8 * math.exp(-d_clear / sigma)
                ng = gcur + step + soft
                nxt = (nc, nr, nk)
                if nxt not in gscore or ng < gscore[nxt]:
                    gscore[nxt] = ng
                    came[nxt] = cur
                    heapq.heappush(open_heap, (ng + h(nc, nr, nk), ng, nxt))
        return None

    def smooth_path(self, path: List[np.ndarray]) -> List[np.ndarray]:
        if path is None or len(path) < 3:
            return path
        smoothed = [path[0]]
        current_idx = 0
        while current_idx < len(path) - 1:
            next_idx = current_idx + 1
            for i in range(len(path) - 1, current_idx, -1):
                if self.is_line_safe(path[current_idx], path[i]):
                    next_idx = i
                    break
            smoothed.append(path[next_idx])
            current_idx = next_idx
        return smoothed

    def is_line_safe(self, start_xyz: np.ndarray, end_xyz: np.ndarray) -> bool:
        dist = float(np.linalg.norm(end_xyz - start_xyz))
        step = min(self.spec.cell_size, self.z_cell_size) * 0.5
        n_steps = max(1, int(math.ceil(dist / max(step, 1e-6))))
        for i in range(n_steps + 1):
            t = i / n_steps
            pt = start_xyz + t * (end_xyz - start_xyz)
            c, r, k = self._world_to_cell(pt)
            if self.cached_occ_safe(c, r, k):
                return False
        return True

    def cached_occ_safe(self, c: int, r: int, k: int) -> bool:
        if 0 <= c < self._W and 0 <= r < self._H and 0 <= k < self._D:
            return self._cached_occ[k, r, c] == 1
        return True
