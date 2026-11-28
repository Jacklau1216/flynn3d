import os
import sys
import time
import numpy as np

# Add repo root to sys.path so imports work regardless of working directory
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Adjust these import paths if your files live in different folders
from environment.mujoco_3d import MuJoCoTwoCam3DEnv
from core.vfhplus3d import VFHPlusPlanner
from models.teacher3d import PIDState, pid_line_follower


def test_vfh_teacher_3d():
    print("[Test] Initializing 3D Environment...")
    env = MuJoCoTwoCam3DEnv(
        width=256,
        height=256,
        n_obstacles=20,
        n_horiz_obstacles=10,
        max_episode_steps=1000,
        render_mode="human",
        arena_half_extent=6.0,
        arena_z_min=0.3,
        arena_z_max=3.7,
        goal_radius=0.8,
        contact_penalty=0.5,
        end_on_collision=False,
    )

    print("[Test] Initializing 3D VFH+ Planner & 3D Analytic Teacher...")
    planner = VFHPlusPlanner(
        arena_half_extent=env.arena,
        z_min=env.z_min,
        z_max=env.z_max,
        robot_radius=0.18,
        safety_dist=0.15,
        active_window=3.0,
        search_depth=5,
        step_size=0.6,
        goal_threshold=env.goal_radius * 0.5,
    )

    dt = env.model.opt.timestep * env.frame_skip
    obstacle_radius = 0.4  # Matches cylinder radius in mujoco_model_random_obstacles_3d.xml
    num_episodes = 50
    success_count = 0

    try:
        for ep in range(num_episodes):
            print(f"\n--- Episode {ep + 1}/{num_episodes} ---")
            obs, _ = env.reset()

            # Reset persistent teacher & planner state per episode
            pid_state = PIDState()
            planner.prev_path_dir = None
            planner.prev_steering_yaw = env._base_yaw()
            planner.prev_steering_pitch = 0.0

            start_time = time.time()
            steps = 0

            while True:
                xyz = env._base_xyz()
                yaw = env._base_yaw()
                goal_xyz = env._goal_xyz

                # 1. Plan 3D local path with VFH+
                path = planner.plan(
                    start_xyz=xyz,
                    goal_xyz=goal_xyz,
                    obstacles_xy=env._obstacle_xy,
                    obstacle_radius=obstacle_radius,
                    current_yaw=yaw,
                    h_obstacles_pose=env._h_obstacle_pose,
                )

                # Visualize 3D path and next waypoint in GLFW viewer
                env.path_to_draw = path
                if path is not None and len(path) >= 2:
                    start_wp = path[0]
                    target_wp = path[1]
                    env.target_to_draw = target_wp

                    # 2. Compute 3D teacher action: [v_fwd, yaw_rate, v_z] in [-1, 1]
                    action = pid_line_follower(
                        xyz=xyz,
                        yaw=yaw,
                        start_xyz=start_wp,
                        target_wp=target_wp,
                        state=pid_state,
                        dt=dt,
                        return_yaw_rate=True,
                    )
                else:
                    print("Planner returned no valid path (stuck).")
                    env.target_to_draw = None
                    action = np.zeros(3, dtype=np.float32)

                # 3. Step 3D Environment
                obs, reward, done, trunc, info = env.step(action)
                steps += 1

                if done or trunc:
                    elapsed = time.time() - start_time
                    dist = info.get("dist_to_goal", 100.0)
                    is_success = dist < env.goal_radius
                    if is_success:
                        success_count += 1
                    status = "Success" if is_success else ("Stalled" if info.get("stalled") else "Timeout/Collision")
                    print(
                        f"Episode {ep + 1} finished: {status} in {steps} steps "
                        f"({elapsed:.1f}s). Dist: {dist:.2f}"
                    )
                    break

        print(f"\nTest finished. Success Rate: {success_count}/{num_episodes}")

    except KeyboardInterrupt:
        print("Interrupted by user.")
    finally:
        env.close()


if __name__ == "__main__":
    test_vfh_teacher_3d()
