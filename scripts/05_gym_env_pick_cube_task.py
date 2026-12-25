import numpy as np
import argparse
import mujoco
import cv2

from walkbaby.tasks.pick_cube import *


def main(task_cls):
    # Initialize the environment
    env = task_cls()

    # Reset the environment to generate the first observation
    env.reset(seed=42)

    # Define free camera
    cam = mujoco.MjvCamera()
    cam.lookat[:] = (0.14, 0, 0.12)
    cam.distance = 0.75
    cam.elevation = -25

    # Record one full orbit
    fps = 25
    frames = 8 * fps
    video_writer = cv2.VideoWriter("test.mp4", 1983148141, fps, (640, 480 * 2))
    if not video_writer.isOpened():
        raise RuntimeError("无法写入视频")

    # GO
    wrist = env.render()
    with mujoco.Renderer(env.m, height=480, width=640) as r:
        for i in range(frames):
            cam.azimuth = 360 * i / frames
            r.update_scene(env.d, camera=cam)
            canvas = np.concatenate((wrist, r.render()), axis=0)
            video_writer.write(cv2.cvtColor(canvas, cv2.COLOR_RGB2BGR))

    # Close
    video_writer.release()
    env.close()


if __name__ == "__main__":
    tasks = {"find_cube": FindCubeTask, "grasp_cube": GraspCubeTask, "find_trash": FindTrashTask, "place_cube": PlaceCubeTask}
    parser = argparse.ArgumentParser(description="录制指定子任务的腕部视角和自由相机环绕视频")
    parser.add_argument("task", choices=tasks, nargs="?", default="find_cube", help="子任务名称，默认 find_cube")
    args = parser.parse_args()
    main(tasks[args.task])
