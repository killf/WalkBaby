"""按指定颜色寻找、抓取、搬运和投放立方体。"""

import gymnasium as gym
import numpy as np
import mujoco
import re

from walkbaby.scene import *
from walkbaby.scene.pick_cube import *
from walkbaby.tasks import Task


class PickCubeEnv(gym.Env):
    """The PickCube environment."""
    CUBE_COLORS = {
        "white": (255, 255, 255),
        "red": (255, 0, 0),
        "green": (0, 255, 0),
        "blue": (0, 0, 255),
    }

    def __init__(self, seed=-1):
        self.seed = seed

    pass
