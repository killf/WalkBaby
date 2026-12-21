"""任务层：一个任务一个模块，模块里是它描述的环境。

``walkbaby.tasks.pick_cube`` 装着拾取立方体任务：环境、奖励和随机化。环境注册为
``gym_walkbaby/pick_cube``，LeRobot 的每个入口都用这个 id 把它建出来。
"""
