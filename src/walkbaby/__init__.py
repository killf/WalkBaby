"""WalkBaby：LeKiwi 移动机械臂及其从臂的 RL 训练环境。纯 MuJoCo，LeRobot 自带的 RL 栈。

``scene`` 掌管模型，``tasks`` 掌管 MDP，``train`` 掌管学习。环境是一个 Gymnasium
环境，注册名为 ``gym_walkbaby/pick_cube``，通过 ``python -m walkbaby.train`` 训练。
"""
