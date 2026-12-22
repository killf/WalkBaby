import cv2

from walkbaby.tasks.pick_cube import PickCubeEnv

# Initialize the environment
env = PickCubeEnv()

# Reset the environment to generate the first observation
observation, info = env.reset(seed=42)
cv2.imwrite("test.png", cv2.cvtColor(observation["pixels"]["wrist_cam"], cv2.COLOR_RGB2BGR))

# for _ in range(1000):
#     # this is where you would insert your policy
#     action = env.action_space.sample()
#
#     # step (transition) through the environment with the action receiving the next
#     # observation, reward and if the episode has terminated or truncated
#     observation, reward, terminated, truncated, info = env.step(action)
#
#     # If the episode has ended then we can reset to start a new episode
#     if terminated or truncated:
#         observation, info = env.reset()
#
# env.close()
