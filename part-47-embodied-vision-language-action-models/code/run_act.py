"""Two arms, one camera, and ACT: the robot takes the red cube with the right hand and gives it to the left hand.

It is the simulation of the paper (gym-aloha, Apache 2.0), with the trained model from the LeRobot project.

How to run it:   pip install mujoco gym-aloha torch torchvision safetensors huggingface_hub pillow
                 python run_act.py                  one try, with a plan of 100 movements
                 python run_act.py 100 20           20 tries, and how many of them work
                 python run_act.py 10 20            the same, but it looks again after 10 movements

A try gets 1 point for touching the cube, 2 for lifting it, 3 when the other hand touches it, and 4 when that hand has it.
What you should see for one try: "try 0: 4 of 4 points", or a try that fails. The cube lies somewhere else every time.
"""
import os
import sys

os.environ.setdefault("MUJOCO_GL", "egl")          # draw without a window. On your own screen you can also use "glfw"
import gymnasium as gym
import gym_aloha                                   # noqa: F401  (this line gives gymnasium the ALOHA task)
from PIL import Image

from act_policy import Policy

CHUNK = int(sys.argv[1]) if len(sys.argv) > 1 else 100
TRIES = int(sys.argv[2]) if len(sys.argv) > 2 else 1

policy = Policy()
good = 0
for n in range(TRIES):
    env = gym.make("gym_aloha/AlohaTransferCube-v0", obs_type="pixels_agent_pos", max_episode_steps=400)
    seen, _ = env.reset(seed=1000 + n)
    points, over = 0, False

    def look():
        """The camera above the table, and the 14 angles of the two arms."""
        return seen["pixels"]["top"], seen["agent_pos"]

    def move(action):
        """One movement: 14 new angles. 50 of them in one second."""
        global seen, points, over
        seen, reward, over, _, _ = env.step(action)
        points = max(points, reward)

    for step in range(400):
        if step % CHUNK == 0:
            picture, angles = look()
            plan = policy.plan(picture, angles)
        move(plan[step % CHUNK])
        if over:
            break
    good += points == 4
    print(f"try {n}: {int(points)} of 4 points after {step + 1} steps", flush=True)
    if n == 0:
        Image.fromarray(look()[0]).save("last_picture.png")
    env.close()
print(f"{good} of {TRIES} tries work")
