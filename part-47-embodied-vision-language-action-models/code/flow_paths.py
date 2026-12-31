"""Left or right around a box? The average drives into it, and flow matching takes one side (the idea behind pi-zero).

2,000 examples go around a box, half of them on the left side and half on the right side. A normal network learns the average.
A flow-matching network learns the direction from noise to a path. It starts with random dots and makes ten small steps.

What it needs:   numpy, torch. About one minute.
How to run it:   python flow_paths.py
"""
import numpy as np
import torch

torch.manual_seed(0)
rng, DOTS = np.random.default_rng(0), 16                       # one path has 16 dots; we predict how far each one is to the side


def example():
    u, side, wide = np.linspace(0, 1, DOTS), rng.choice([-1, 1]), rng.uniform(.32, .5)
    return side * wide * np.sin(np.pi * u) ** rng.uniform(.8, 1.3) + rng.normal(0, .01, DOTS)


def network(n_in):
    wide = 256
    return torch.nn.Sequential(torch.nn.Linear(n_in, wide), torch.nn.SiLU(), torch.nn.Linear(wide, wide), torch.nn.SiLU(),
                               torch.nn.Linear(wide, wide), torch.nn.SiLU(), torch.nn.Linear(wide, DOTS))


paths = torch.tensor(np.array([example() for _ in range(2000)]), dtype=torch.float32) * 2.5

# 1. a normal network: it wants to be right on average
average = network(1)
opt = torch.optim.Adam(average.parameters(), 1e-3)
for _ in range(800):
    plan = paths[torch.randint(2000, (256,))]
    loss = ((average(torch.ones(256, 1)) - plan) ** 2).mean()
    opt.zero_grad(), loss.backward(), opt.step()

# 2. flow matching: mix plan and noise, and guess the direction from the noise to the plan
flow = network(DOTS + 1)
opt = torch.optim.Adam(flow.parameters(), 1e-3)
slow = torch.optim.lr_scheduler.CosineAnnealingLR(opt, 6000)
for _ in range(6000):
    plan = paths[torch.randint(2000, (256,))]
    noise = torch.randn_like(plan)
    tau = torch.rand(len(plan), 1)
    mix = tau * plan + (1 - tau) * noise
    guess = flow(torch.cat([mix, tau], 1))
    loss = ((guess - (plan - noise)) ** 2).mean()
    opt.zero_grad(), loss.backward(), opt.step(), slow.step()

with torch.no_grad():
    x = torch.randn(200, DOTS)                                 # 200 times other noise
    for step in range(10):
        x = x + 0.1 * flow(torch.cat([x, torch.full((200, 1), step / 10)], 1))
    middle, near = x[:, DOTS // 2] / 2.5, (x[:, 6:10] / 2.5).abs().min(1).values
    print("the normal network, in the middle of the way:", f"{average(torch.ones(1, 1))[0, 8].item() / 2.5:.2f}", "(0 = straight into the box)")
    print(f"flow matching, 200 paths: {(middle < 0).float().mean():.0%} on one side, {(middle > 0).float().mean():.0%} on the other side, "
          f"{(near < .2).float().mean():.0%} hit the box")
