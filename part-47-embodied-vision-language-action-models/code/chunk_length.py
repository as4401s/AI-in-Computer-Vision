"""How many steps should a robot plan at once? The same 50 examples and the same small network, only the plan has another length.

The network sees numbers, not pictures: where is the hand, where is the cup, where is the bin. It learns from 50 examples,
50 decisions per second. Then it has to put 100 cups in the bin, on tables that it has never seen.

What it needs:   numpy, torch. About one minute without a graphics card for each length.
How to run it:   python chunk_length.py                1, 5, 20, 50 and 100 steps, three networks each
                 python chunk_length.py 20             only 20 steps
"""
import sys

import numpy as np
import torch

from robot_world import World, person

LONGEST = 100


def look(world, goal):
    """What the network sees: the hand, the way to the cup, the way to the bin, and if the cup has fallen over."""
    cup = np.array([world.cups[goal][0], world.height[goal], world.cups[goal][1]])
    bin_ = np.array([world.bin[0], .42, world.bin[1]])
    return np.concatenate([world.hand, [world.open], cup - world.hand, bin_ - world.hand, [world.fallen[goal]]]).astype(np.float32)


def examples(n=50, seed=5):
    """For every moment: what do we see, and where was the hand in the next 100 steps?"""
    rng, X, Y = np.random.default_rng(seed), [], []
    for _ in range(n):
        world, goal = World(rng), None
        goal = int(rng.integers(3))
        moves = person(world, goal, rng)
        hands, seen = [world.hand.copy()], [look(world, goal)]
        for place, grip in moves:
            world.step(place, grip)
            hands.append(world.hand.copy()), seen.append(look(world, goal))
        hands, grips = np.array(hands), np.array([g for _, g in moves])
        for t in range(len(moves)):
            then = np.minimum(np.arange(t + 1, t + LONGEST + 1), len(hands) - 1)
            X.append(seen[t])
            Y.append(np.concatenate([hands[then] - hands[t], grips[np.minimum(np.arange(t, t + LONGEST), len(moves) - 1)][:, None]], 1))
    return np.array(X), np.array(Y, np.float32)


def learn(X, Y, k, seed, steps=3000):
    """Imitation learning: if you see this, do that. The answer is a plan of k steps with four numbers each."""
    torch.manual_seed(seed)
    mean, spread = X.mean(0), X.std(0) + 1e-3
    net = torch.nn.Sequential(torch.nn.Linear(X.shape[1], 256), torch.nn.GELU(), torch.nn.Linear(256, 256), torch.nn.GELU(),
                              torch.nn.Linear(256, 256), torch.nn.GELU(), torch.nn.Linear(256, k * 4))
    size = torch.tensor(Y[:, :k].reshape(-1, 4).std(0) + 1e-3)
    see, do = torch.tensor((X - mean) / spread), torch.tensor(Y[:, :k]) / size
    opt = torch.optim.AdamW(net.parameters(), 2e-3)
    slow = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, steps)
    for _ in range(steps):
        i = torch.randint(len(see), (256,))
        loss = (net(see[i]).view(-1, k, 4) - do[i]).abs().mean()
        opt.zero_grad(), loss.backward(), opt.step(), slow.step()
    return lambda x: (net(torch.tensor((x - mean) / spread)).view(-1, k, 4) * size).detach().numpy()


def test(policy, k, n=100, seed=99, longest=560):
    """100 new tables. Look, plan k steps, do them all, and look again."""
    rng = np.random.default_rng(seed)
    worlds = [World(rng) for _ in range(n)]
    goals = [int(rng.integers(3)) for _ in worlds]
    for t in range(longest):
        if t % k == 0:
            plan = policy(np.stack([look(w, g) for w, g in zip(worlds, goals)]))
            start = [w.hand.copy() for w in worlds]
        for i, w in enumerate(worlds):
            if w.done is None:
                w.step(start[i] + plan[i, t % k][:3], float(plan[i, t % k][3] > .5))
    good = np.mean([w.done == (g, True) for w, g in zip(worlds, goals)])
    hit = np.mean([w.fallen[g] > 0 and w.done is None for w, g in zip(worlds, goals)])
    return good, hit, np.mean([w.done is None and not w.fallen[g] for w, g in zip(worlds, goals)])


if __name__ == "__main__":
    X, Y = examples()
    print(f"50 examples, {len(X):,} pairs of what we see and what the person did next")
    for k in [int(v) for v in sys.argv[1:]] or [1, 5, 20, 50, 100]:
        good, hit, stuck = np.mean([test(learn(X, Y, k, seed), k) for seed in range(3)], 0)
        print(f"plan {k:3d} steps at once:  the cup is in the bin in {good:4.0%}   it hits the cup in {hit:4.0%}   it waits for ever in {stuck:4.0%}", flush=True)
