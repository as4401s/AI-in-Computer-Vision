"""The trajectory plot: the way of the camera from above, compared with the truth.

Try it:          python plot_way.py          (after slam.py)
You need:        numpy, matplotlib, and data/results/slam.npz
What comes out:  data/trajectory.png, three pictures side by side: visual odometry alone,
                 after the pose graph, and after bundle adjustment. The red lines are the errors.
"""
import matplotlib
matplotlib.use("Agg")                                                     # draw into a file, without a window
import matplotlib.pyplot as plt
import numpy as np

from slam import DATA, compare

S = np.load(DATA / "results/slam.npz")
truth = S["truth"]
figure, boxes = plt.subplots(1, 3, figsize=(16, 5.6), sharex=True, sharey=True)
for box, name, title in zip(boxes, ("place", "graph", "final"), ("visual odometry alone", "after the pose graph", "after bundle adjustment")):
    way, error = compare(S[name], truth)                                  # lay our way onto the truth
    for i in range(0, len(way), 25):
        box.plot([way[i, 0], truth[i, 0]], [way[i, 1], truth[i, 1]], color="#e4574c", lw=1)
    box.plot(truth[:, 0], truth[:, 1], color="black", lw=2, label="the truth")
    box.plot(way[:, 0], way[:, 1], color="#e0a200", lw=2, label="our way")
    ate = 100 * np.sqrt((error ** 2).mean())
    box.set_title(f"{title}: ATE {ate:.0f} cm")
    box.set_aspect("equal")
    box.set_xlabel("metres")
    print(f"{title:26s} ATE {ate:5.1f} cm")
boxes[0].legend(loc="lower left")
figure.tight_layout()
figure.savefig(DATA / "trajectory.png", dpi=110)
print("saved: data/trajectory.png")
