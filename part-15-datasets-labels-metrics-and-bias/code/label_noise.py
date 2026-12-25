"""What do wrong labels do? We flip some labels of the training photos on purpose.

What it does : trains the small CNN of xray_report.py again and again, with 0, 10, 20, 30 and 40 percent wrong training labels.
               The labels of the test stay as they are. Three trainings for every number
What it needs: numpy, torch. About ten minutes without a graphics card
Run          : python code/label_noise.py
"""
import numpy as np

from xray_report import load, logits, train

if __name__ == "__main__":
    (x, y), (xv, yv), (xt, yt) = load()
    for share in (0.0, 0.1, 0.2, 0.3, 0.4):
        valid, test = [], []
        for seed in range(3):
            chance = np.random.RandomState(seed)
            wrong = chance.rand(len(y)) < share
            model = train(x, np.where(wrong, 1 - y, y), epochs=8, seed=seed)
            valid.append(100 * (logits(model, xv).argmax(1).numpy() == yv).mean())
            test.append(100 * (logits(model, xt).argmax(1).numpy() == yt).mean())
        print(f"{100 * share:3.0f} % wrong labels: validation right {np.mean(valid):.1f} %   test right {np.mean(test):.1f} %   (single trainings: {', '.join(f'{v:.1f}' for v in valid)})", flush=True)
