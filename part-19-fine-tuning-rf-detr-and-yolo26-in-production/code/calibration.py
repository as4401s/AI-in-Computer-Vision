"""Does "80 percent sure" really mean: right in 80 of 100 cases?

We sort the answers into ten bins by their certainty. In each bin we compare two numbers: how sure the detector was on average, and
how many answers were right. The expected calibration error (ECE) is the average gap, and full bins count more than empty ones.
Then we repair the certainty. First with one single number, the temperature (Guo and colleagues, 2017). Then with two numbers, a factor and
a shift (Platt, 1999). We find them with the validation photos, and check them with the test photos.

What it needs:   numpy
What to expect:  for both detectors the ECE before, with a temperature, and with two numbers
"""
import numpy as np
from loco_tools import NAMES
from measures import load, match

LOWEST = .1                                      # answers below 10 percent are noise, and nobody uses them


def answers_and_truth(answers, truth, lowest=LOWEST):
    """All answers in two lists: how sure was the detector, and was it right (name right, and overlap 0.5 or more)?"""
    sure, right = [], []
    for (an, s, b), (tn, tb) in zip(answers, truth):
        for n in range(len(NAMES)):
            found = match(b[an == n], tb[tn == n], .5) >= 0
            keep = s[an == n] >= lowest
            sure.append(s[an == n][keep]), right.append(found[keep])
    return np.concatenate(sure), np.concatenate(right).astype(float)


def bins(sure, right, count=10):
    """For each bin: how many answers, how sure on average, how many of them right."""
    which = np.minimum((sure * count).astype(int), count - 1)
    return [(int((which == k).sum()), float(sure[which == k].mean()), float(right[which == k].mean())) for k in range(count) if (which == k).any()]


def ece(sure, right):
    """Expected calibration error: the average gap between sure and right."""
    return sum(n * abs(s - r) for n, s, r in bins(sure, right)) / len(sure)


def cool(sure, temperature):
    """Back to the number before the sigmoid, divide it by the temperature, and through the sigmoid again."""
    sure = np.clip(sure, 1e-6, 1 - 1e-6)
    return 1 / (1 + np.exp(-np.log(sure / (1 - sure)) / temperature))


def best_temperature(sure, right):
    """Try many temperatures, and take the one with the smallest loss (cross-entropy)."""
    def loss(t):
        p = np.clip(cool(sure, t), 1e-6, 1 - 1e-6)
        return -np.mean(right * np.log(p) + (1 - right) * np.log(1 - p))
    many = np.exp(np.linspace(np.log(.2), np.log(5), 400))
    return float(many[np.argmin([loss(t) for t in many])])


def two_numbers(sure, factor, shift):
    """The same with two numbers: multiply with a factor, and add a shift."""
    sure = np.clip(sure, 1e-6, 1 - 1e-6)
    return 1 / (1 + np.exp(-(factor * np.log(sure / (1 - sure)) + shift)))


def best_two_numbers(sure, right):
    """The factor and the shift with the smallest loss. Newton's method needs only a few steps for that."""
    sure = np.clip(sure, 1e-6, 1 - 1e-6)
    x, now = np.stack([np.log(sure / (1 - sure)), np.ones(len(sure))], 1), np.array([1., 0.])
    for _ in range(30):
        p = 1 / (1 + np.exp(-x @ now))
        now -= np.linalg.solve((x * (p * (1 - p))[:, None]).T @ x, x.T @ (p - right))
    return now.tolist()


if __name__ == "__main__":
    for detector in ("yolo26n", "rfdetr"):
        val = answers_and_truth(*load(detector, "val"))
        t, (factor, shift) = best_temperature(*val), best_two_numbers(*val)
        print(f"{detector}: temperature {t:.2f}, or factor {factor:.2f} and shift {shift:.2f}")
        for part in ("test_same", "test_new"):
            sure, right = answers_and_truth(*load(detector, part))
            print(f"   {part:10s} {len(sure):6,} answers, sure {sure.mean():.3f}, right {right.mean():.3f}     ECE {ece(sure, right):.3f}"
                  f"   with temperature {ece(cool(sure, t), right):.3f}   with two numbers {ece(two_numbers(sure, factor, shift), right):.3f}")
