"""worked_examples.py : the small numbers of video 43, to check them yourself.

  python worked_examples.py

What it needs:   numpy
"""
import numpy as np


def causal_padding():
    film = np.array([1.0, 2, 3, 4, 5])
    late = np.array([1.0, 2, 3, 4, 50])                          # only the last frame is another one
    normal = lambda f, t: np.mean(np.append(f, 0)[t - 1:t + 2])
    causal = lambda f, t: np.mean(np.concatenate([[0, 0], f])[t:t + 3])
    print("1. causal padding (mean of three frames)")
    print(f"   normal filter, frame 4: {normal(film, 3):.0f}. The last frame becomes 50: {normal(late, 3):.0f}")
    print(f"   causal filter, frame 4: {causal(film, 3):.0f}. The last frame becomes 50: {causal(late, 3):.0f}")
    print(f"   causal filter, frame 2: ({film[1]:.0f} + {film[0]:.0f} + 0) / 3 = {causal(film, 1):.0f}")


def looks(t, s):
    """how many looks attention needs: t moments with s tiles"""
    return (t * s) ** 2, t * s * s, s * t * t


def attention():
    print("2. attention")
    for t, s in ((3, 4), (21, 1560)):
        full, space, time = looks(t, s)
        print(f"   {t} moments with {s} tiles: full {full:,}   factorised {space:,} + {time:,} = {space + time:,}   ({full / (space + time):.1f} times less)")


def two_ghosts():
    print("3. the ball goes left or right. One pixel on the left side: 1 with the ball, 0 without it")
    for guess in (1.0, 0.5):
        a, b = (guess - 1) ** 2, (guess - 0) ** 2
        print(f"   the network says {guess}: mistakes {a} and {b}, mean {(a + b) / 2}")


def latent_loss(predicted, target):
    # compare numbers with numbers. No pixel is painted
    loss = np.abs(predicted - target).mean()
    return loss


def latent_prediction():
    print("4. latent prediction")
    print(f"   {latent_loss(np.array([0.5, 1.0, 0.2]), np.array([0.4, 1.2, 0.5])):.1f}")
    print(f"   {latent_loss(np.array([2.0, 4.0]), np.array([1.0, 7.0])):.0f}")


def cross_entropy_method():
    hand, goal = 2, 7
    print("5. the cross-entropy method: the hand is at 2, the goal is at 7")
    for moves in (np.array([-1, 1, 4, 8]), np.array([5, 6, 7, 8])):
        far = np.abs(hand + moves - goal)
        best = moves[np.argsort(far)[:2]]
        print(f"   moves {moves}: the hand is at {hand + moves}, distance {far}. The best two: {np.sort(best)}, their mean {best.mean():.1f}")


if __name__ == "__main__":
    causal_padding()
    attention()
    two_ghosts()
    latent_prediction()
    cross_entropy_method()
