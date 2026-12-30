"""worked_examples.py : every small number that the video calculates by hand. Needs only NumPy.

  python worked_examples.py
"""
import numpy as np

print("1. One small step of noise, for one pixel: x = sqrt(1 - beta) * x + sqrt(beta) * noise")
x, beta, noise = .8, .02, .5
print(f"   pixel {x}, beta {beta}, noise {noise}: {np.sqrt(1 - beta):.2f} * {x} + {np.sqrt(beta):.2f} * {noise} = {np.sqrt(1 - beta) * x + np.sqrt(beta) * noise:.2f}")

print("2. The schedule: beta grows from 0.0001 to 0.02 in 1,000 steps. How much of the picture is left, and how much noise is there?")
b = np.linspace(1e-4, .02, 1000)
bar = np.cumprod(1 - b)
for t in (1, 10, 100, 210, 300, 500, 1000):
    print(f"   step {t:4d}: {np.sqrt(bar[t - 1]):.3f} * picture + {np.sqrt(1 - bar[t - 1]):.3f} * noise")

print("3. One jump to step 210: 0.8 * picture + 0.6 * noise")
x0, e = .5, -1.
xt = .8 * x0 + .6 * e
print(f"   pixel {x0}, noise {e:.0f}: 0.8 * {x0} + 0.6 * ({e:.0f}) = {xt:.1f}")
print(f"   pause and try, 0.6 * picture + 0.8 * noise, pixel 0.5, noise 1: {.6 * .5 + .8 * 1:.1f}")
print(f"4. And back: if we know the noise, we know the picture: ({xt:.1f} - 0.6 * ({e:.0f})) / 0.8 = {(xt - .6 * e) / .8:.1f}")

print("5. The mistake of the network: the mean of the squared differences")
true, guess = np.array([.5, -1., .2]), np.array([.4, -.8, .2])
print(f"   noise {true}, guess {guess}: squares {np.round((true - guess) ** 2, 2)}, mean {np.mean((true - guess) ** 2):.3f}")

print("6. Guidance: go further in the direction of the label")
without, with_label = .2, .4
print(f"   without {without}, with the label {with_label}, guidance 3: {without} + 3 * ({with_label} - {without}) = {without + 3 * (with_label - without):.1f}")
print(f"   pause and try, without 0.1, with the label 0.3, guidance 2: {.1 + 2 * (.3 - .1):.1f}")

print("7. FID with only one feature: the distance of the two middles, squared, plus the difference of the two spreads, squared")
m1, s1, m2, s2 = 5., 2., 2., 1.
print(f"   real: middle {m1:.0f}, spread {s1:.0f}; invented: middle {m2:.0f}, spread {s2:.0f}: ({m1:.0f} - {m2:.0f})^2 + ({s1:.0f} - {s2:.0f})^2 = {(m1 - m2) ** 2 + (s1 - s2) ** 2:.0f}")
