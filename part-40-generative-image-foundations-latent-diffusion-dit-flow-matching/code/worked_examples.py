"""worked_examples.py : every small number that the video calculates by hand.

What it needs:   numpy
"""
import numpy as np

print("1. The latent: 128 x 128 x 3 =", f"{128 * 128 * 3:,}", "numbers become 16 x 16 x 4 =", f"{16 * 16 * 4:,}:", 128 * 128 * 3 // (16 * 16 * 4), "times fewer")
print("   Stable Diffusion: 512 x 512 x 3 =", f"{512 * 512 * 3:,}", "become 64 x 64 x 4 =", f"{64 * 64 * 4:,}:", 512 * 512 * 3 // (64 * 64 * 4), "times fewer")

kl = lambda m, s: .5 * (m ** 2 + s ** 2 - 1 - np.log(s ** 2))
print("2. The KL loss of one latent number: 0.5 * (middle^2 + spread^2 - 1 - ln(spread^2))")
print(f"   middle 0, spread 1: {kl(0, 1):.2f}      middle 2, spread 1: {kl(2, 1):.2f}")

noise, picture, t = -.6, .4, .25
x, way = (1 - t) * noise + t * picture, picture - noise
print("3. The straight line: x_t = (1 - t) * noise + t * picture")
print(f"   noise {noise}, picture {picture}, t = {t}: 0.75 * (-0.6) + 0.25 * 0.4 = {x:.2f}")
print(f"   the way: picture - noise = {way:.1f}")
print(f"   from there, the rest of the way: {x:.2f} + 0.75 * {way:.1f} = {x + (1 - t) * way:.1f}, the picture")
print("4. Pause and try: noise 1, picture 0, t = 0.5")
print(f"   x = {.5 * 1 + .5 * 0:.1f}, the way = {0 - 1}")
print("5. Three pixels, the loss: way [1, -0.5, 0.2], the network says [0.8, -0.5, 0.4]")
a, b = np.array([1, -.5, .2]), np.array([.8, -.5, .4])
print("   squares", ((a - b) ** 2).round(2), f"mean {((a - b) ** 2).mean():.3f}")
print("6. Guidance: without text 0.2, with the text 0.5, guidance 3")
print(f"   0.2 + 3 * (0.5 - 0.2) = {.2 + 3 * (.5 - .2):.1f}")
print("7. adaLN-Zero, for one number of a token: x = 0.5, shift 0.1, scale 0.2")
h = .5 * (1 + .2) + .1
print(f"   0.5 * (1 + 0.2) + 0.1 = {h:.1f}")
print(f"   the block makes 2.0 of it. gate 0: 0.5 + 0 * 2.0 = {.5 + 0 * 2.:.1f}      gate 0.3: 0.5 + 0.3 * 2.0 = {.5 + .3 * 2.:.1f}")
print("8. Tokens: a patch of 2 x 2 in a latent of 16 x 16:", (16 // 2) ** 2, "tokens. On the pixels, 128 x 128:", f"{(128 // 2) ** 2:,}", "tokens")
print("   every token looks at every token:", f"{64 ** 2:,}", "against", f"{4096 ** 2:,}", "pairs,", f"{4096 ** 2 // 64 ** 2:,}", "times as many")
g = np.random.default_rng(0).standard_normal(1_000_000)
s = 1 / (1 + np.exp(-g))
print(f"9. Logit-normal: how often is t between 0.25 and 0.75? {((s > .25) & (s < .75)).mean():.0%} (without it: 50%). Between 0 and 0.1? {(s < .1).mean():.1%} (without it: 10%)")
