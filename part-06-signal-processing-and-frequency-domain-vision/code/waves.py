"""Splits pictures into waves with the fast Fourier transform, changes the waves, and goes back.

What it does: keeps only the slow waves of a dog, swaps the phase of a dog and a guitar, removes stripes from a
brain scan by setting two dots to zero, folds the scan by measuring only every second line, and measures the speed.
What it needs: numpy, scipy, opencv-python. Input: data/dog.png, data/guitar.png, data/brain_slice.npz.
What to expect: the numbers of the video, and the pictures data/waves_*.png.
"""
from pathlib import Path
import time
import cv2
import numpy as np
from scipy import ndimage, signal

DATA = Path(__file__).resolve().parents[1] / "data"

def load(name):
    """a photo in grey, 512 x 512 pixels"""
    return cv2.resize(cv2.imread(str(DATA / name), 0), (512, 512), interpolation=cv2.INTER_AREA).astype(float)

def save(name, picture):
    """stretch the values to 0 ... 255 and write the picture"""
    lo, hi = np.percentile(picture, (1, 99))
    cv2.imwrite(str(DATA / name), np.clip((picture - lo) / (hi - lo) * 255, 0, 255).astype(np.uint8))

img = load("dog.png")

# ---- the equaliser: keep only the slow waves
waves = np.fft.fftshift(np.fft.fft2(img))

v, u = np.mgrid[-256:256, -256:256]
keep = u**2 + v**2 <= 30**2

soft = np.fft.ifft2(np.fft.ifftshift(waves * keep)).real
print("waves kept:", (100 * keep.mean()).round(1), "%")
print("mean error:", abs(soft - img).mean().round(1))
save("waves_soft.png", soft)

# ---- build the dog from its strongest waves only
F = np.fft.fft2(img)
order = np.sort(np.abs(F).ravel())[::-1]
for n in (10, 100, 1000, 10000):
    part = np.fft.ifft2(np.where(np.abs(F) >= order[n - 1], F, 0)).real
    print(f"{n:>6} of {F.size} waves: mean error {np.abs(part - img).mean():.1f}")

# ---- the magnitude of the dog with the phase of the guitar, and the other way round
G = np.fft.fft2(load("guitar.png"))
save("waves_guitar_phase.png", np.fft.ifft2(np.abs(F) * np.exp(1j * np.angle(G))).real)
save("waves_dog_phase.png", np.fft.ifft2(np.abs(G) * np.exp(1j * np.angle(F))).real)

# ---- repair a scan: the stripes are only two dots in the map of the waves
scan = np.load(DATA / "brain_slice.npz")["picture"]
S = np.fft.fftshift(np.fft.fft2(scan))
broken = S.copy()
for dy, dx in ((19, 27), (-19, -27)):          # one wrong measurement and its twin
    broken[128 + dy, 128 + dx] += 0.1 * np.abs(S).max()
back = lambda K: np.abs(np.fft.ifft2(np.fft.ifftshift(K)))
fixed = broken.copy()
for dy, dx in ((19, 27), (-19, -27)):
    fixed[127 + dy:130 + dy, 127 + dx:130 + dx] = 0
print(f"error with stripes: {np.abs(back(broken) - scan).mean():.4f}, after the repair: {np.abs(back(fixed) - scan).mean():.4f}")
save("waves_stripes.png", back(broken)); save("waves_repaired.png", back(fixed))

# ---- a faster scan: every second line is missing, and the brain folds over itself
half = S.copy(); half[1::2] = 0
save("waves_folded.png", back(half))

# ---- two ways to the same blur: the sliding window and the multiplication of the waves
picture, window = np.random.rand(1000, 1000), np.random.rand(101, 101)
t0 = time.time(); a = signal.fftconvolve(picture, window, mode="same")
t1 = time.time(); b = ndimage.convolve(picture, window, mode="constant")
t2 = time.time()
print(f"waves: {t1 - t0:.2f} s, sliding window: {t2 - t1:.1f} s, largest difference: {np.abs(a - b).max():.0e}")
