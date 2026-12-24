"""A small car radar: from rising tones to distance and speed.

What it does : simulates the echoes of a car, a person and a wall for 128 chirps, runs two Fourier
               transforms, and finds the three things again in the range-Doppler map
What it needs: numpy
What to expect: the car at 30.0 m with -15.2 m/s, the person at 12.0 m with 1.7 m/s, the wall at 45.0 m
Run          : python code/radar_simulation.py
"""
import numpy as np

# --- 1. The radar ---------------------------------------------------------------------------------------
C = 299_792_458.0            # speed of light in metres per second
CARRIER = 77e9               # car radars send at about 77 billion hertz: the wave is 3.9 mm long
BANDWIDTH = 1e9              # how far the tone goes up during one chirp
CHIRP = 30e-6                # length of one chirp in seconds
REPEAT = 36e-6               # a new chirp starts every 36 microseconds
SAMPLES, CHIRPS = 512, 128
wave = C / CARRIER

# --- 2. The world: distance in metres, speed in m/s (minus = it comes closer), strength of the echo ---------
things = {"car": (30.0, -15.0, 1.0), "person": (12.0, 1.5, 0.22), "wall": (45.0, 0.0, 1.4)}
t = np.arange(SAMPLES) * CHIRP / SAMPLES
rng = np.random.default_rng(1)
echo = np.zeros((CHIRPS, SAMPLES), complex)
for distance, speed, strength in things.values():
    for k in range(CHIRPS):
        delay = 2 * (distance + speed * k * REPEAT) / C                          # there and back
        echo[k] += strength * np.exp(2j * np.pi * (BANDWIDTH / CHIRP * delay * t + CARRIER * delay))
echo += 0.35 * (rng.normal(size=echo.shape) + 1j * rng.normal(size=echo.shape))  # noise

# --- 3. Two Fourier transforms: along each row for the distance, along each column for the speed ---------------
rows = np.fft.fft(echo * np.hanning(SAMPLES), axis=1)
both = np.fft.fftshift(np.fft.fft(rows * np.hanning(CHIRPS)[:, None], axis=0), axes=0)
power = 20 * np.log10(np.abs(both))
metres = C / (2 * BANDWIDTH)                          # one column of the map
speeds = wave / (2 * CHIRPS * REPEAT)                 # one row of the map
print(f"one step: {metres * 100:.0f} cm and {speeds:.2f} m/s")

# --- 4. The three strongest spots ---------------------------------------------------------------------------------
left = power.copy()
for _ in range(3):
    row, col = np.unravel_index(left.argmax(), left.shape)
    print(f"found: {col * metres:5.1f} m, {(row - CHIRPS // 2) * speeds:6.1f} m/s")
    left[max(0, row - 4):row + 5, max(0, col - 4):col + 5] = -999    # remove this spot and look for the next

# --- 5. The two formulas of the lesson, with the numbers of the car -------------------------------------------------
beat = 2 * 30.0 / C * BANDWIDTH / CHIRP
print(f"difference of the tones: {beat / 1e6:.2f} million hertz -> {C * beat * CHIRP / (2 * BANDWIDTH):.1f} m")
shift = 2 * 15.0 / wave
print(f"Doppler shift: {shift:,.0f} hertz -> {wave * shift / 2:.1f} m/s")
