"""
Four stations in a row, and a bus that waits a bit   (Video 54)

What it does:  1. The chain: a drone flies over the parking lot of Video 52 and sends packed pictures (.jpg). Every picture is unpacked,
                  the car finder looks at it, the tracker gives every car a name, and a third network cuts out the exact shapes.
                  We measure every station.
               2. The bus (dynamic batching): many cameras send small pictures of cars to one network. The server collects them for a
                  moment and does them in one go. How long should it wait?
What it needs: onnxruntime, opencv-python, numpy, and the files that export_onnx.py and small_cars.py have written.
Run:           python serve.py chain
               python serve.py bus
This is how Triton works inside, in one small file. In a real warehouse, take Triton.
"""
import os
import queue
import sys
import threading
import time

import cv2
import numpy as np

from small_cars import sigmoid
from small_nets import DATA
from speed import session


# ---------------------------------------------------------------- the four stations
def decode(packed):
    """A .jpg is packed like a suitcase. Here, it's unpacked, made half as big, and its colours become numbers around zero."""
    picture = cv2.imdecode(np.frombuffer(packed, np.uint8), cv2.IMREAD_REDUCED_COLOR_2)
    return (picture.astype(np.float32) / 255 - .45).transpose(2, 0, 1)[None]


def detect(net, x, threshold=.35):
    """(score, x, y) for everything that could be a car. A low limit: the tracker decides."""
    score = sigmoid(net.run(None, {"picture": x})[0][0, 0])
    top = (score == cv2.dilate(score, np.ones((9, 9)))) & (score > threshold)
    cars = []
    for c in sorted(((float(score[j, i]), 4 * i + 2, 4 * j + 2) for j, i in zip(*np.where(top))), reverse=True):
        if all(np.hypot(c[1] - k[1], c[2] - k[2]) > 30 for k in cars):      # two tops on the same car count once
            cars.append(c)
    return cars


class Tracker:
    """Gives every car a name. A new name needs a clear look (0.62). A car that we know already may be less clear.
    And if it's hidden for a moment, we remember it for ten pictures, and we let it move on."""

    def __init__(self):
        self.known, self.next_name, self.move = {}, 1, np.zeros(2)          # name -> [x, y, how long not seen]

    def __call__(self, found, far=30, clear=.62):
        seen, steps = {}, []
        for score, x, y in found:
            best, name = far, None
            for n, (a, b, _) in self.known.items():
                d = np.hypot(a + self.move[0] - x, b + self.move[1] - y)
                if n not in seen and d < best:
                    best, name = d, n
            if name is not None:
                steps.append((x - self.known[name][0], y - self.known[name][1]))
            elif score > clear:
                name, self.next_name = self.next_name, self.next_name + 1
            if name is not None:
                seen[name] = [x, y, 0]
        for n, (a, b, age) in self.known.items():
            if n not in seen and age < 10:
                self.known[n] = [a + self.move[0], b + self.move[1], age + 1]
                seen[n] = self.known[n]
        if steps:
            self.move = np.median(steps, 0)                     # the drone flies on, so all cars move in the same way
        self.known = seen
        return {n: (int(x), int(y)) for n, (x, y, age) in seen.items() if age == 0}


def cut(x, p):
    """96 x 96 pixels around one car. What is outside the picture becomes grey."""
    big = np.pad(x[0], ((0, 0), (48, 48), (48, 48)))
    return big[:, p[1]:p[1] + 96, p[0]:p[0] + 96]


def segment(net, x, cars):
    return net.run(None, {"picture": np.stack([cut(x, p) for p in cars.values()])})[0][:, 0] > 0 if cars else []


def chain():
    photo = cv2.imread(DATA + "/map.jpg")
    finder, cutter = session("cars_int8.onnx"), session("cutter.onnx")
    frames = []
    for k in range(60):                                         # the drone flies over the parking lot, 24 pixels further every time
        y, x = 2500 + 24 * k, 300
        frames.append(cv2.imencode(".jpg", photo[y:y + 1280, x:x + 1280], [cv2.IMWRITE_JPEG_QUALITY, 90])[1].tobytes())
    track, times, most = Tracker(), [], 0
    for packed in frames:
        t = [time.perf_counter()]
        x = decode(packed); t.append(time.perf_counter())
        found = detect(finder, x); t.append(time.perf_counter())
        cars = track(found); t.append(time.perf_counter())
        segment(cutter, x, cars); t.append(time.perf_counter())
        times.append(np.diff(t) * 1000)
        most = max(most, len(cars))
    m = np.median(times[5:], 0)
    print(f"{len(frames)} pictures, {len(frames[0]) / 1e6:.2f} MB each, {track.next_name - 1} different cars, up to {most} at the same time")
    for name, v in zip(("decode", "detect", "track", "segment"), m):
        print(f"  {name:8s}{v:7.2f} ms")
    print(f"  together{m.sum():7.1f} ms, {1000 / m.sum():.0f} pictures per second")
    return frames


# ---------------------------------------------------------------- the bus
def bus(orders=1200, per_second=300, seats=16, wait=.005, name="cutter.onnx"):
    """Orders come in at random moments. The server waits until all seats are taken, or until the first one has waited long enough."""
    net, line, answers, trips = session(name), queue.Queue(), [], []
    rng = np.random.default_rng(0)
    picture = rng.normal(0, .2, (3, 96, 96)).astype(np.float32)
    net.run(None, {"picture": np.stack([picture] * seats)})

    def cameras():
        t = time.perf_counter()
        for gap in rng.exponential(1 / per_second, orders):
            t += gap
            time.sleep(max(0, t - time.perf_counter()))
            line.put((t, picture))

    threading.Thread(target=cameras, daemon=True).start()
    while len(answers) < orders:
        on_board = [line.get()]
        leave = on_board[0][0] + wait                           # the first passenger doesn't wait longer than this
        while len(on_board) < seats:
            try:
                on_board.append(line.get(timeout=max(0, leave - time.perf_counter())) if leave > time.perf_counter() else line.get_nowait())
            except queue.Empty:
                break
        net.run(None, {"picture": np.stack([p for _, p in on_board])})
        now = time.perf_counter()
        answers += [now - t for t, _ in on_board]
        trips.append(len(on_board))
    return np.mean(trips), 1000 * np.median(answers), 1000 * np.percentile(answers, 99)


if __name__ == "__main__":
    if sys.argv[1:] == ["bus"]:
        rate = float(os.environ.get("RATE", 300))
        net = session("cutter.onnx")
        for many in (1, 4, 16):
            x = np.zeros((many, 3, 96, 96), np.float32)
            t = []
            for _ in range(40):
                t0 = time.perf_counter(); net.run(None, {"picture": x}); t.append(time.perf_counter() - t0)
            print(f"{many:3d} at once: {1000 * np.median(t):.1f} ms, {many / np.median(t):.0f} per second")
        for what, seats, wait in (("a taxi: one at a time", 1, 0), ("a bus that never waits", 16, 0), ("a bus that waits 5 ms", 16, .005), ("a bus that waits 200 ms", 16, .2)):
            full, middle, slow = bus(per_second=rate, seats=seats, wait=wait)
            print(f"{what:26s}{full:5.1f} on board, {middle:7.1f} ms until the answer, the slowest 1 of 100: {slow:.0f} ms", flush=True)
    else:
        chain()
