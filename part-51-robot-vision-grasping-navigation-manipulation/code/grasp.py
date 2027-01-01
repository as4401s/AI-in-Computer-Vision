"""Where can two fingers hold this thing? Only from the depth picture, without knowing what it is.

Two sides that lie opposite each other, room for the fingers next to them, and close to the middle.

    python grasp.py                          # a mug: shows the best place and saves grasp.png
    python grasp.py Cole_Hardware_Hammer_Black
"""
import sys
import cv2
import numpy as np

CELL = .002                       # one field of the height map = 2 mm
N = 260                           # 260 x 260 fields = 52 x 52 cm
THICK, WIDE = .016, .022          # a finger is 16 mm thick and 22 mm wide
OPEN = .078                       # the hand opens 78 mm
DEEP = .045                       # a finger goes down at most 45 mm next to the thing


def height_map(points, middle, low=-.02, high=.4):
    """3D points -> a map from above: how high is it here?"""
    p = points.reshape(-1, 3)
    u = ((p[:, 0] - middle[0]) / CELL + N / 2).astype(int)
    v = ((p[:, 1] - middle[1]) / CELL + N / 2).astype(int)
    k = (u >= 0) & (u < N) & (v >= 0) & (v < N) & (p[:, 2] > low) & (p[:, 2] < high)
    H = np.full((N, N), np.nan, np.float32)
    order = np.argsort(p[k, 2])                                    # the highest point of a field wins
    H[v[k][order], u[k][order]] = p[k, 2][order]
    h = np.nan_to_num(H, nan=-1)
    h = np.where(h < -.5, cv2.morphologyEx(h, cv2.MORPH_CLOSE, np.ones((3, 3))), h)      # small holes: take the neighbours
    return np.where(h < -.5, 0, h)                                 # what nobody saw counts as table


def highest(I, wx, wy):
    """for every field: what is the highest thing in a window of wx times wy metres?"""
    return cv2.dilate(I, np.ones((max(1, int(round(wy / CELL))), max(1, int(round(wx / CELL))))))


def plan(H, mask=None, directions=18):
    """tries all places, 18 directions and 5 openings.
    Gives a list, the best one first: (score, u, v, angle, opening, height of the finger tips, width of the thing, height of the thing)"""
    M = (H > .008) if mask is None else mask & (H > .008)
    M = M.astype(np.uint8)
    if M.sum() < 20:
        return []
    ys, xs = np.nonzero(M)
    w = H[ys, xs]
    heavy = np.array([(xs * w).sum() / w.sum(), (ys * w).sum() / w.sum()])       # about the centre of mass
    thing = np.where(M > 0, H, 0).astype(np.float32)
    everything = np.where(H > .008, H, 0).astype(np.float32)

    first = []
    for a in range(directions):
        # turn the map, so that the fingers always close from the left and from the right
        T = cv2.getRotationMatrix2D((N / 2, N / 2), np.degrees(np.pi * a / directions), 1)
        R, Rt = cv2.warpAffine(everything, T, (N, N)), cv2.warpAffine(thing, T, (N, N))
        cx, cy = T @ np.array([heavy[0], heavy[1], 1])
        finger = highest(R, THICK, WIDE)                           # how high is it where a finger would be?
        for opening in (.02, .035, .05, .065, OPEN):
            s = int(round((opening / 2 + THICK / 2) / CELL))
            sides = np.maximum(np.roll(finger, s, 1), np.roll(finger, -s, 1))    # left finger, right finger
            inside = highest(Rt, opening - .004, WIDE * .8)        # how high is the thing between them?
            deep = np.minimum(inside - sides, np.minimum(inside - .004, DEEP))   # so deep can the fingers go
            deep[:, :s + 8] = 0
            deep[:, N - s - 8:] = 0
            yy, xx = np.mgrid[0:N, 0:N]
            far = np.hypot(xx - cx, yy - cy) * CELL
            score = np.where(deep > .01, np.minimum(deep, .03) / .03, 0) * np.exp(-(far / .05) ** 2 * .7)
            for _ in range(3):                                     # keep the three best places of this direction
                y, x = divmod(int(score.argmax()), N)
                if score[y, x] <= .02:
                    break
                first.append((float(score[y, x]), x, y, a, opening, float(deep[y, x]), float(inside[y, x]), float(far[y, x])))
                score[max(0, y - 6):y + 7, max(0, x - 6):x + 7] = 0
    first.sort(reverse=True)

    # now look at the 60 best ones again: are the two sides really opposite each other, and flat?
    best = []
    for score, x, y, a, opening, deep, top, far in first[:60]:
        angle = np.pi * a / directions
        T = cv2.getRotationMatrix2D((N / 2, N / 2), np.degrees(angle), 1)
        R = cv2.warpAffine(thing, T, (N, N))
        tip = top - deep
        k, half = int(opening / 2 / CELL) - 1, int(WIDE / 2 / CELL)
        S = R[max(0, y - half):y + half + 1, x - k:x + k + 1] > tip + min(.008, deep * .5)     # a cut at the height of the finger tips
        rows = S.any(1)
        if rows.sum() < max(3, .35 * len(S)):
            continue
        left = np.argmax(S, 1)[rows].astype(float)                 # the left and the right edge, row by row
        right = (S.shape[1] - 1 - np.argmax(S[:, ::-1], 1))[rows].astype(float)
        yy = np.nonzero(rows)[0].astype(float)
        fl = np.polyfit(yy, left, 1) if len(yy) > 3 else [0, 0]
        fr = np.polyfit(yy, right, 1) if len(yy) > 3 else [0, 0]
        slope_l, slope_r = np.arctan(fl[0]), np.arctan(fr[0])      # 0 = the finger pushes straight against the side
        rough = (np.std(left - np.polyval(fl, yy)) + np.std(right - np.polyval(fr, yy))) * CELL if len(yy) > 3 else .003
        width = (np.median(right) - np.median(left) + 1) * CELL
        shift = (np.median(right) + np.median(left)) / 2 - k
        flat = np.exp(-((slope_l / .35) ** 2 + (slope_r / .35) ** 2) / 2) * np.exp(-rough / .003)
        q = score * flat * (.4 + .6 * rows.mean())
        u, v = cv2.invertAffineTransform(T) @ np.array([x + shift, y, 1.])
        best.append((q, u, v, angle, min(OPEN, width + .022), tip, width, top))
    best.sort(reverse=True)
    return best


def to_world(g, middle):
    """from the fields of the map back to metres"""
    return np.array([(g[1] - N / 2) * CELL + middle[0], (g[2] - N / 2) * CELL + middle[1], g[5]])


def draw(H, g, zoom=3):
    """the height map as a picture, with the two fingers"""
    I = cv2.applyColorMap(np.clip(H / max(.02, H.max()) * 255, 0, 255).astype(np.uint8), cv2.COLORMAP_VIRIDIS)
    I = cv2.resize(I, None, fx=zoom, fy=zoom, interpolation=cv2.INTER_NEAREST)
    c, s = np.cos(g[3]), np.sin(g[3])
    for side in (-1, 1):
        d = side * (g[4] / 2 + THICK / 2) / CELL
        box = cv2.boxPoints((((g[1] + c * d) * zoom, (g[2] + s * d) * zoom), (THICK / CELL * zoom, WIDE / CELL * zoom), np.degrees(g[3])))
        cv2.fillPoly(I, [box.astype(int)], (80, 110, 255))
    return I


if __name__ == "__main__":
    from robot_world import World, DOWN, grab, height
    name = sys.argv[1] if len(sys.argv) > 1 else "Cole_Hardware_Mug_Classic_Blue"
    r, middle = np.random.default_rng(0), (.5, 0)
    w = World([name])
    w.put(0, .5 + r.uniform(-.06, .06), r.uniform(-.08, .08), .02, r.uniform(0, 6.28))
    w.step(.8)
    w.move(np.array([.5, 0, .38]), DOWN, .6)
    w.step(.3)
    _, depth = w.look(noise=r)
    H = height_map(w.points(depth), middle)
    G = plan(H)
    if not G:
        sys.exit("no place for the fingers")
    p = to_world(G[0], middle)
    print("place ", p.round(3), "m")
    print("angle ", round(np.degrees(G[0][3])), "degrees")
    print("width ", round(G[0][6] * 1000), "mm, score", round(G[0][0], 2))
    cv2.imwrite("grasp.png", draw(H, G[0]))
    z = height(w)
    grab(w, p, G[0][3], G[0][4])
    print("in the hand:", "yes" if height(w) - z > .1 else "no", " (the picture: grasp.png)")
