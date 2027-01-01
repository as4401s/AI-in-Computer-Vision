"""Where is the camera in the hand? The robot looks at a chessboard from several places. Then AX = XB, solved with OpenCV.

    python hand_eye.py             # 12 pictures from ../data/calibration
    python hand_eye.py looks       # how many looks do we need? (8 robots, 3 to 25 looks)
    python hand_eye.py record      # takes 12 new pictures in the simulation
"""
import json, os, sys
import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
FOLDER = os.path.join(HERE, "..", "data", "calibration")
SQUARE, NX, NY = .025, 9, 6                                        # one square is 25 mm, and there are 9 x 6 corners inside
CORNERS = np.zeros((NX * NY, 3), np.float32)
CORNERS[:, :2] = np.mgrid[0:NX, 0:NY].T.reshape(-1, 2) * SQUARE
TRUTH = np.array([65, 0, 35])                                      # here we have put it, in millimetres


class Hand:
    """what the robot knows from its seven joints: how the hand is turned, and where it is"""
    def __init__(self, R, t):
        self.R, self.t = np.array(R), np.array(t)


def find_board(picture, K=None):
    """where is the board for the camera?"""
    h, w = picture.shape[:2]
    if K is None:
        f = h / 2 / np.tan(np.radians(46) / 2)                     # the camera sees 46 degrees from top to bottom
        K = np.array([[f, 0, w / 2 - .5], [0, f, h / 2 - .5], [0, 0, 1]])
    gray = cv2.cvtColor(picture, cv2.COLOR_BGR2GRAY)
    ok, c = cv2.findChessboardCornersSB(gray, (NX, NY), None)
    if not ok:
        raise ValueError("no board in this picture")
    ok, r, t = cv2.solvePnP(CORNERS, c, K, None)
    return cv2.Rodrigues(r)[0], t


def calibrate():
    hands = json.load(open(os.path.join(FOLDER, "hands.json")))
    looks = [(Hand(h["R"], h["t"]), cv2.imread(os.path.join(FOLDER, f"look{i:02d}.jpg"))) for i, h in enumerate(hands)]

    A_R, A_t, B_R, B_t = [], [], [], []
    for hand, picture in looks:
        A_R.append(hand.R); A_t.append(hand.t)      # the hand
        r, t = find_board(picture)
        B_R.append(r); B_t.append(t)                # the board
    R, t = cv2.calibrateHandEye(A_R, A_t, B_R, B_t)
    print((t * 1000).round(1))

    print("we have put it at", TRUTH, "mm. Wrong by", round(float(np.linalg.norm(t.ravel() * 1000 - TRUTH)), 2), "mm")


def how_many():
    """the same with 3 to 25 looks. The board was found in 8 x 25 pictures with noise, and the joints are wrong by half a millimetre"""
    D = np.load(os.path.join(FOLDER, "looks25.npz"))
    for k in (3, 4, 5, 7, 10, 15, 20, 25):
        wrong = []
        for robot in range(8):
            r = np.random.default_rng([robot, k])
            for _ in range(40):
                tA = [t + r.normal(0, .0005, 3) for t in D["hand_t"][robot, :k]]
                _, t = cv2.calibrateHandEye(list(D["hand_R"][robot, :k]), tA, list(D["board_R"][robot, :k]), list(D["board_t"][robot, :k]), method=cv2.CALIB_HAND_EYE_PARK)
                wrong.append(np.linalg.norm(t.ravel() * 1000 - TRUTH))
        print(f"{k:2d} looks: wrong by {np.median(wrong):.2f} mm")


def record(n=12, seed=3):
    """the hand flies to n places around the board, and always looks at it"""
    from robot_world import World, HOME, turn_z, mj
    px, file = 60, os.path.join(HERE, "board.png")
    I = np.full(((NY + 3) * px, (NX + 3) * px), 255, np.uint8)
    for i in range(NY + 1):
        for j in range(NX + 1):
            if (i + j) % 2 == 0:
                I[(i + 1) * px:(i + 2) * px, (j + 1) * px:(j + 2) * px] = 15
    cv2.imwrite(file, np.dstack([I] * 3))

    def board(spec):
        spec.add_texture(name="board", type=mj.mjtTexture.mjTEXTURE_2D, file=file)
        m = spec.add_material(name="board")
        m.textures[mj.mjtTextureRole.mjTEXROLE_RGB] = "board"
        m.texuniform, m.texrepeat = False, [1, 1]
        spec.worldbody.add_geom(name="board", type=mj.mjtGeom.mjGEOM_BOX, size=[(NX + 3) * SQUARE / 2, (NY + 3) * SQUARE / 2, .002], pos=[.52, 0, .003], material="board")

    w, r, middle, hands = World([], extra=board, width=1280, height=960), np.random.default_rng(seed), np.array([.52, 0, .003]), []
    os.makedirs(FOLDER, exist_ok=True)
    while len(hands) < n:
        side, up, far = r.uniform(0, 2 * np.pi), np.radians(r.uniform(52, 84)), r.uniform(.30, .44)
        z = -np.array([np.cos(side) * np.cos(up), np.sin(side) * np.cos(up), np.sin(up)])       # the direction in which the hand looks
        x = np.array([1., 0, 0])
        x = x - z * (x @ z)
        x /= np.linalg.norm(x)
        R = np.stack([x, np.cross(z, x), z], 1) @ turn_z(r.uniform(-.6, .6))
        q, e = w.joints_for(middle - z * far - R @ np.array([.065, 0, 0]) + r.uniform(-.015, .015, 3), R, HOME, 80)
        if e > .004:
            continue                                               # the arm can't get there
        w.d.qpos[:7] = q
        mj.mj_forward(w.m, w.d)
        picture = np.clip(w.look()[0] + r.normal(0, 4, (960, 1280, 3)), 0, 255).astype(np.uint8)[:, :, ::-1].copy()
        try:
            find_board(picture)
        except ValueError:
            continue
        cv2.imwrite(os.path.join(FOLDER, f"look{len(hands):02d}.jpg"), picture, [cv2.IMWRITE_JPEG_QUALITY, 92])
        hands.append(dict(R=w.d.xmat[w.hand].reshape(3, 3).tolist(), t=w.d.xpos[w.hand].tolist()))
    json.dump(hands, open(os.path.join(FOLDER, "hands.json"), "w"))
    os.remove(file)
    print("saved", n, "looks")


if __name__ == "__main__":
    {"looks": how_many, "record": record}.get(sys.argv[1] if len(sys.argv) > 1 else "", calibrate)()
