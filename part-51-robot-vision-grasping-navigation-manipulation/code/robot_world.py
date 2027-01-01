"""The robot kitchen: a real arm (7 joints), a hand with two fingers, a camera in the hand, and scanned things on a table.

Everything here is a simulation with MuJoCo. Units: metres, kilograms, seconds, newtons.
The table is the plane z = 0. The robot stands at (0, 0) and looks along x.

    python robot_world.py        # builds a small scene and saves world.png
"""
import json, os, sys
if sys.platform.startswith("linux"):
    os.environ.setdefault("MUJOCO_GL", "egl")                      # pictures without a window
import mujoco as mj
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data")
SIZE = json.load(open(os.path.join(DATA, "things.json")))         # name -> length, width, height

CAMERA = np.array([.065, 0, .035])                                # where the camera sits in the hand. Calibration has to find this again
HOME = np.array([0, -.35, 0, -2.2, 0, 1.9, np.pi / 4])            # seven angles: the arm is ready
TIP = .1034                                                       # from the hand to the point between the finger tips
DOWN = np.diag([1., -1, -1])                                      # a turn: the hand looks down


def turn_z(a):
    """a turn by the angle a, around the line that goes up"""
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.]])


class World:
    def __init__(self, things, width=640, height=480, mass=.2, friction=.7, view=46, camera=True, extra=None):
        """things: a list of names. extra: a function that adds more parts before everything is built"""
        spec = mj.MjSpec.from_file(os.path.join(DATA, "arm", "franka_emika_panda", "panda.xml"))
        spec.option.timestep = .002
        spec.option.cone = mj.mjtCone.mjCONE_ELLIPTIC              # a better model of friction
        spec.option.impratio = 10                                  # fingers don't slip slowly
        spec.option.integrator = mj.mjtIntegrator.mjINT_IMPLICITFAST
        self._light(spec, width, height)
        world = spec.worldbody
        spec.add_texture(name="wood", type=mj.mjtTexture.mjTEXTURE_2D, builtin=mj.mjtBuiltin.mjBUILTIN_FLAT, rgb1=[.72, .6, .46], rgb2=[.72, .6, .46], width=64, height=64, nchannel=3)
        spec.add_material(name="table", rgba=[.74, .62, .48, 1], specular=.1, shininess=.1)
        world.add_geom(name="table", type=mj.mjtGeom.mjGEOM_BOX, size=[.45, .6, .02], pos=[.57, 0, -.02], material="table", friction=[friction, .01, .001], condim=4)
        world.add_geom(name="floor", type=mj.mjtGeom.mjGEOM_PLANE, size=[5, 5, .1], pos=[0, 0, -.75], rgba=[.42, .45, .5, 1])
        # the camera in the hand looks along the fingers. A second camera looks at the whole scene
        spec.body("hand").add_camera(name="eye", pos=CAMERA, xyaxes=[0, -1, 0, -1, 0, 0], fovy=view)
        world.add_camera(name="room", pos=[1.45, -1.0, .85], xyaxes=[.6, .8, 0, -.42, .32, .85], fovy=42)
        self.names, self.body = list(things), []
        for k, name in enumerate(self.names):
            self._add_thing(spec, k, name, mass, friction)
        if extra:
            extra(spec)
        # our fingers push with up to 25 newtons each
        fingers = [a for a in spec.actuators if a.name == "actuator8"][0]
        fingers.gainprm[0] = 1500 * .04 / 255
        fingers.biasprm[1], fingers.biasprm[2] = -1500, -60
        fingers.forcerange = [-50, 50]

        self.m = spec.compile()
        self.d = mj.MjData(self.m)
        self.W, self.H = width, height
        self.renderer = mj.Renderer(self.m, height, width) if camera else None
        self.focal = height / 2 / np.tan(np.radians(view) / 2)     # the focal length in pixels
        self.hand = self.m.body("hand").id
        joints = [mj.mj_name2id(self.m, mj.mjtObj.mjOBJ_JOINT, f"t{k}") for k in range(len(self.names))]
        for name, j in zip(self.names, joints):                    # how hard is it to turn a thing? As hard as a full block of its size
            b, s = self.m.jnt_bodyid[j], np.maximum(np.array(SIZE[name]), .02)
            self.m.body_inertia[b] = mass / 12 * np.array([s[1]**2 + s[2]**2, s[0]**2 + s[2]**2, s[0]**2 + s[1]**2])
            self.body.append(b)
        mj.mj_setConst(self.m, self.d)
        self.q = [self.m.jnt_qposadr[j] for j in joints]           # where the place of a thing is stored
        self.v = [self.m.jnt_dofadr[j] for j in joints]
        self.scratch = mj.MjData(self.m)
        self.reset()

    def _light(self, spec, width, height):
        g, h = spec.visual.global_, spec.visual.headlight
        g.offwidth, g.offheight = max(width, 1280), max(height, 960)
        h.ambient, h.diffuse, h.specular = [.38] * 3, [.35] * 3, [0] * 3
        spec.visual.quality.shadowsize = 4096
        spec.visual.map.znear, spec.visual.map.zfar = .005, 20
        spec.worldbody.add_light(pos=[.2, -1., 2.2], dir=[.15, .45, -1], diffuse=[.45] * 3, castshadow=True)
        spec.worldbody.add_light(pos=[1.4, 1., 2.], dir=[-.4, -.4, -1], diffuse=[.25] * 3, castshadow=False)

    def _add_thing(self, spec, k, name, mass, friction):
        thing = mj.MjSpec.from_file(os.path.join(DATA, "scans", "models", name, "model.xml"))
        frame = spec.worldbody.add_frame(pos=[.5, .1 * k, .3])
        part = frame.attach_body([b for b in thing.bodies if b.name != "world"][0], f"t{k}_", "")
        for j in part.joints:
            spec.delete(j)
        part.add_freejoint(name=f"t{k}")
        geoms = [g for g in part.geoms]
        solid = [g for g in geoms if g.contype]                    # the parts that can touch something
        for g in geoms:
            g.mass = 0
        for g in solid:
            g.mass = mass / len(solid)
            g.friction, g.condim, g.group = [friction, .02, .001], 4, 3

    def reset(self):
        mj.mj_resetData(self.m, self.d)
        self.d.qpos[:7], self.d.qpos[7:9] = HOME, .04
        self.goal, self.grip = HOME.copy(), 255.                   # seven angles that we want; 255 = open, 0 = closed
        self.d.ctrl[:7], self.d.ctrl[7] = HOME, 255
        mj.mj_forward(self.m, self.d)

    def put(self, k, x, y, z, angle):
        """puts thing number k at this place"""
        q = np.zeros(4)
        mj.mju_euler2Quat(q, np.array([0, 0, angle]), "XYZ")
        self.d.qpos[self.q[k]:self.q[k] + 7] = [x, y, z, *q]
        self.d.qvel[self.v[k]:self.v[k] + 6] = 0
        mj.mj_forward(self.m, self.d)

    def step(self, seconds, every=None):
        """time goes on. every: a function that runs after every 2 milliseconds"""
        for _ in range(round(seconds / .002)):
            self.d.ctrl[:7], self.d.ctrl[7] = self.goal, self.grip
            self.d.qfrc_applied[:7] = self.d.qfrc_bias[:7]         # the arm carries its own weight
            mj.mj_step(self.m, self.d)
            if every:
                every()

    def pose(self):
        """where are the finger tips, and how is the hand turned?"""
        R = self.d.xmat[self.hand].reshape(3, 3).copy()
        return self.d.xpos[self.hand] + R[:, 2] * TIP, R

    def joints_for(self, p, R, q0, steps=60):
        """which seven angles bring the finger tips to p, with the hand turned to R? (inverse kinematics)"""
        d = self.scratch
        d.qpos[:] = self.d.qpos
        q, Jp, Jr = q0.copy(), np.zeros((3, self.m.nv)), np.zeros((3, self.m.nv))
        for _ in range(steps):
            d.qpos[:7] = q
            mj.mj_kinematics(self.m, d)
            mj.mj_comPos(self.m, d)
            Rc = d.xmat[self.hand].reshape(3, 3)
            pc = d.xpos[self.hand] + Rc[:, 2] * TIP
            E = R @ Rc.T
            far = p - pc                                           # how far away are we, and how much turned?
            turned = .5 * np.array([E[2, 1] - E[1, 2], E[0, 2] - E[2, 0], E[1, 0] - E[0, 1]])
            if np.linalg.norm(far) < 2e-4 and np.linalg.norm(turned) < 2e-3:
                break
            mj.mj_jac(self.m, d, Jp, Jr, pc, self.hand)
            J = np.concatenate([Jp, Jr])[:, :7]                    # what does every joint change?
            JJ = J @ J.T + 1e-4 * np.eye(6)
            dq = J.T @ np.linalg.solve(JJ, np.concatenate([far, turned]))
            free = np.eye(7) - J.T @ np.linalg.solve(JJ, J)        # the seventh joint is free: stay close to HOME
            dq += free @ (HOME - q) * .05
            q = np.clip(q + np.clip(dq, -.2, .2), self.m.jnt_range[:7, 0] + .02, self.m.jnt_range[:7, 1] - .02)
        return q, np.linalg.norm(far)

    def move(self, p, R, speed=.35, every=None):
        """a straight way with a soft start and a soft stop"""
        p0, R0 = self.pose()
        q, E = self.goal.copy(), R @ R0.T
        angle = np.arccos(np.clip((np.trace(E) - 1) / 2, -1, 1))
        axis = np.array([E[2, 1] - E[1, 2], E[0, 2] - E[2, 0], E[1, 0] - E[0, 1]])
        axis = axis / max(1e-9, np.linalg.norm(axis))
        T = max(.25, np.linalg.norm(p - p0) / speed * 1.5, angle / 1.6 * 1.5)
        n = max(2, int(T / .02))
        for i in range(1, n + 1):
            u = i / n
            u = u * u * (3 - 2 * u)
            M, quat = np.zeros(9), np.zeros(4)
            mj.mju_axisAngle2Quat(quat, axis, angle * u)
            mj.mju_quat2Mat(M, quat)
            q, _ = self.joints_for(p0 + (p - p0) * u, M.reshape(3, 3) @ R0, q, 8)
            self.goal = q
            self.step(.02, every)

    def look(self, camera="eye", noise=None, colour=True):
        """one picture, and the distance of every pixel in metres. noise: a real depth camera is never perfect"""
        o = mj.MjvOption()
        o.geomgroup[:] = 0
        o.geomgroup[0] = o.geomgroup[2] = 1
        self.renderer.update_scene(self.d, camera, o)
        picture = self.renderer.render().copy() if colour else None
        self.renderer.enable_depth_rendering()
        depth = self.renderer.render().copy()
        self.renderer.disable_depth_rendering()
        if noise is not None:
            depth = depth + noise.normal(0, 1, depth.shape) * .0012 * (depth / .5) ** 2
        return picture, depth

    def camera_pose(self, camera="eye"):
        """where is the camera, and how is it turned? x right, y down, z forward"""
        i = self.m.camera(camera).id
        return self.d.cam_xpos[i].copy(), self.d.cam_xmat[i].reshape(3, 3) @ np.diag([1, -1, -1.])

    def points(self, depth, pose=None):
        """depth picture -> a 3D point for every pixel, in the world of the robot"""
        c, R = pose or self.camera_pose()
        v, u = np.mgrid[0:self.H, 0:self.W]
        X = np.stack([(u + .5 - self.W / 2) * depth / self.focal, (v + .5 - self.H / 2) * depth / self.focal, depth], -1)
        return X @ R.T + c


def grab(w, p, angle, opening, lift=.2):
    """above it, down, close, up. angle: the direction in which the fingers close"""
    R, R0 = turn_z(angle + np.pi / 2) @ DOWN, w.pose()[1]
    if np.trace((turn_z(np.pi) @ R) @ R0.T) > np.trace(R @ R0.T):  # two fingers: half a turn is the same. Take the shorter way
        R = turn_z(np.pi) @ R
    w.grip = 255 * min(1, opening / .08)
    w.move(p + [0, 0, .1], R, .5)
    w.step(.1)
    w.move(p, R, .25)
    w.step(.15)
    w.grip = 0
    w.step(.45)
    w.move(p + [0, 0, lift], R, .35)
    w.step(.5)


def height(w, k=0):
    """how high is thing number k now?"""
    return w.d.xpos[w.body[k]][2]


if __name__ == "__main__":
    import cv2
    w = World(["Cole_Hardware_Mug_Classic_Blue", "Dino_4"])
    w.put(0, .55, -.12, .06, 2.)
    w.put(1, .5, .1, .06, .5)
    w.step(1.)
    w.move(np.array([.5, 0, .42]), DOWN)
    a, _ = w.look()
    b, _ = w.look("room")
    cv2.imwrite("world.png", np.hstack([a, b])[:, :, ::-1])
    print("saved world.png: what the hand sees, and the whole scene")
