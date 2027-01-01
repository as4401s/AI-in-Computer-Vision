"""How hard do I have to hold? A glass that gets heavier while the robot holds it, and fingers that can feel.

    python hold.py
"""
import numpy as np
from robot_world import World, DOWN, mj

RADIUS, HALF = .034, .055                                          # a glass: 6.8 cm wide, 11 cm high
FRICTION = .5


def glass(mass):
    def add(spec):
        b = spec.worldbody.add_body(name="glass", pos=[.5, 0, HALF])
        b.add_freejoint(name="glass")
        b.add_geom(name="glass", type=mj.mjtGeom.mjGEOM_CYLINDER, size=[RADIUS, HALF, 0], mass=mass, rgba=[.7, .85, 1, .6], condim=4)
    return add


def skin(w, glass_):
    """what one finger feels, in newtons: the push from the side, and the pull along the skin"""
    fingers = [w.m.body("left_finger").id, w.m.body("right_finger").id]
    push = pull = 0
    f = np.zeros(6)
    for i in range(w.d.ncon):
        c = w.d.contact[i]
        bodies = [w.m.geom_bodyid[c.geom1], w.m.geom_bodyid[c.geom2]]
        if glass_ in bodies and (fingers[0] in bodies or fingers[1] in bodies):
            mj.mj_contactForce(w.m, w.d, i, f)
            push += f[0]
            pull += np.hypot(f[1], f[2])
    return push / 2, pull / 2


def lift(mass, force, feel=False, pour=None):
    """force: newtons for each finger. feel: if the pull comes close to the limit, hold a little harder.
    pour: the glass gets heavier, up to this mass, while the robot holds it"""
    w = World([], mass=mass, friction=FRICTION, camera=False, extra=glass(mass))
    g = w.m.body("glass").id
    for k in range(w.m.ngeom):
        w.m.geom_friction[k] = [FRICTION, .005, .0001]
    w.reset()
    w.step(.3)
    z0, start, now = w.d.xpos[g][2], np.array([.5, 0, .065]), [force]
    w.move(start + [0, 0, .12], DOWN, .6)
    w.move(start, DOWN, .3)

    def hold(newtons):
        w.m.actuator_forcerange[7] = [-2 * newtons, 2 * newtons]

    def every():
        push, pull = skin(w, g)
        if feel and push > .02 and pull > .78 * FRICTION * push:   # it will slip soon
            now[0] = min(25, now[0] + .008)
            hold(now[0])

    hold(force)
    w.grip = 0
    w.step(.5)
    for i in range(1, 76):                                         # up, slowly
        u = i / 75
        u = u * u * (3 - 2 * u)
        w.goal, _ = w.joints_for(start + [0, 0, .18 * u], DOWN, w.goal, 8)
        w.step(.02, every)
    for i in range(150 if pour else 0):
        w.m.body_mass[g] = mass + (pour - mass) * (i + 1) / 150
        w.step(.02, every)
        if w.d.xpos[g][2] - z0 < .15:
            return False, now[0], w.m.body_mass[g]                 # it's gone
    w.step(1., every)
    return bool(w.d.xpos[g][2] - z0 > .15), now[0], None


if __name__ == "__main__":
    need = .2 * 9.81 / 2 / FRICTION
    print(f"The rule: 0.2 kg x 9.81 / 2 fingers / friction {FRICTION} = {need:.1f} newtons for each finger\n")
    for f in (1.5, 2.0, 2.3, 3.0):
        print(f"0.2 kg, {f} newtons:", "it stays" if lift(.2, f)[0] else "it slips")
    ok, _, at = lift(.2, 3., pour=.6)
    print(f"\nNow we pour water into it, from 0.2 to 0.6 kg.\nalways 3 newtons:    ", "it stays" if ok else f"it slips at {at:.2f} kg")
    ok, f, _ = lift(.2, 3., feel=True, pour=.6)
    print("fingers that can feel:", "it stays" if ok else "it slips", f"with {f:.1f} newtons")
