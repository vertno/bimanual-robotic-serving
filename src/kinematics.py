"""Mink works on a bare robot, without access to any of the movable objects."""

import mink
import numpy as np

from rig import compile_rig, make_robot
from station import DT


class LibraryIK:
    def __init__(self, stock=False):
        m = self.m = compile_rig(make_robot(stock=stock))
        self.c = mink.Configuration(m)
        self.tasks = {
            a: mink.FrameTask(
                a + "_jaw", "site", position_cost=1.0, orientation_cost=0.45, lm_damping=0.0001
            )
            for a in ("left", "right")
        }
        self.limit = [mink.ConfigurationLimit(m)]
        self.sl = {"left": slice(0, 6), "right": slice(8, 14)}

    def calc(self, arm, q):
        self.c.data.qpos[self.sl[arm]] = q
        self.c.update()
        tf = self.c.get_transform_frame_to_world(arm + "_jaw", "site")
        return tf.translation().copy(), tf.rotation().as_matrix()

    def ik(self, arm, q, x, r):
        task = self.tasks[arm]
        task.set_target(
            mink.SE3.from_rotation_and_translation(mink.SO3.from_matrix(r), np.array(x))
        )
        s = self.sl[arm]
        self.c.data.qpos[s] = q
        self.c.update()
        for _ in range(4):
            v = mink.solve_ik(
                self.c,
                [task],
                dt=DT,
                solver="daqp",
                damping=1.0e-6,
                limits=self.limit,
                safety_break=True,
            )
            self.c.data.qpos[s] += v[s] * DT
            self.c.update()
            e = float(np.linalg.norm(task.compute_error(self.c)))
            if e < 0.00008:
                break
        return self.c.data.qpos[s].copy(), e
