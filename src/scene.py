"""Task objects use free joints. Only paired fingers inside each YAM are constrained."""

import xml.etree.ElementTree as ET

import numpy as np

from rig import compile_rig, make_robot, nums
from station import (
    BACK,
    BASE,
    CAM_HEIGHT,
    FOV,
    GRIP_HEIGHT,
    K_SCALE,
    POUR,
    RADIUS,
    RIM,
    RL,
    SL,
    WEIGH,
)


def geom(b, p, s, color, mass=0, tag="box", rot=0, **attr):
    return ET.SubElement(
        b,
        "geom",
        type=tag,
        pos=nums(p),
        size=nums(s),
        rgba=color + " 1",
        mass=str(mass),
        euler=nums([0, 0, rot]),
        **attr,
    )


def dot(b, p, c):
    geom(b, p, [0.008, 0.0005], c, 0, "cylinder", contype="0", conaffinity="0", group="2")


def setup(stock=False):
    tree = make_robot(stock=stock)
    w = tree.find("worldbody")
    ET.SubElement(w, "camera", name="rgb", pos=nums([0, 0, CAM_HEIGHT]), fovy=str(FOV))
    ET.SubElement(
        w,
        "light",
        pos="0 0 1.3",
        dir="0 0 -1",
        directional="true",
        diffuse=".12 .12 .12",
        specular=".02 .02 .02",
    )
    geom(
        w, [0, 0, -0.03], [0.51, 0.60, 0.03], ".66 .73 .79", friction=".44 .005 .0005", name="table"
    )
    for side in (-1, 1):
        geom(w, [0, side * BASE, -0.055], [0.118, 0.116, 0.055], ".24 .28 .33")
    for name, pos, col in [("fill", POUR, ".68 .83 .91"), ("backup", BACK, ".91 .81 .53")]:
        geom(
            w,
            [*pos, 0.0001],
            [0.053 if name == "backup" else 0.074, 0.0001],
            col,
            0,
            "cylinder",
            name=name,
            contype="0",
            conaffinity="0",
        )
    # A vertical load cell on a separate raised platform. Plate mass 60 g.
    b = ET.SubElement(w, "body", name="scale", pos=nums([*WEIGH, 0.011]))
    ET.SubElement(
        b, "joint", name="load", type="slide", axis="0 0 1", stiffness=str(K_SCALE), damping="18"
    )
    geom(b, [0, 0, 0], [0.079, 0.007], ".25 .31 .43", 0.06, "cylinder", name="scale_top")
    ET.SubElement(tree.find("sensor"), "jointpos", name="weight", joint="load")
    for name, src in [("dose", True), ("bowl", False)]:
        b = ET.SubElement(
            w, "body", name=name, pos=nums([-0.17, -0.12, 0.002] if src else [*POUR, 0.001])
        )
        ET.SubElement(b, "freejoint", name=name)
        c = ".95 .50 .055" if src else ".025 .52 .43"
        rad = 0.043 if src else RADIUS
        geom(
            b,
            [0, 0, 0.003],
            [rad, rad, 0.003] if src else [rad, 0.003],
            c,
            0.020 if src else 0.033,
            "box" if src else "cylinder",
            friction=".46 .003 .0005",
        )
        n = 4 if src else 16
        for i in range(n):
            a = 2 * np.pi * i / n
            geom(
                b,
                [rad * np.cos(a), rad * np.sin(a), RIM / 2 + 0.002],
                [0.0025, rad * np.tan(np.pi / n) + 0.001, RIM / 2 - 0.002],
                c,
                (0.028 if src else 0.042) / n,
                rot=a,
                friction=".38 .003 .0004",
            )
        for sign in [1, -1] if src else [1]:
            arm = SL if src else RL
            a = rad - 0.001
            end = arm + 0.021
            geom(
                b,
                [0, sign * (end + a) / 2, GRIP_HEIGHT],
                [0.023, (end - a) / 2, 0.016],
                c,
                0.012 if src else 0.015,
                condim="4",
                friction="1.1 .008 .001",
                solref=".006 1",
                name=name + str(sign),
            )
            if src:
                dot(
                    b,
                    [0, sign * arm, GRIP_HEIGHT + 0.0166],
                    "1 .005 .75" if sign == 1 else ".035 .14 1",
                )
            else:
                dot(b, [0, arm, GRIP_HEIGHT + 0.0166], ".065 1 .055")
        if not src:
            for i in (0, 4, 8, 12):
                a = i * np.pi / 8
                dot(b, [rad * np.cos(a), rad * np.sin(a), RIM + 0.0006], ".04 .91 1")
    for i in range(10):
        b = ET.SubElement(w, "body", name="piece" + str(i), pos=nums([0, 0, 1 + i * 0.024]))
        ET.SubElement(b, "freejoint", name="piece" + str(i))
        geom(
            b,
            [0, 0, 0],
            [0.009],
            ".90 .13 .025" if i % 2 == 0 else ".55 .085 .045",
            0.003,
            "sphere",
            friction=".32 .003 .0001",
            solref=".006 1",
            condim="4",
        )
    from copy import deepcopy

    extra = deepcopy(w.find("body[@name='dose']"))
    extra.set("name", "extra")
    extra.find("freejoint").set("name", "extra")
    for g in extra.findall("geom"):
        if g.get("name"):
            g.set("name", g.get("name").replace("dose", "extra"))
        if g.get("contype") == "0":
            g.set("rgba", (".51 .005 1 1" if float(g.get("pos").split()[1]) > 0 else "1 1 .015 1"))
        else:
            g.set("rgba", ".75 .32 .22 1")
    w.append(extra)
    for i in range(10):
        b = ET.SubElement(w, "body", name="nut" + str(i), pos=nums([0, 0, 1.35 + i * 0.024]))
        ET.SubElement(b, "freejoint", name="nut" + str(i))
        geom(
            b,
            [0, 0, 0],
            [0.009],
            ".60 .29 .055" if i % 2 == 0 else ".94 .78 .47",
            0.003,
            "sphere",
            friction=".32 .003 .0001",
            solref=".006 1",
            condim="4",
        )
    return compile_rig(tree)
