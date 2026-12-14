"""Two 6-axis YAM arms from ABC Sim. Build with the public empty robot and mesh files."""

import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation as R

from fetch_models import MODELS
from gripper import EFFORT_LIMIT, GRIP_KP
from station import BASE, STEP


def nums(s):
    return " ".join(f"{v:.9g}" for v in s)


def make_robot(stock=False):
    xml = MODELS / "yam_bimanual_empty.xml"
    if not xml.is_file():
        raise FileNotFoundError("Missing YAM model. Run python src/fetch_models.py first.")
    tree = ET.parse(xml).getroot()
    compiler = tree.find("compiler")
    compiler.set("meshdir", (MODELS / compiler.get("meshdir")).as_posix())
    opt = tree.find("option")
    opt.attrib.update(timestep=str(STEP), cone="elliptic", impratio="5", iterations="30")
    tree.remove(tree.find("keyframe"))
    world = tree.find("worldbody")
    for obj in list(world):
        if obj.get("name") not in ["left_arm", "right_arm"]:
            world.remove(obj)
    tree.find("visual/quality").attrib.update(offsamples="1", shadowsize="1024")
    tree.find("visual/headlight").attrib.update(ambient="0.65 0.65 0.65", diffuse="0.22 0.22 0.22")
    sensors = ET.SubElement(tree, "sensor")
    for arm, sign in [("left", 1), ("right", -1)]:
        body = world.find(f"body[@name='{arm}_arm']")
        body.attrib.update(pos=nums([0, sign * BASE, 0]), quat=nums([1, 0, 0, -sign]))
        tool = body.find(f".//body[@name='{arm}_link_6']")
        ET.SubElement(
            tool,
            "site",
            name=arm + "_jaw",
            pos="0 -.044 .1305",
            quat="1 0 0 -1",
            size=".002",
            group="4",
        )
        for finger in ("lf", "rf"):
            b = body.find(f".//body[@name='{arm}_{finger}_down']")
            # Touch sites measure both finger pads, without an object identifier.
            sn = arm + "_" + finger + "_pressure"
            ET.SubElement(
                b, "site", name=sn, type="box", size=".092 .092 .092", group="4", rgba="0 0 0 0"
            )
            ET.SubElement(sensors, "touch", name=sn, site=sn)
        if stock:
            continue
        for j, (p, v) in enumerate(
            zip([520, 560, 460, 120, 90, 50], [34, 32, 24, 3.7, 2.9, 1.3], strict=True), 1
        ):
            a = tree.find(f"actuator/position[@name='{arm}_joint{j}']")
            a.attrib.update(kp=str(p), kv=str(v))
        tree.find(f"actuator/position[@name='{arm}_gripper']").attrib.update(
            kp=str(GRIP_KP), kv="23", forcerange=nums([-EFFORT_LIMIT, EFFORT_LIMIT])
        )
    # Wrist transducers see forces between link 6 and its parent in the jaw frame.
    # Keep all four original pad channels first.
    for arm in ("left", "right"):
        ET.SubElement(sensors, "force", name=arm + "_wrist", site=arm + "_jaw")
    return tree


def compile_rig(tree):
    return mj.MjModel.from_xml_string(ET.tostring(tree, encoding="unicode"))


def facing(arm):
    return R.from_euler("z", -np.pi / 2 if arm == "left" else np.pi / 2).as_matrix() @ np.array(
        [[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]]
    )


def orient(arm, yaw=0, tilt=0):
    return R.from_euler("z", yaw).as_matrix() @ facing(arm) @ R.from_euler("z", tilt).as_matrix()
