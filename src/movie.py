"""One-way presentation monitor for the live MuJoCo episode. No control inputs."""

from functools import lru_cache
from time import perf_counter, sleep

import cv2
import imageio_ffmpeg as ff
import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from controller import CORRECT_AT
from kinematics import LibraryIK
from station import DT, RECEIVER, SUPPLY, TARGET_G, VIDEO_SPEED, WEIGH

W, H = 1920, 1080
SW, SH = 1302, 600
STRIDE = 2
FPS = VIDEO_SPEED / (STRIDE * DT)
BG, PANEL, LINE = "#0a131e", "#132334", "#2c4256"
WHITE, MUTED = "#f1f7ff", "#a9bfd1"
MINT, BLUE, GOLD = "#59e2c1", "#86c9ff", "#ffc575"
PHASES = ("Pick", "Hand over", "Pour", "Return", "Weigh")


@lru_cache(None)
def font(size, style="regular"):
    # Pillow can locate installed fonts by filename on each supported platform.
    families = {
        "regular": ("segoeui.ttf", "DejaVuSans.ttf", "Arial.ttf"),
        "bold": ("segoeuib.ttf", "DejaVuSans-Bold.ttf", "Arial Bold.ttf"),
        "mono": ("consola.ttf", "DejaVuSansMono.ttf", "Courier New.ttf"),
        "heavy": ("consolab.ttf", "DejaVuSansMono-Bold.ttf", "Courier New Bold.ttf"),
    }
    for name in families[style]:
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default(size=size)


def text(d, x, y, message, size=24, color=WHITE, style="regular", anchor="lm", limit=None):
    f = font(size, style)
    while limit and f.getlength(message) > limit and size > 17:
        size -= 1
        f = font(size, style)
    d.text((x, y), message, font=f, fill=color, anchor=anchor)


def rule(d, x, y, x2, y2):
    d.line((x, y, x2, y2), fill=LINE, width=2)


def status(d, x, y, label, color):
    width = int(font(21, "bold").getlength(label)) + 54
    d.rounded_rectangle((x, y, x + width, y + 42), radius=9, fill=BG)
    d.ellipse((x + 16, y + 16, x + 26, y + 26), fill=color)
    text(d, x + 37, y + 20, label, 21, color, "bold")
    return width


def header(d, phase, order):
    # Two opposing gripper jaws.
    for sign, color in ((-1, GOLD), (1, MINT)):
        a = 57 + sign * 22
        d.line([(a - sign * 12, 26), (a, 26), (a, 58), (a - sign * 12, 58)], fill=color, width=6)
    d.rounded_rectangle((49, 34, 65, 50), radius=3, fill=WHITE)
    text(d, 98, 40, "Bimanual serving", 34, WHITE, "bold")
    for i, word in enumerate(PHASES, 1):
        x = 442 + (i - 1) * 196
        fg = MINT if i == phase else (WHITE if i < phase else MUTED)
        if i == phase:
            d.rounded_rectangle((x, 15, x + 184, 69), radius=10, fill="#163b40")
        text(d, x + 13, 42, f"{i:02}", 22, fg, "heavy")
        text(d, x + 52, 41, word, 24, fg, "bold")
        d.rectangle(
            (x, 77, x + 184, 81), fill=MINT if i == phase else "#32605f" if i < phase else LINE
        )
    text(d, 1463, 42, "Order " + order, 26, GOLD, "bold")
    rule(d, 1596, 22, 1596, 62)
    text(d, 1864, 42, "1×", 25, MINT, "bold", "mm")


def table(d):
    d.rounded_rectangle((24, 832, 1896, 1058), 14, fill=PANEL)
    for x in (186, 664, 938, 1082, 1272, 1554, 1722):
        rule(d, x, 850, x, 1040)
    rule(d, 42, 919, 1700, 919)
    rule(d, 42, 981, 1700, 981)
    for x, word in [
        (104, "Arm"),
        (425, "Joint angles  (°)"),
        (801, "Gripper position  (mm)"),
        (1010, "Finger"),
        (1177, "Pad force  (N)"),
        (1413, "Local wrist  (N)"),
        (1638, "Vertical load"),
        (1809, "Scale"),
    ]:
        text(d, x, 859, word, 23, WHITE, "bold", "mm")
    for x, msg in [
        (104, "Role"),
        (1010, "Slide · mm"),
        (1638, "Tared · N"),
        (1809, f"Goal {TARGET_G:g} g"),
    ]:
        text(d, x, 896, msg, 20, MUTED, "regular", "mm")
    for start, step, items in [
        (228, 79, ("J1", "J2", "J3", "J4", "J5", "J6")),
        (711, 90, ("X", "Y", "Z")),
        (1134, 86, ("1", "2")),
        (1323, 90, ("Fx", "Fy", "Fz")),
    ]:
        for i, v in enumerate(items):
            text(d, start + i * step, 896, v, 21, MUTED, "mono", "mm")
    for j, (name, role, col) in enumerate([("Right", "Supply", GOLD), ("Left", "Receiver", MINT)]):
        y = 951 + j * 64
        d.rounded_rectangle((42, y - 20, 47, y + 21), radius=2, fill=col)
        text(d, 62, y - 11, name, 23, col, "bold")
        text(d, 62, y + 14, role, 18, MUTED)


@lru_cache(10)
def template(phase, order):
    pic = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(pic)
    header(d, phase, order)
    d.rounded_rectangle((1342, 92, 1896, 692), 14, fill=PANEL)
    text(d, 1365, 118, "Controller RGB", 25, WHITE, "bold")
    d.rounded_rectangle((24, 708, 1896, 816), 14, fill="#162b3c")
    text(d, 49, 734, "OBSERVATION", 19, BLUE, "bold")
    text(d, 1005, 734, "CONTROL ACTION", 19, MINT, "bold")
    d.line((909, 763, 959, 763), fill=MINT, width=4)
    d.line([(946, 751), (959, 763), (946, 775)], fill=MINT, width=4)
    table(d)
    return pic


class Window:
    """Closing the window only turns off monitoring. No input is sent to the plant."""

    def __init__(self):
        import tkinter as tk

        self.root = tk.Tk()
        self.root.title("Portion Lab  |  live simulation")
        self.root.protocol("WM_DELETE_WINDOW", self.close)
        self.label = tk.Label(self.root, borderwidth=0)
        self.label.pack()
        self.width = min(
            1280,
            int(self.root.winfo_screenwidth() * 0.9),
            int(self.root.winfo_screenheight() * 1.45),
        )
        self.start = None

    def show(self, pixels, t):
        if self.root is None:
            return
        from PIL import ImageTk

        if self.start is None:
            self.start = perf_counter() - t
        delay = self.start + t - perf_counter()
        if delay > 0:
            sleep(delay)
        resized = cv2.resize(
            pixels, (self.width, round(self.width * 9 / 16)), interpolation=cv2.INTER_AREA
        )
        picture = ImageTk.PhotoImage(Image.fromarray(resized), master=self.root)
        self.label.configure(image=picture)
        self.label.image = picture
        self.root.update()

    def close(self):
        if self.root is not None:
            self.root.destroy()
            self.root = None


class Monitor:
    """Viewer uses the sensor port, a separate FK model and the controller's decision log.

    Only the external camera and explicitly marked simulation event badges use the
    environment. Reading a controller RGB frame never triggers another capture.
    """

    def __init__(self, cell, output=None, watch=False):
        self.n = 0
        self.robot = None
        self.fk = LibraryIK()
        self.writer = None
        self.window = Window() if watch else None
        self.renderer = mj.Renderer(cell.m, height=SH, width=SW)
        self.camera = mj.MjvCamera()
        self.wide = np.array([0.0, 0.0, 0.119, 1.255, 13.0, -44.0])
        self.from_view = self.to_view = self.wide
        self.start_pan = -2.0
        self.last_rgb = 0
        self.input_image = None
        self.phase = 1
        self.cues = {}
        if output is not None:
            self.writer = ff.write_frames(
                str(output),
                (W, H),
                fps=FPS,
                codec="libx264",
                macro_block_size=1,
                pix_fmt_out="yuv420p",
                quality=8,
                output_params=["-loglevel", "error", "-movflags", "+faststart"],
            )
            self.writer.send(None)

    def attach(self, robot):
        self.robot = robot

    def close(self):
        try:
            if self.writer is not None:
                self.writer.close()
        finally:
            if self.window:
                self.window.close()
            self.renderer.close()

    def view_at(self, t):
        u = max(0.0, min(1.0, (t - self.start_pan) / 1.08))
        return self.from_view + (self.to_view - self.from_view) * (u * u * (3 - 2 * u))

    def pan(self, t, xyz, distance, elevation=-42, azimuth=12):
        self.from_view = self.view_at(t)
        self.to_view = np.array([*xyz, distance, azimuth, elevation])
        self.start_pan = t

    def event(self, name):
        decision = self.robot.decisions[-1]
        self.phase = decision["phase"]
        self.cues[name] = decision
        t = decision["t"]
        if name == "approach":
            xy = self.robot.views[-1]["cup_xy"]
            self.pan(t + 0.45, [*xy, 0.105], 0.79)
        elif name == "offer":
            self.pan(t, [*self.cues["carry"]["exchange_xy"], 0.188], 0.54, -34, 6)
        elif name in ("lift", "withdraw", "return_empty", "weigh"):
            self.from_view = self.view_at(t)
            self.to_view = self.wide
            self.start_pan = t
        elif name == "tilt":
            bowl = self.robot.views[-1]["bowl_xy"]
            self.pan(t, [*bowl, 0.117], 0.71, -33, 9)
        elif name == "realign":
            self.pan(t, [*self.robot.views[-1]["bowl_xy"], 0.117], 0.68, -33, 9)
        elif name == "upright":
            self.from_view = self.view_at(t)
            self.to_view = self.wide
            self.start_pan = t
        elif name == "lower" and self.phase == 5:
            self.pan(t, [*WEIGH, 0.09], 0.68, -29, 24)

    def sensor_image(self, pic, d, cell, t):
        views = self.robot.views if self.robot else []
        if not views:
            text(d, 1619, 380, "Waiting for the first image", 25, MUTED, "regular", "mm")
            return
        v = views[-1]
        if self.last_rgb != len(views):
            self.last_rgb = len(views)
            assert len(cell.captures) == len(views)
            self.input_image = Image.fromarray(
                cv2.resize(cell.captures[-1], (488, 488), interpolation=cv2.INTER_AREA)
            )
        pic.paste(self.input_image, (1375, 146))
        age = t - v["t"]
        text(
            d,
            1873,
            118,
            f"#{len(views):02d}   {age:4.1f} s ago",
            22,
            MINT if age < 0.15 else MUTED,
            "mono",
            "rm",
        )
        key = next((k for k in ("grip_xy", "cup_xy", "bowl_xy") if k in v), None)
        if key is None or "unavailable" in v:
            text(d, 1619, 662, "No reliable visual fix", 23, GOLD, "bold", "mm")
        else:
            x, y = (round(k * 1000) for k in v[key])
            title = {"grip_xy": "Handle", "cup_xy": "Cup " + self.robot.p.order, "bowl_xy": "Bowl"}[
                key
            ]
            text(d, 1374, 661, title, 23, BLUE, "bold")
            text(d, 1864, 663, f"X {x:+4d}   Y {y:+4d} mm", 24, WHITE, "mono", "rm")

    def instruments(self, d, cell):
        # Encoder-derived positions only. The actual paired gap is not on the port.
        robot = self.robot
        port = robot.p if robot else cell
        for j, (side, col) in enumerate(((SUPPLY, GOLD), (RECEIVER, MINT))):
            y = 951 + j * 64
            q, slide, pad = port.read(side)
            xyz, rotation = self.fk.calc(side, q)
            wrist = port.wrist(side)
            for i, angle in enumerate(np.rad2deg(q)):
                text(d, 228 + 79 * i, y, str(round(angle)), 25, WHITE, "mono", "mm")
            for i, value in enumerate(xyz * 1000):
                text(d, 711 + 90 * i, y, str(round(value)), 26, WHITE, "mono", "mm")
            text(d, 1010, y, f"{1000 * slide:.1f}", 25, WHITE, "mono", "mm")
            for i, f in enumerate(pad):
                text(d, 1134 + i * 86, y, f"{f:.1f}", 26, col if f > 0.35 else MUTED, "heavy", "mm")
            for i, f in enumerate(wrist):
                text(d, 1323 + i * 90, y, f"{f + 0.0:.2f}", 23, WHITE, "mono", "mm")
            if robot and hasattr(robot, "tare"):
                load = float(rotation[2] @ wrist) - robot.tare[side]
                value = 0.0 if abs(load) < 0.005 else load
                text(d, 1638, y - 5, f"{value:.2f}", 26, col, "heavy", "mm")
                d.rounded_rectangle((1577, y + 16, 1699, y + 22), 3, fill=LINE)
                length = int(min(122, max(0, load * 100)))
                if length:
                    d.rounded_rectangle((1577, y + 16, 1577 + length, y + 22), 3, fill=col)
            else:
                text(d, 1638, y, "Tare", 22, MUTED, "regular", "mm")
        if cell.zero is None:
            text(d, 1809, 967, "Tare", 25, MUTED, "regular", "mm")
        else:
            g = 1000 * port.weight()
            label = "0.0" if abs(g) < 0.05 else f"{g:.1f}"
            text(d, 1809, 960, label, 34, WHITE, "heavy", "mm")
            state = (
                "PASS" if cell.stage == "ready" else "CHECK" if cell.stage == "check" else "grams"
            )
            text(d, 1809, 1008, state, 22, MINT if state == "PASS" else MUTED, "bold", "mm")

    def render(self, cell):
        t = cell.clock
        order = self.robot.p.order if self.robot else cell.recipe
        pic = template(self.phase, order).copy()
        d = ImageDraw.Draw(pic)
        text(d, 1808, 42, f"{t:05.2f} s", 30, WHITE, "heavy", "rm")
        view = self.view_at(t)
        self.camera.lookat[:] = view[:3]
        self.camera.distance, self.camera.azimuth, self.camera.elevation = view[3:]
        self.renderer.update_scene(cell.d, camera=self.camera, scene_option=cell.vis)
        pic.paste(Image.fromarray(self.renderer.render()), (24, 92))
        status(d, 43, 109, "MuJoCo   /   External view", WHITE)
        if cell.disturbances:
            last = cell.disturbances[-1]
            if t - last["time"] < 1.55:
                event = {
                    "receiver_blocked": "Gripper delay",
                    "bowl_push": "Bowl push",
                    "lost_frame": "Frame lost",
                    "receiver_open_fault": "Gripper failure",
                }[last["event"]]
                msg = "Sim event   /   " + event
                status(d, 1250 - int(font(21, "bold").getlength(msg)), 109, msg, GOLD)
        self.sensor_image(pic, d, cell, t)
        self.instruments(d, cell)
        cause, action = self.explain(cell)
        text(d, 49, 777, cause, 33, WHITE, "regular", limit=838)
        text(d, 1005, 777, action, 33, WHITE, "bold", limit=864)
        return pic

    def update(self, cell, stage):
        if stage is not None:
            self.event(stage)
            return
        self.n += 1
        if (self.n - 1) % STRIDE:
            return
        pixels = np.asarray(self.render(cell))
        if self.writer is not None:
            self.writer.send(np.ascontiguousarray(pixels))
        if self.window:
            self.window.show(pixels, cell.clock)

    def explain(self, cell):
        """Use controller events, estimates and the active motion goal, never future frames."""
        s = cell.stage
        if not self.robot:
            return "Both grippers are empty.", "Zero the scale and wrist sensors."
        robot = self.robot
        step = self.cues[s]
        goal = robot.records[-1][-3:] if robot.records else (0, 0, 0)
        if s == "approach" and goal[2] > 0.1:
            colors = "Pink and blue" if robot.p.order == "A" else "Violet and yellow"
            return (
                f"{colors} markers identify cup {robot.p.order}.",
                "Move the right gripper above the handle.",
            )
        if s in ("approach", "pickup"):
            return (
                "The handle is directly below the gripper.",
                "Lower the fingers and close around it.",
            )
        if s in ("lift", "carry"):
            return (
                "Both right fingertips sense firm contact.",
                "Lift the cup and move it between the arms.",
            )
        if s == "offer":
            return "The handles are 164 mm apart.", "Use the right grip to locate the left handle."
        if s in ("transfer", "hold_retry"):
            return "Left grip unconfirmed.", "Keep the right hand closed."
        if s == "share":
            return "Both hands grip the cup.", "Raise the left hand slightly."
        if s in ("unload", "release", "withdraw") and "unload" in self.cues:
            v = self.cues["unload"]["receiver_load_N"] / self.cues["transfer"]["reference_N"]
            return f"The left wrist took {v:.0%} of the load.", "Ease the right grip, then let go."
        if s in ("release", "withdraw"):
            return "The preset wait has elapsed.", "Open the right gripper."
        if s == "regrip":
            return "The receiving grip is no longer reliable.", "Tighten the right gripper again."
        if s == "regripped":
            return "The right hand has regained its grip.", "Stop with the cup held in place."
        if s in ("aim", "tilt"):
            if robot.method == "no_recheck":
                return (
                    "Initial rim position recorded.",
                    "Aim and tilt without another camera check.",
                )
            return (
                "Rim markers locate the serving bowl.",
                "Aim, tilt and watch the rim for movement.",
            )
        if s in ("pull_back", "realign", "new_view"):
            if s == "pull_back" or (s == "realign" and "pull_back" in self.cues):
                if "unavailable" in robot.views[-1]:
                    return "The rim is no longer visible.", "Tilt back and look again."
                return (
                    f"The rim moved beyond the {CORRECT_AT * 1000:g} mm limit.",
                    "Tilt back, check again and realign.",
                )
            delta = np.linalg.norm(step["correction_mm"])
            return (
                f"The camera measured {delta:.0f} mm of drift.",
                "Move the cup over the new bowl position.",
            )
        if s == "clear_view":
            return "The camera lost sight of the rim.", "Move the cup aside and check twice."
        if s == "discharge":
            if robot.method == "no_recheck":
                return "The initial bowl position is stored.", "Pour at the original target."
            if robot.method == "single_check":
                return "The initial tilt check is complete.", "Pour without further rim checks."
            if "realign" in self.cues:
                delta = np.linalg.norm(self.cues["realign"]["correction_mm"])
                return (
                    f"The rim is centered after shifting {delta:.0f} mm.",
                    "Resume pouring into the bowl.",
                )
            return (
                "Rim markers locate the serving bowl.",
                "Aim, tilt and watch the rim for movement.",
            )
        if s == "upright":
            return "The pour timer has elapsed.", "Rotate the cup upright."
        if s == "return_empty" and goal[2] > 0.12:
            return "The cup is upright and still gripped.", "Carry it to the yellow return pad."
        if s in ("lower", "return_empty"):
            if self.phase == 4:
                return "The cup is above the return pad.", "Lower it until the wrist load drops."
            return "The bowl is above the scale.", "Lower it until the wrist load drops."
        if s == "supported":
            if self.phase == 5 and goal[2] > 0.25:
                return (
                    "The gripper is clear of the scale.",
                    "Let the reading settle, then check the weight.",
                )
            obj = "bowl" if self.phase == 5 else "cup"
            return (
                f"Wrist load fell to {step['residual_N']:.2f} N.",
                f"Release the {obj} and withdraw.",
            )
        if s == "weigh":
            if np.linalg.norm(np.array(goal[:2]) - WEIGH) < 0.13:
                if goal[2] < 0.12:
                    return "The bowl is above the scale.", "Lower it until the wrist load drops."
                return "The bowl has cleared the worktop.", "Carry it to the scale."
            if goal[2] > 0.19:
                return "Both pads confirm a stable grip.", "Lift the serving bowl."
            if goal[2] < 0.10:
                return "The gripper is above the handle.", "Lower it and close on both sides."
            return (
                "The green marker locates the bowl handle.",
                "Guide the left gripper to the handle.",
            )
        if s == "mass_check":
            return (
                "The gripper is clear of the scale.",
                "Let the reading settle, then check the weight.",
            )
        if s == "ready":
            return f"Eight readings confirm {robot.grams:.1f} g.", "Approve the portion for pickup."
        if s == "check":
            return "The weight check failed.", "Withhold the portion for inspection."
        return "The workcell is ready.", "Read the order and locate the cup."
