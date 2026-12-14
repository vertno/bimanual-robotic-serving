"""Metric poses from small colour fiducials and a calibrated vertical RGB camera.

The fixed camera is perpendicular to the table. Marker heights are known from
the fixture. There is no simulator, random seed or object state in this module.
"""

from itertools import combinations, product

import cv2
import numpy as np

from station import CAM_HEIGHT, FOV, GRIP_HEIGHT, RADIUS, RIM, RL, SL, Stop


class VisionError(Stop):
    pass


# OpenCV uint8 hue is in [0,179]. Saturation and brightness reject grey or dark pixels.
HUES = {
    "magenta": (149, 164),
    "blue": (111, 123),
    "violet": (127, 143),
    "yellow": (26, 34),
    "rim": (89, 99),
    "green": (52, 65),
}
CUP_TAGS = {"A": ("magenta", "blue"), "B": ("violet", "yellow")}
HANDLE_TOP = GRIP_HEIGHT + 0.0171
RIM_TOP = RIM + 0.0011


def to_table(pixels, height, shape):
    rows, cols = shape[:2]
    metres_per_pixel = 2 * (CAM_HEIGHT - height) * np.tan(np.deg2rad(FOV / 2)) / rows
    return (np.array(pixels) + 0.5 - [cols / 2, rows / 2]) * [1.0, -1.0] * metres_per_pixel


def choose(candidates, description):
    if len(candidates) != 1:
        raise VisionError(f"{description}: {len(candidates)} credible matches")
    return candidates[0]


class Frame:
    def __init__(self, rgb):
        self.hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
        self.marks = {}

    def points(self, colour, height):
        low, high = HUES[colour]
        mask = cv2.inRange(self.hsv, (low, 160, 74), (high, 255, 255))
        _, _, stats, centroids = cv2.connectedComponentsWithStats(mask, connectivity=8)
        # A fully visible 16 mm marker is about 100 pixels in this camera.
        hits = [
            (uv, int(s[cv2.CC_STAT_AREA]))
            for uv, s in zip(centroids[1:], stats[1:], strict=True)
            if 26 <= s[cv2.CC_STAT_AREA] <= 175
        ]
        self.marks[colour] = [{"uv": uv.round(2).tolist(), "area": size} for uv, size in hits]
        return [to_table(uv, height, self.hsv.shape) for uv, _ in hits]

    def source(self, ingredient):
        first, second = CUP_TAGS[ingredient]
        pairs = [
            (a, b)
            for a, b in product(self.points(first, HANDLE_TOP), self.points(second, HANDLE_TOP))
            if abs(np.linalg.norm(a - b) - 2 * SL) < 0.006
        ]
        a, b = choose(pairs, "ingredient handles")
        return (a + b) / 2, float(np.arctan2(b[0] - a[0], a[1] - b[1]))

    def bowl(self):
        dots = self.points("rim", RIM_TOP)
        # One diametrically opposite pair suffices when the other pair is occluded.
        centres = np.array(
            [
                (a + b) / 2
                for a, b in combinations(dots, 2)
                if abs(np.linalg.norm(b - a) - 2 * RADIUS) < 0.004
            ]
        )
        if not centres.size:
            raise VisionError("no opposite rim marks")
        avg = centres.mean(axis=0)
        if np.max(np.linalg.norm(centres - avg, axis=1)) > 0.004:
            raise VisionError("inconsistent rim centres")
        return avg

    def bowl_handle(self, centre):
        candidates = [
            p
            for p in self.points("green", HANDLE_TOP)
            if abs(np.linalg.norm(p - centre) - RL) < 0.008
        ]
        grip = choose(candidates, "bowl handle")
        delta = grip - centre
        return grip, float(np.arctan2(-delta[0], delta[1]))
