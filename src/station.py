"""Fixed workcell dimensions. Distances are metres, time is seconds, forces are N."""

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

BASE = 0.666
STEP = 0.0015
SUBSTEPS = 10
DT = STEP * SUBSTEPS
VIDEO_SPEED = 1.0
GRIP_HEIGHT = 0.058
SL = 0.082  # ingredient cup centre to either handle
RL = 0.115  # bowl centre to the single handle
RADIUS = 0.070
RIM = 0.080
WEIGH = np.array([-0.343, 0.022])
POUR = np.array([0.146, 0.077])
BACK = np.array([-0.208, 0.092])
FOV, CAM_HEIGHT, NPIX = 43.0, 1.12, 600
K_SCALE = 650.0
TARGET_G = 120.0
TOLERANCE_G = 1.45
SUPPLY, RECEIVER = "right", "left"
REST = (0.0, 1.047, 1.047, 0.0, 0.0, 0.0)
SETTLE_TICKS = 18


class Stop(RuntimeError):
    """Controlled refusal to continue an operation that failed a check."""


@dataclass(frozen=True, slots=True)
class Port:
    """Policy boundary. No seed, scene coordinates, contact IDs or task score."""

    order: str
    read: Callable[[str], tuple]
    image: Callable[[], np.ndarray]
    weight: Callable[[], float]
    send: Callable
    step: Callable[[], None]
    notify: Callable[[str], None]
    wrist: Callable[[str], np.ndarray]
