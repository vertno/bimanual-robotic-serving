"""Online acceleration-limited single-slide drive for the two mirrored fingers."""

from math import ceil, pi, sqrt

from station import STEP

# Linear 4310 SDK transmission. The XML actuates one finger, half the full aperture.
APERTURE_PER_RAD = 0.096 / 6.57
RATED_APERTURE_SPEED = APERTURE_PER_RAD * (120 * 2 * pi / 60)
SLIDE_SPEED = 0.075  # 150 mm/s aperture, below the 24 V nominal-speed estimate.
SLIDE_ACCEL = 0.60  # Engineering choice, 125 ms to reach free travel speed.
STALL_SPEED = APERTURE_PER_RAD * 0.3 / 2
GRIP_KP = 1150.0  # N/m on the driven slide. The two pads share its effort.
EFFORT_LIMIT = 24.0  # N of actuator effort, not a hard limit on contact impulses.
OPEN = 0.043
HOLD = 0.004


class Slide:
    """Trapezoidal reference with braking distance recomputed on a goal change."""

    def __init__(self):
        self.position = self.goal = OPEN
        self.velocity = 0.0

    def step(self):
        distance = self.goal - self.position
        if not distance and not self.velocity:
            return self.position
        dv = SLIDE_ACCEL * STEP
        # In n discrete steps the braking distance is dt*(n*v - dv*n*(n-1)/2).
        # Invert that sum so a fractional final step does not overshoot the goal.
        steps = max(1, ceil((sqrt(1 + 8 * abs(distance) / (dv * STEP)) - 1) / 2))
        braking = abs(distance) / (steps * STEP) + (steps - 1) * dv / 2
        target = min(SLIDE_SPEED, braking) * (1 if distance > 0 else -1)
        self.velocity += max(-dv, min(dv, target - self.velocity))
        self.position += self.velocity * STEP
        if abs(self.position - self.goal) < 1e-12:
            self.position = self.goal
        return self.position
