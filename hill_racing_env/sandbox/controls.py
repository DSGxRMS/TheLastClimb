"""Discrete commands shared by the sandbox and student controllers."""

import numpy as np
from gymnasium.spaces import Space

DRIVE_THROTTLE = 0.3
BOOST_THROTTLE = 0.8
THROTTLE_VALUES = (-DRIVE_THROTTLE, 0.0, DRIVE_THROTTLE)
_THROTTLE_INPUTS = {
    representation: value
    for value in THROTTLE_VALUES
    for representation in (value, float(np.float32(value)))
}


class ThrottleSpace(Space):
    """A finite set of scalar throttle commands."""

    def __init__(self):
        super().__init__(shape=(), dtype=np.float64)

    def sample(self, mask=None):
        return float(self.np_random.choice(THROTTLE_VALUES))

    def contains(self, value):
        scalar = np.asarray(value)
        return (scalar.shape == () and scalar.dtype.kind in "biuf"
                and float(scalar) in _THROTTLE_INPUTS)


def command(throttle: float = 0.0, brake: int = 0, boost: int = 0) -> tuple[float, int, int]:
    """Build a (throttle, brake, boost) command."""
    action = np.asarray((throttle, brake, boost))
    if (action.shape != (3,) or action.dtype.kind not in "biuf"
            or float(action[0]) not in _THROTTLE_INPUTS or action[1] not in (0, 1)
            or action[2] not in (0, 1)):
        raise ValueError("Throttle must be -0.3, 0, or 0.3. Brake and boost must be 0 or 1.")
    return _THROTTLE_INPUTS[float(action[0])], int(action[1]), int(action[2])


def forward(*, boost: bool = False) -> tuple[float, int, int]:
    return command(throttle=DRIVE_THROTTLE, boost=boost)


def reverse() -> tuple[float, int, int]:
    return command(throttle=-DRIVE_THROTTLE)


def brake() -> tuple[float, int, int]:
    return command(brake=1)
