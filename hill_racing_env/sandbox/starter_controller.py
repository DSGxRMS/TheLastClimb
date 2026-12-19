"""Built-in controller for live practice."""

from .controls import brake, command, forward


def control(observation, telemetry):
    speed = observation["velocity_mps"][0]
    pitch = observation["pitch_deg"][0]
    if abs(pitch) > 25:
        return command()
    if speed > 6:
        return brake()
    return forward()
