"""Starter controller. Replace control() with your controller or call a trained model."""

from hill_racing_env.sandbox.starter_controller import control as starter_control


def control(observation, telemetry):
    return starter_control(observation, telemetry)
