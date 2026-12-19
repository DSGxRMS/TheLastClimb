"""Headless Gymnasium environment for the student challenge."""

import math
from dataclasses import dataclass
from pathlib import Path

import gymnasium as gym
import numpy as np
from Box2D import b2CircleShape, b2ContactListener, b2FixtureDef, b2Vec2, b2World

from ..envs.agent import Agent
from ..envs.ground import Ground
from ..envs.hill_racing import (
    CHASSIS_CATEGORY, DIRT_CATEGORY, FPS, GRASS_CATEGORY, GRAVITY, SCALE, SPAWNING_X, WHEEL_CATEGORY,
)
from . import DEFAULT_FUEL_CAPACITY
from .controls import BOOST_THROTTLE, ThrottleSpace, command
from .maps import Course, SPACING_M, Track, load_map


DT = 1 / FPS
SPAWN_X_M = SPAWNING_X / SCALE
GROUND_Y_M = 22.0
SPAWN_HEIGHT_M = 95 / SCALE
RUNOUT_M = 6.0
LOOKAHEAD_M = (2, 5, 10, 20)
SENSOR_RANGE_M = 20
SENSOR_POINTS = int(SENSOR_RANGE_M / SPACING_M)
PICKUP_HEIGHT_M = 1.0
PICKUP_RADIUS_M = 0.65
DEFAULT_FUEL_SPAWN_STAGES = ((0.30, 10.0), (0.10, 6.0), (0.03, 4.0))
DEFAULT_FUEL_SPAWN_DISTANCE_M = DEFAULT_FUEL_SPAWN_STAGES[0][1]
PICKUP_MISS_DISTANCE_M = 3.0


@dataclass(frozen=True)
class FuelPickup:
    x_m: float
    y_m: float
    id = "fuel_pickup"


def _touching_ground(body):
    return any(
        edge.contact.touching and edge.other.userData.id == "ground"
        for edge in body.contacts
    )


def _wheel_grounded(wheel):
    return _touching_ground(wheel.body) or _touching_ground(wheel.rim_body)


class _Contacts(b2ContactListener):
    def __init__(self):
        super().__init__()
        self.head_hit = False
        self.touched_pickups = set()

    def BeginContact(self, contact):
        a = contact.fixtureA.body.userData
        b = contact.fixtureB.body.userData
        if {a.id, b.id} == {"head", "ground"}:
            self.head_hit = True
        if isinstance(a, FuelPickup):
            self.touched_pickups.add(a)
        elif isinstance(b, FuelPickup):
            self.touched_pickups.add(b)


class StudentHillRacingEnv(gym.Env):
    """One physics tick per step with signed throttle, a brake, and fuel."""

    metadata = {"render_modes": [], "render_fps": FPS}
    render_mode = None

    def __init__(
        self, track: Track | Course | str | Path, *, goal_m: float | None = None,
        fuel_capacity: float = DEFAULT_FUEL_CAPACITY, fuel_rate: float = 1.0,
        uphill_factor: float = 3.0,
        fuel_spawn_distance_m: float = DEFAULT_FUEL_SPAWN_DISTANCE_M,
        max_seconds: float | None = None,
    ):
        self.track = track if isinstance(track, (Track, Course)) else load_map(track)
        self.goal_m = goal_m
        for label, value in (
            ("fuel_capacity", fuel_capacity), ("fuel_rate", fuel_rate)
        ):
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{label} must be finite and positive.")
        if not math.isfinite(uphill_factor) or uphill_factor < 0:
            raise ValueError("uphill_factor must be finite and nonnegative.")
        if not math.isfinite(fuel_spawn_distance_m) or fuel_spawn_distance_m <= 0:
            raise ValueError("fuel_spawn_distance_m must be finite and positive.")
        if max_seconds is not None and (not math.isfinite(max_seconds * FPS) or max_seconds <= 0):
            raise ValueError("max_seconds must be finite and positive.")
        self.fuel_capacity = float(fuel_capacity)
        self.fuel_rate = float(fuel_rate)
        self.uphill_factor = float(uphill_factor)
        self.fuel_spawn_distance_m = float(fuel_spawn_distance_m)
        self.fuel_spawn_stages = (
            (DEFAULT_FUEL_SPAWN_STAGES[0][0], self.fuel_spawn_distance_m),
            *DEFAULT_FUEL_SPAWN_STAGES[1:],
        )
        self.max_ticks = math.ceil(max_seconds * FPS) if max_seconds is not None else None
        self.world = None
        self.agent = None
        self._contacts = None
        self._pickup_bodies = {}
        self.action_space = gym.spaces.Tuple((
            ThrottleSpace(),
            gym.spaces.Discrete(2),
            gym.spaces.Discrete(2),
        ))
        terrain = self.track.track if isinstance(self.track, Course) else self.track
        grade_bound = 1 if terrain.enforce_grade_limits else np.inf
        preview_bound = 24 if terrain.enforce_grade_limits else np.inf
        self.observation_space = gym.spaces.Dict({
            "position_m": gym.spaces.Box(-np.inf, np.inf, (2,), np.float32),
            "velocity_mps": gym.spaces.Box(-np.inf, np.inf, (2,), np.float32),
            "acceleration_mps2": gym.spaces.Box(-np.inf, np.inf, (2,), np.float32),
            "pitch_deg": gym.spaces.Box(-180, 180, (1,), np.float32),
            "pitch_rate_dps": gym.spaces.Box(-np.inf, np.inf, (1,), np.float32),
            "wheel_speed_radps": gym.spaces.Box(-np.inf, np.inf, (2,), np.float32),
            "wheel_contact": gym.spaces.MultiBinary(2),
            "fuel_fraction": gym.spaces.Box(0, 1, (1,), np.float32),
            "terrain_grade": gym.spaces.Box(-grade_bound, grade_bound, (1,), np.float32),
            "terrain_ahead_m": gym.spaces.Box(-preview_bound, preview_bound, (len(LOOKAHEAD_M),), np.float32),
            "track_ahead_xy_m": gym.spaces.Box(-np.inf, np.inf, (SENSOR_POINTS, 2), np.float32),
            "track_ahead_valid": gym.spaces.MultiBinary(SENSOR_POINTS),
            "fuel_pickup_offset_m": gym.spaces.Box(-np.inf, np.inf, (2,), np.float32),
            "fuel_pickup_visible": gym.spaces.MultiBinary(1),
            "remaining_m": gym.spaces.Box(0, np.inf, (1,), np.float32),
        })

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        options = options or {}
        layout = options.get("track", self.track)
        if not isinstance(layout, (Track, Course)):
            layout = load_map(layout)
        goal = options.get("goal_m", self.goal_m)
        if isinstance(layout, Course):
            if goal is not None:
                raise ValueError("Set the goal in the course manifest.")
            track, goal = layout.track, layout.goal_m
        else:
            track = layout
            goal = track.length_m if goal is None else float(goal)
        if not 0 < goal <= track.length_m:
            raise ValueError(f"Goal distance must be within (0, {track.length_m:g}] m.")
        self.close()
        self.current_track = track
        self.current_goal_m = goal
        self._contacts = _Contacts()
        self.world = b2World(gravity=(0, GRAVITY), doSleep=True)
        self.world.contactListener = self._contacts
        ground = Ground(self.world)
        grass_offset = ground.grass_thickness / SCALE
        ground.ground_vectors = [b2Vec2(0, GROUND_Y_M + grass_offset)]
        ground.ground_vectors.extend(
            b2Vec2(SPAWN_X_M + x, GROUND_Y_M + grass_offset - y) for x, y in track.coordinates()
        )
        ground.ground_vectors.append(b2Vec2(
            SPAWN_X_M + track.length_m + RUNOUT_M,
            GROUND_Y_M + grass_offset - track.elevations_m[-1],
        ))
        ground.setBodies(self.world)
        self.agent = Agent(self.world, spawn_y=(GROUND_Y_M - SPAWN_HEIGHT_M) * SCALE)
        self.agent.add_to_world()
        self.fuel_pickup_count = 0
        self._consecutive_missed_pickups = 0
        self.tick = 0
        self.fuel = self.fuel_capacity
        self.best_distance = 0.0
        self.airtime_ticks = 0
        self.total_airtime_ticks = 0
        self._finished = False
        frame = self._frame((0, 0, 0), (0, 0, 0), fuel_used=0, drive_grade=0, events=["spawn"])
        frame.update(self._pickup_telemetry(frame))
        return self._observation(frame), frame

    def _update_fuel_pickup(self, distance, events):
        pickup = next(iter(self._pickup_bodies), None)
        if pickup is not None and distance > pickup.x_m + PICKUP_MISS_DISTANCE_M:
            self.world.DestroyBody(self._pickup_bodies.pop(pickup))
            self._consecutive_missed_pickups += 1
            events.append("fuel_missed")
        if self._pickup_bodies or self._consecutive_missed_pickups >= len(self.fuel_spawn_stages):
            return
        threshold, spawn_distance = self.fuel_spawn_stages[self._consecutive_missed_pickups]
        x = distance + spawn_distance
        if self.fuel > self.fuel_capacity * threshold or x >= self.current_goal_m:
            return
        pickup = FuelPickup(x, self.current_track.elevation(x) + PICKUP_HEIGHT_M)
        body = self.world.CreateStaticBody(position=(SPAWN_X_M + x, GROUND_Y_M - pickup.y_m))
        body.userData = pickup
        # The sensor matches the car and wheel filters without creating an obstacle.
        body.CreateFixture(b2FixtureDef(
            shape=b2CircleShape(radius=PICKUP_RADIUS_M), isSensor=True,
            categoryBits=DIRT_CATEGORY | GRASS_CATEGORY, maskBits=CHASSIS_CATEGORY | WHEEL_CATEGORY,
        ))
        self._pickup_bodies[pickup] = body
        events.append("fuel_spawned")

    def _pickup_telemetry(self, frame):
        x = frame["distance_m"]
        pickup = next((item for item in self._pickup_bodies if x <= item.x_m <= x + SENSOR_RANGE_M), None)
        return {
            "fuel_pickup_offset_m": [pickup.x_m - x, pickup.y_m - frame["elevation_m"]] if pickup else [0.0, 0.0],
            "fuel_pickup_visible": pickup is not None,
        }

    def _collect_fuel(self):
        touched = self._contacts.touched_pickups
        collected = sorted(touched & self._pickup_bodies.keys(), key=lambda pickup: pickup.x_m)
        touched.clear()
        if not collected:
            return [], 0.0
        added = self.fuel_capacity - self.fuel
        self.fuel = self.fuel_capacity
        self._consecutive_missed_pickups = 0
        self.fuel_pickup_count += len(collected)
        for pickup in collected:
            self.world.DestroyBody(self._pickup_bodies.pop(pickup))
        return [pickup.x_m for pickup in collected], added

    def step(self, action):
        if self.world is None or self._finished:
            raise gym.error.ResetNeeded("Reset before starting another run.")
        if np.shape(action) not in ((2,), (3,)):
            raise ValueError("Return [throttle, brake, boost] or omit boost for normal driving.")
        requested = command(*action)
        requested_throttle, requested_brake, requested_boost = requested
        car = self.agent.car
        track = self.current_track
        before = tuple(_wheel_grounded(wheel) for wheel in car.wheels)
        chassis_before = _touching_ground(car.chassis_body)
        velocity_before = tuple(car.chassis_body.linearVelocity)
        grades = [
            track.grade(wheel.body.position.x - SPAWN_X_M)
            for wheel, touching in zip(car.wheels, before) if touching
        ]
        drive_grade = sum(grades) / len(grades) if grades else 0.0
        applied_throttle = requested_throttle if not requested_brake else 0
        applied_boost = int(applied_throttle > 0 and requested_boost == 1)
        uphill_grade = max(0.0, math.copysign(1, applied_throttle) * drive_grade)
        needed = self.fuel_rate * DT * abs(applied_throttle) * (1 + self.uphill_factor * uphill_grade)
        if applied_boost:
            needed *= 3
        events = []
        if needed > self.fuel:
            applied_throttle = applied_boost = 0
            fuel_used = 0.0
            events.append("insufficient_fuel")
        else:
            fuel_used = needed
            if applied_boost:
                applied_throttle = BOOST_THROTTLE
        if self.fuel > 0 and self.fuel == fuel_used:
            events.append("fuel_empty")
        self.fuel -= fuel_used

        if requested_brake:
            car.brake()
        elif applied_throttle:
            car.set_motor_wheel_speed(-applied_throttle * car.motor_speed)
        else:
            car.motor_off()

        self.world.Step(timeStep=DT, velocityIterations=180, positionIterations=60)
        collected, fuel_added = self._collect_fuel()
        if collected:
            events.append("fuel_pickup")
        self.tick += 1
        frame = self._frame(
            requested, (applied_throttle, requested_brake, applied_boost),
            fuel_used=fuel_used, drive_grade=drive_grade, events=events,
            collected=collected, fuel_added=fuel_added,
        )
        after = (frame["rear_on_ground"], frame["front_on_ground"])
        changes = zip(
            ("rear", "front", "chassis"), (*before, chassis_before), (*after, frame["chassis_on_ground"])
        )
        for name, was_touching, touching in changes:
            if was_touching != touching:
                events.append(f"{name}_{'touchdown' if touching else 'liftoff'}")
        if any(after):
            self.airtime_ticks = 0
        else:
            self.airtime_ticks += 1
            self.total_airtime_ticks += 1
        frame["airtime_s"] = self.airtime_ticks * DT
        frame["total_airtime_s"] = self.total_airtime_ticks * DT

        distance = frame["distance_m"]
        old_best = self.best_distance
        self.best_distance = max(old_best, distance)
        reward = self.best_distance - old_best
        outcome = "running"
        if frame["head_hit"]:
            outcome = "head_contact"
        elif frame["flipped"]:
            outcome = "flipped"
        elif frame["fell"]:
            outcome = "fell"
        elif distance >= self.current_goal_m:
            outcome = "finished"
        elif self.max_ticks is not None and self.tick >= self.max_ticks:
            outcome = "timeout"
        terminated = outcome not in ("running", "timeout")
        truncated = outcome == "timeout"
        if outcome in ("head_contact", "flipped", "fell"):
            reward -= 25.0
        elif outcome == "finished":
            reward += 25.0
        self._finished = terminated or truncated
        for flag, label in (("head_hit", "head_contact"), ("flipped", "flipped"), ("fell", "fell")):
            if frame[flag]:
                events.append(label)
        if outcome in ("finished", "timeout"):
            events.append(outcome)
        if not self._finished:
            self._update_fuel_pickup(distance, events)
        frame.update(
            self._pickup_telemetry(frame),
            acceleration_x_mps2=(frame["velocity_x_mps"] - velocity_before[0]) * FPS,
            acceleration_y_mps2=(frame["velocity_y_mps"] + velocity_before[1]) * FPS,
            best_distance_m=self.best_distance, reward=reward, outcome=outcome,
            terminated=terminated, truncated=truncated, events=";".join(events),
        )
        return self._observation(frame), reward, terminated, truncated, frame

    def _frame(self, requested, applied, *, fuel_used, drive_grade, events, collected=(), fuel_added=0.0):
        car = self.agent.car
        chassis = car.chassis_body
        rear, front = car.wheels
        head = car.person.head.body
        track = self.current_track
        x = chassis.position.x - SPAWN_X_M if self.tick else 0.0
        y = GROUND_Y_M - chassis.position.y
        ground_height = track.elevation(x)
        pitch = (math.degrees(-chassis.angle) + 180) % 360 - 180
        ahead_x = [x + i * SPACING_M for i in range(1, SENSOR_POINTS + 1)]
        ahead_y = [track.elevation(point) for point in ahead_x]
        return {
            "tick": self.tick,
            "time_s": self.tick * DT,
            "distance_m": x,
            "best_distance_m": self.best_distance,
            "goal_m": self.current_goal_m,
            "elevation_m": y,
            "velocity_x_mps": chassis.linearVelocity.x,
            "velocity_y_mps": -chassis.linearVelocity.y,
            "speed_mps": chassis.linearVelocity.length,
            "acceleration_x_mps2": 0.0,
            "acceleration_y_mps2": 0.0,
            "pitch_deg": pitch,
            "unwrapped_pitch_deg": math.degrees(-chassis.angle),
            "pitch_rate_dps": math.degrees(-chassis.angularVelocity),
            "head_distance_m": head.position.x - SPAWN_X_M,
            "head_elevation_m": GROUND_Y_M - head.position.y,
            "throttle_command": requested[0],
            "brake_command": requested[1],
            "boost_command": requested[2],
            "throttle_applied": applied[0],
            "brake_applied": applied[1],
            "boost_applied": applied[2],
            "motor_enabled": bool(rear.joint.motorEnabled),
            "motor_target_radps": rear.joint.motorSpeed if rear.joint.motorEnabled else 0.0,
            "rear_wheel_speed_radps": rear.joint.speed,
            "front_wheel_speed_radps": front.joint.speed,
            "rear_wheel_distance_m": rear.body.position.x - SPAWN_X_M,
            "rear_wheel_elevation_m": GROUND_Y_M - rear.body.position.y,
            "front_wheel_distance_m": front.body.position.x - SPAWN_X_M,
            "front_wheel_elevation_m": GROUND_Y_M - front.body.position.y,
            "rear_suspension_m": rear.pris_joint.translation,
            "front_suspension_m": front.pris_joint.translation,
            "rear_motor_torque_nm": rear.joint.GetMotorTorque(FPS) if self.tick else 0.0,
            "front_motor_torque_nm": front.joint.GetMotorTorque(FPS) if self.tick else 0.0,
            "rear_on_ground": _wheel_grounded(rear),
            "front_on_ground": _wheel_grounded(front),
            "chassis_on_ground": _touching_ground(chassis),
            "head_hit": self._contacts.head_hit,
            "flipped": abs(pitch) >= 90,
            "fell": y < ground_height - 5 or x < -SPAWN_X_M or x > track.length_m + RUNOUT_M,
            "ground_elevation_m": ground_height,
            "height_above_ground_m": y - ground_height,
            "terrain_grade": track.grade(x),
            "terrain_angle_deg": math.degrees(math.atan(track.grade(x))),
            "drive_grade": drive_grade,
            "drive_angle_deg": math.degrees(math.atan(drive_grade)),
            **{
                f"terrain_ahead_{offset}m": ahead_y[int(offset / SPACING_M) - 1] - ground_height
                for offset in LOOKAHEAD_M
            },
            "track_ahead_xy_m": [[px, py] for px, py in zip(ahead_x, ahead_y)],
            "track_ahead_valid": [int(0 <= point <= track.length_m) for point in ahead_x],
            "fuel_remaining": self.fuel,
            "fuel_fraction": self.fuel / self.fuel_capacity,
            "fuel_used": fuel_used,
            "fuel_added": fuel_added,
            "fuel_pickup_count": self.fuel_pickup_count,
            "fuel_pickups_collected_x_m": list(collected),
            "airtime_s": self.airtime_ticks * DT,
            "total_airtime_s": self.total_airtime_ticks * DT,
            "reward": 0.0,
            "terminated": False,
            "truncated": False,
            "outcome": "running",
            "events": ";".join(events),
        }

    def _observation(self, frame):
        return {
            "position_m": np.array([frame["distance_m"], frame["elevation_m"]], dtype=np.float32),
            "velocity_mps": np.array([frame["velocity_x_mps"], frame["velocity_y_mps"]], dtype=np.float32),
            "acceleration_mps2": np.array(
                [frame["acceleration_x_mps2"], frame["acceleration_y_mps2"]], dtype=np.float32
            ),
            "pitch_deg": np.array([frame["pitch_deg"]], dtype=np.float32),
            "pitch_rate_dps": np.array([frame["pitch_rate_dps"]], dtype=np.float32),
            "wheel_speed_radps": np.array(
                [frame["rear_wheel_speed_radps"], frame["front_wheel_speed_radps"]], dtype=np.float32
            ),
            "wheel_contact": np.array([frame["rear_on_ground"], frame["front_on_ground"]], dtype=np.int8),
            "fuel_fraction": np.array([frame["fuel_fraction"]], dtype=np.float32),
            "terrain_grade": np.array([frame["terrain_grade"]], dtype=np.float32),
            "terrain_ahead_m": np.array([frame[f"terrain_ahead_{offset}m"] for offset in LOOKAHEAD_M],
                                        dtype=np.float32),
            "track_ahead_xy_m": np.array(frame["track_ahead_xy_m"], dtype=np.float32),
            "track_ahead_valid": np.array(frame["track_ahead_valid"], dtype=np.int8),
            "fuel_pickup_offset_m": np.array(frame["fuel_pickup_offset_m"], dtype=np.float32),
            "fuel_pickup_visible": np.array([frame["fuel_pickup_visible"]], dtype=np.int8),
            "remaining_m": np.array([max(0.0, frame["goal_m"] - frame["distance_m"])], dtype=np.float32),
        }

    def close(self):
        if self.world is not None:
            self.world.contactListener = None
            for body in self.world.bodies:
                self.world.DestroyBody(body)
        self.agent = None
        self.world = None
        self._contacts = None
        self._pickup_bodies.clear()

    @property
    def remaining_fuel_pickups(self):
        return tuple(self._pickup_bodies)
