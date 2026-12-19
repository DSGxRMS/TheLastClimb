# PS 2 — Autonomous Hill Climb Racing: Technical Specification

Hill Climb Lab · Student controls challenge

## Overview

Build an autonomous controller that drives a simulated car to a required horizontal distance without flipping, hitting the driver's head, or falling. The car has a limited fuel supply, and applying throttle uphill uses more fuel than applying the same throttle on level ground.

The challenge has two stages.

1. **Map generation and data collection.** Write a seeded algorithm that generates valid tracks. Run driving policies on those tracks and record trajectories to build your own dataset.
2. **Learning and control.** Train a deep-learning component and use it in a controller that selects throttle and brake commands during a run. You may combine the learned component with feedback control or safety rules.

The submitted controller will be evaluated on held-out tracks. A run succeeds when the chassis reaches the required distance while the car is still upright and alive.

## Track and coordinate conventions

Each map is a side-view track represented by a sequence of ground elevations. The car starts at horizontal distance 0 m. The simulator advances one physics tick every 1/60 of a simulated second.

| Quantity | Convention |
| --- | --- |
| Horizontal position | Metres from spawn, with positive values forward |
| Elevation | Metres relative to the ground at spawn, with positive values upward |
| Velocity | Horizontal and upward components in metres per second |
| Pitch | Chassis angle in degrees, with nose-up positive, in the interval [−180°, 180°) |
| Grade | Elevation change divided by horizontal distance. Positive when the track rises in the forward direction. |
| Goal | Required horizontal distance from spawn. Defaults to the track's full length. |

The simulator accepts a CSV with columns `x_m,y_m` or a UTF-8 JSON track file with three fields. The first coordinate is at spawn, and each subsequent row advances by 0.5 m through the end of the course. A 100 m track contains 201 coordinate rows.

| Field | Format |
| --- | --- |
| `name` | A nonempty string of up to 80 characters |
| `spacing_m` | Exactly `0.5` |
| `elevations_m` | An array of ground elevations in metres, beginning at spawn |

In JSON, sample `i` is at horizontal distance `0.5 × i`. The simulator joins consecutive samples with straight segments and adds a short, flat runout.

## Controller inputs

The simulator calls the controller once per tick with the current observation and a telemetry dictionary. The first call receives the spawn state.

| Observation field | Contents |
| --- | --- |
| `position_m`, `velocity_mps`, `acceleration_mps2` | Chassis position, velocity, and acceleration in horizontal and upward coordinates |
| `pitch_deg`, `pitch_rate_dps` | Chassis pitch and pitch rate in degrees and degrees per second |
| `wheel_speed_radps`, `wheel_contact` | Wheel joint speeds and ground contact flags, rear wheel first |
| `fuel_fraction` | Fraction of the starting fuel remaining |
| `terrain_grade` | Signed grade directly below the chassis |
| `terrain_ahead_m` | Ground elevation changes at 2, 5, 10, and 20 m ahead, relative to the ground below the chassis |
| `track_ahead_xy_m`, `track_ahead_valid` | 40 x/y points at half-metre intervals up to 20 m ahead, and a mask indicating which points are within the course |
| `fuel_pickup_visible`, `fuel_pickup_offset_m` | Visibility flag and chassis-relative x/y offset for the nearest available fuel can within 20 m ahead |
| `remaining_m` | Horizontal distance left to the goal |

The simulator refreshes the sensor points every tick as the car moves. The points use the same coordinates as the track. The telemetry passed to controllers includes fuel used, applied controls, contact events, and elapsed simulation time.

## Movement rules

Return one action per tick in the form `[throttle, brake, boost]`. The simulator applies it for the next physics tick. You can omit the last value for normal driving.

The live sandbox offers **Keyboard** and **Python controller** modes. Use the keyboard to collect manual driving examples or test a track. In Python controller mode, your submitted algorithm reads the live sensor frame and supplies the next action. You can change modes in the window during a practice run.

| Control | Range | Effect |
| --- | --- | --- |
| Throttle | −0.3, 0, 0.3 | Reverse, neutral, or forward |
| Brake | 0, 1 | Targets zero wheel speed and takes priority over throttle and boost |
| Boost | 0, 1 | With forward throttle and the brake released, applies 0.8 throttle and triples the normal fuel demand. In keyboard mode, hold Shift while driving forward |

Use the [control helpers](hill_racing_env/sandbox/controls.py) to build actions with `forward()`, `forward(boost=True)`, `reverse()`, `brake()`, or `command(throttle, brake, boost)`. Use `command()` for neutral.

| Run outcome | Condition |
| --- | --- |
| `finished` | The chassis reaches the goal without a crash on that tick |
| `flipped` | The absolute chassis pitch reaches at least 90° |
| `head_contact` | The driver's head hits the ground |
| `fell` | The chassis leaves the supported track bounds or drops more than 5 m below the local ground surface |
| `timeout` | The configured simulated time limit expires before the car finishes or crashes |

## Fuel model

Fuel demand depends on the drive command and the grade in the direction of drive. The simulator samples the grade under the wheels touching the ground and averages the grades when both wheels touch. Airborne throttle uses the level-ground rate.

```text
uphill_grade = max(0, sign(throttle) × contact_grade)
fuel_demand_per_tick = (1 / 60) × fuel_rate × abs(throttle) × (1 + uphill_factor × uphill_grade)
multiply fuel_demand_per_tick by 3 when forward boost is active
```

The default base fuel coefficient is 1 fuel unit per second per unit of commanded throttle. The default uphill factor is 3.

| Example at default settings | Fuel demand per simulated second |
| --- | --- |
| Normal forward throttle on flat ground | 0.3 units |
| Normal forward throttle on a 20% uphill grade | 0.48 units |
| Boosted forward throttle on a 20% uphill grade | 1.44 units |
| Neutral or braking | 0 units |

When the tank holds less than the requested drive would use, the drive motor stays off for the tick and the remaining fuel stays available. Braking remains available.

The first can spawns 10 m ahead by default at 30% fuel or less. After consecutive misses, the next chances are 6 m ahead at 10% and 4 m ahead at 3%. A can must spawn before the goal, with only one can active at a time. Passing more than 3 m beyond a can counts as a miss. The third consecutive miss ends pickups for the run. Chassis or wheel contact refills the tank and resets the sequence.

## Dataset

Generate tracks with varied hill grades, lengths, and spacing between climbs. Record runs from your data-collection policies and keep entire tracks in one split. Use separate tracks for training and validation.

| File | Contents |
| --- | --- |
| `maps/<track>.json` or `<track>.csv` | Track elevations in the generator format or explicit x/y coordinates |

Use the Gymnasium environment `hill_racing_env/StudentHillRacing-v0` to collect observations, actions, and outcomes in your training code. For imitation learning, pair each state with the action chosen before stepping the environment. The [Student Sandbox Manual](docs/STUDENT_SANDBOX_MANUAL.md#controller-inputs-and-actions) describes controller inputs and actions.

## Submission format

Package the controller as `controller.zip` with `controller.py` at the archive root. Include the weights and supporting code the controller needs at runtime. Keep the map generator and reproducibility notes for the project handoff. The [Student Submission Guide](docs/STUDENT_SUBMISSION_GUIDE.md#2-create-controllerzip) has ZIP commands for Windows, macOS, and Linux.

| Item | Requirement |
| --- | --- |
| `controller.py` | Define `control(observation, telemetry)`, or define `make_controller(seed)` and return a callable with the same two arguments. The controller returns one action on each request. |
| Map generator | Include the source and the command or seeds needed to reproduce your training maps. |
| Model and supporting files | Include the trained weights and any preprocessing or code required to run the controller. |
| `README.md` | Give the reproduction commands and explain the controller, dataset, and training approach. |

The following commands generate a practice track, validate it, and test your submission.

```sh
uv run python examples/generate_track.py
uv run hill-climb-lab validate-map maps/example.json
uv run hill-climb-lab play --map maps/example.json --controller controller.py --mode controller --goal 80
```

## Evaluation

The evaluator runs each submitted controller on the same held-out courses with fixed goals, fuel settings, and episode limits. Each leaderboard split reports the mean of its course scores. The evaluator uses a fixed positive reference time `t_ref` and reference fuel use `U_ref` for each course.

```text
P = clamp(best_distance_m / goal_m, 0, 1)
U = sum of fuel_used across all physics ticks

If the simulator reports finished:
    score = 1500 + 100 × t_ref / (t_ref + t) + 100 × U_ref / (U_ref + U)
    where t is the simulated finish time in seconds

Otherwise:
    score = 500 × P
```

Fuel burned before and after a refill counts toward `U`. Runs that crash or time out earn progress points. The same controller runs on two separate groups of held-out courses. The public average is visible during the event and the private average determines final Kaggle standings. Follow the [Student Submission Guide](docs/STUDENT_SUBMISSION_GUIDE.md) to send the controller to the evaluator and upload the resulting CSV to Kaggle.

## Map generation and tunable parameters

For a custom course submission, upload one JSON file with the terrain and the spawn and goal positions. The [map submission guide](docs/STUDENT_SANDBOX_MANUAL.md#3-maps-and-custom-courses) defines the format and geometry checks. The evaluator's simulator places fuel cans during each run.

Write a generator that takes a seed and produces an elevation profile. Sample the profile with `sample_track(name, length_m, elevation_at)` and save it with `track.save(path)`. The [example generator](examples/generate_track.py) shows how to turn seeded parameters into a smooth profile. Use `hill-climb-lab validate-map` to check these constraints.

| Map constraint | Value |
| --- | --- |
| Track length | 20–1,000 m inclusive, in 0.5 m increments |
| Starting area | Zero elevation at every sample from 0 through 10 m inclusive |
| Elevation | Finite values |
| Maximum absolute segment grade | 0.65, approximately 33° |
| Maximum absolute change in grade between segments | 0.25, including the transition to the flat runout |

Playtest representative maps under the intended fuel and time budgets. A valid elevation profile can still be difficult to drive. Generate held-out tracks with new seeds and reserve some hill patterns or combinations for evaluation.

| Parameter | Practice value |
| --- | --- |
| Physics rate | 60 Hz |
| Example track length | 100 m |
| Example goal distance | 80 m |
| Starting fuel | 13 units |
| Fuel pickup spawn thresholds | 30%, 10%, and 3% of tank capacity |
| Fuel pickup spawn distances | 10 m by default, then 6 m and 4 m after misses |
| Normal forward fuel use on flat ground | 0.3 units per simulated second |
| Uphill fuel factor | 3 |
| Sensor lookahead | 20 m sampled every 0.5 m |
| Episode time limit | Optional for practice. Official judging defaults to 120 simulated seconds per course |
