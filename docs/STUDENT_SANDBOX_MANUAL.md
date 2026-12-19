# Hill Climb Lab — Student Sandbox Manual

Run the included controller first. Then write your own controller, build a course, or do both.

## 1. Commands and simulator features

### Set up the sandbox

Install Python 3.10–3.13 (3.12 recommended, since the evaluator uses it). You don't need a C compiler or SWIG on Windows, macOS (Apple silicon) or Linux (x86-64).

Open a terminal in the project root and install the dependencies with either pip or [uv](https://docs.astral.sh/uv/). Run the remaining commands from that folder.

**pip**

```sh
python -m venv .venv
# Windows:      .venv\Scripts\activate
# macOS/Linux:  source .venv/bin/activate
pip install -r requirements.txt
```

Add PyTorch 2.7.1, the version the evaluator uses, with `pip install -r requirements-ml.txt`. Add Stable-Baselines3 with `pip install -e ".[train]"`.

**uv**

```sh
uv sync
```

Add Stable-Baselines3 with `uv sync --extra train`.

The commands below are written for uv. If you installed with pip, activate the virtual environment and drop the `uv run` prefix. For example, `uv run hill-climb-lab list-maps` becomes `hill-climb-lab list-maps`.

Intel Macs and Linux ARM have no prebuilt Box2D wheel, so pip builds Box2D from source there. Install SWIG and a C++ compiler first: `xcode-select --install` and `brew install swig` on macOS, or `sudo apt-get install swig build-essential` on Linux.

### Find a course

Start with the included `rolling_hills` course. Once you have added and validated a custom course, replace `rolling_hills` in the run commands with its name or file path.

```sh
uv run hill-climb-lab list-maps
```

### Run with a window

1. Choose a driving mode.

   - **Keyboard** opens the course for manual driving. Press **2** to switch to `examples/controller.py` and **1** to take over again. Both the top-row and number-pad keys work.

     ```sh
     uv run hill-climb-lab play --map rolling_hills
     ```

   - **Python controller** opens the course with the starter controller driving.

     ```sh
     uv run hill-climb-lab play --mode controller --map rolling_hills 
     ```

   - **Python controller** opens the course with the your controller controller driving.

     ```sh
     uv run hill-climb-lab play --mode controller --map rolling_hills --controller examples/controller.py
     ```

2. Press **Esc** to close the window.

### Run without a window

1. Use `run` and supply a Python controller.

   ```sh
   uv run hill-climb-lab run --map rolling_hills --controller examples/controller.py
   ```

2. Wait for the outcome in the terminal. A successful run prints `finished`.

### Find the run recording

Both `run` and `play` save `runs/<run-id>.run.json` in your working folder. A headless run saves when the episode ends. A windowed run saves when you close the window or press **Esc**. Early closure records an outcome of `stopped`. Pass `--out training/practice.run.json` to choose a path.

Use `fields` as the column names for `rows`. The first row is the spawn state. Each later row is one physics tick.

| Data | Fields |
| --- | --- |
| Tick and car state | `tick`, `time_s`, `distance_m`, `goal_m`, `elevation_m`, `velocity_x_mps`, `velocity_y_mps`, `pitch_deg`, `pitch_rate_dps` |
| Commands and fuel | `throttle_command`, `brake_command`, `fuel_remaining` |
| Lookahead | `track_ahead_xy_m`, `track_ahead_valid`, `fuel_pickup_visible`, `fuel_pickup_offset_m` |
| Run metadata | `run_id`, `track_id`, `episode_seed`, `control_mode`, `outcome` |

`control_mode` is `keyboard`, `controller`, or `mixed` if both modes were recorded.

### Use your own Python controller

Copy [the starter controller](../examples/controller.py) to `controller.py` at the project root. Edit `control(observation, telemetry)` to select the next action. For a controller that keeps state or uses a seeded random generator, define `make_controller(seed)` and return a callable with those same two arguments.

In the window, press **2** to use your controller and **1** to return to keyboard control.

```sh
uv run hill-climb-lab play --map rolling_hills --controller controller.py
```

For headless runs, substitute `controller.py` in the [run command](#run-without-a-window). See [controller inputs and actions](#controller-inputs-and-actions) for the available actions and sensors.

### Prepare and validate a custom course

To create the example 100 m terrain profile, run the starter script.

```sh
uv run python examples/generate_track.py --seed 17 --length 100 --output maps/hills_17_terrain.json
```

Save the `make_course.py` example from [Add your own course](#add-your-own-course), then run it and validate the resulting map.

```sh
uv run python make_course.py
uv run hill-climb-lab validate-map hills_17
```

### Submit for the leaderboard

The [Student Submission Guide](STUDENT_SUBMISSION_GUIDE.md) shows how to build your controller ZIP, get your signed CSV from the evaluator, submit it to Kaggle, and read your leaderboard scores.

## 2. Physics and simulation mechanics

### Keyboard controls

| Key | Action |
| --- | --- |
| **A/D** or **Left/Right** | Reverse or drive forward |
| **Space** | Brake |
| **Shift + D** or **Shift + Right** | Boost forward |
| **1 / 2** | Switch between keyboard and Python control |
| **V / P / Esc** | Toggle sensor points, pause, or exit |

### Controller inputs and actions

| Helper from `hill_racing_env.sandbox.controls` | Action |
| --- | --- |
| `forward()` / `reverse()` | Drive at 0.3 / −0.3 throttle |
| `forward(boost=True)` | Apply 0.8 forward throttle at three times the normal fuel rate |
| `brake()` | Apply the brake, which takes priority over throttle and boost |
| `command()` | Disengage drive and brake |
| `command(throttle, brake, boost)` | Set the three inputs explicitly |

The simulator starts your controller’s decision-making by calling `control(observation, telemetry)` in `controller.py`. The first call receives the vehicle’s starting state. After that, the simulator calls the function once per physics tick (60 times per simulated second).

- observation contains the current vehicle and course state, including speed, pitch, fuel level, terrain ahead, and distance to the goal.
- telemetry provides additional run information, such as elapsed simulation time, fuel used, and the controls that were requested and applied.

Inside `control()`, choose which inputs to use, apply your decision logic, and return one action as `[throttle, brake, boost]`. You can return `[throttle, brake]` to leave boost off. The simulator applies your action, advances one tick, and calls your controller again with the updated state.

If your controller needs to keep state between ticks, you can define `make_controller(seed)` instead. It returns a callable that takes the same two arguments and returns the same action format. Read `fuel_pickup_offset_m` only when `fuel_pickup_visible[0]` is true. Telemetry records the requested and applied controls for the current state.

### Fuel use and run outcomes

The tank starts full at 13 units by default. On flat ground, ordinary forward drive uses 0.3 units per simulated second and boost uses 0.9. Driving uphill increases fuel use. Neutral and braking use no fuel. If the tank cannot cover the requested drive for the current tick, the motor stays off and the remaining fuel stays available.

Fuel cans follow this sequence during the run. The simulator places a can only if the spot is before the goal and there is no active can.

| Chance | Fuel at or below | Distance ahead |
| --- | --- | --- |
| First | 30% | 10 m by default |
| Second, after missing the first | 10% | 6 m |
| Last, after missing the second | 3% | 4 m |

A can stays in place until the chassis or a wheel touches it, or until the chassis passes more than 3 m beyond it. If you miss a can and already meet the next fuel threshold, the next can can appear immediately. A third consecutive miss ends fuel spawns for that run. Collecting any can fills the tank and resets the sequence to the first chance. The course JSON needs only the spawn and goal markers.

The car finishes when the chassis reaches the goal without crashing on that tick. A head impact, a flip of at least 90° from upright, or a fall ends the run.

### Timeout 

You can add your own timeout value to the simulation run by:

```sh
uv run hill-climb-lab play --mode controller --map rolling_hills --controller examples/controller.py --timeout value
```
The default timeout value for evaluation is 360s. 


## 3. Maps and custom courses

### Required course JSON keys

Use the keys below exactly as written. The top-level object has exactly three keys, and the `terrain` object also has exactly three keys. The validator rejects missing or extra keys in either object.

| JSON key | Required value |
| --- | --- |
| `version` | The integer `1` |
| `terrain` | An object containing `name`, `spacing_m`, and `elevations_m` |
| `terrain.name` | A nonblank string of up to 80 characters |
| `terrain.spacing_m` | The number `0.5`, in metres |
| `terrain.elevations_m` | An array of 41–2,001 finite numbers in metres. Sample `i` is at `i × 0.5` m. The first 21 samples, from 0 through 10 m, must be zero |
| `elements` | An array with one spawn marker and one goal marker. Each marker contains only `type` and `x_m` |
| `elements[].type` | The string `"spawn"` or `"goal"`, once each |
| `elements[].x_m` | A number in metres. Use `0` for spawn. The goal must be greater than zero, lie on the 0.5 m grid, and be at or before the terrain endpoint |

The terrain length is `(number of elevation samples − 1) × 0.5` m. A **600 m** course therefore needs **1,201 samples** and can use `{"type": "goal", "x_m": 600}` to put the goal at the end.

If validation says `Course terrain must contain name, spacing_m, and elevations_m.`, check the keys **inside** `terrain`. Move any extra metadata out of the course file and put the elevation array under `elevations_m`.

This complete example describes a flat 20 m course.

```json
{
  "version": 1,
  "terrain": {
    "name": "Flat 20 m",
    "spacing_m": 0.5,
    "elevations_m": [
      0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
      0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
      0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
      0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
      0
    ]
  },
  "elements": [
    {"type": "spawn", "x_m": 0},
    {"type": "goal", "x_m": 20}
  ]
}
```

### Map conditions

Sample the terrain from 0 m through the endpoint at 0.5 m intervals. A 100 m course contains 201 samples.

| Property | Requirement |
| --- | --- |
| Name | Nonblank and at most 80 characters |
| Length | 20–1,000 m in 0.5 m increments |
| Elevation | Finite values |
| Flat start | Exactly 0 m elevation from 0 through 10 m, inclusive |
| Grade | Absolute rise divided by run is at most 0.65 |
| Grade change | Consecutive signed grades may differ by at most 0.25, including the transition to the flat runout |

### Add your own course

1. Save your terrain profile, or use the example in [Prepare and validate a custom course](#prepare-and-validate-a-custom-course).
2. Save the following as `make_course.py` in the project root. It reads the example terrain and sets the goal at 80 m. Adapt the terrain path, goal, and output filename for your course.

   ```python
   import json
   from pathlib import Path

   terrain_path = Path("maps/hills_17_terrain.json")
   course = {
       "version": 1,
       "terrain": json.loads(terrain_path.read_text(encoding="utf-8")),
       "elements": [
           {"type": "spawn", "x_m": 0},
           {"type": "goal", "x_m": 80},
       ],
   }

   Path("student_maps/hills_17.json").write_text(
       json.dumps(course, indent=2),
       encoding="utf-8",
   )
   ```

3. Save each course directly in `student_maps/`. Start its filename with a letter or digit and use only letters, digits, underscores, or hyphens before `.json`.
4. Run the [preparation and validation commands](#prepare-and-validate-a-custom-course). Once valid, select the course by name in the [run commands](#1-commands-and-simulator-features), or pass its path to `--map`, such as `student_maps/hills_17.json`.

Share the course JSON if the organizer asks for your map.
