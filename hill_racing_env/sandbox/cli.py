"""Command-line tools for the student challenge."""

import argparse
import importlib.util
import sys
from pathlib import Path

from . import DEFAULT_FUEL_CAPACITY
from .map_catalog import list_maps, load_selected_map
from .maps import Course


EXAMPLE_CONTROLLER = Path(__file__).resolve().parents[2] / "examples" / "controller.py"


def _load_controller(path, seed):
    spec = importlib.util.spec_from_file_location("student_controller", Path(path).resolve())
    if spec is None or spec.loader is None:
        raise ValueError("Provide the path to a Python controller file.")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    factory = getattr(module, "make_controller", None)
    controller = factory(seed) if factory else getattr(module, "control", None)
    if not callable(controller):
        raise ValueError("Define control(observation, telemetry) or make_controller(seed).")
    return controller


def _simulate(args):
    from .environment import DEFAULT_FUEL_SPAWN_DISTANCE_M, StudentHillRacingEnv
    from .telemetry import RunRecorder, save_run

    if args.out is not None:
        if not args.out.name.endswith(".run.json"):
            raise ValueError("A run filename must end in .run.json.")
        if args.out.exists():
            raise FileExistsError(f"A run already exists at {args.out}.")

    layout = load_selected_map(args.map)
    if isinstance(layout, Course) and args.goal is not None:
        raise ValueError("Set the goal in the course manifest.")
    spawn_distance = DEFAULT_FUEL_SPAWN_DISTANCE_M if args.fuel_spawn_distance is None else args.fuel_spawn_distance
    controller_path = args.controller
    if controller_path is None and args.mode is not None and EXAMPLE_CONTROLLER.is_file():
        controller_path = EXAMPLE_CONTROLLER
    controller = _load_controller(controller_path, args.seed) if controller_path else None
    with StudentHillRacingEnv(
        layout, goal_m=args.goal, fuel_capacity=args.fuel, fuel_rate=args.fuel_rate,
        uphill_factor=args.uphill_factor, fuel_spawn_distance_m=spawn_distance,
        max_seconds=args.timeout,
    ) as env:
        recorder = RunRecorder(env, seed=args.seed)
        if args.mode is None:
            observation, last = env.reset(seed=args.seed)
            recorder.append(last, "controller")
            while not (last["terminated"] or last["truncated"]):
                observation, _, _, _, last = env.step(controller(observation, last))
                recorder.append(last, "controller")
        else:
            from .live import play_live

            last = play_live(env, controller, mode=args.mode, seed=args.seed, on_frame=recorder.append)
    status = "stopped" if last["outcome"] == "running" else last["outcome"]
    recorder.run["outcome"] = status
    destination = args.out or Path("runs") / f"{recorder.run['run_id']}.run.json"
    save_run(recorder.run, destination)
    print(
        f"{status} | {last['best_distance_m']:.2f} m / {last['goal_m']:g} m "
        f"| {last['time_s']:.2f} s | fuel {last['fuel_remaining']:.2f} "
        f"| tanks collected {last['fuel_pickup_count']}"
    )
    print(f"Run saved to {destination}")


def _validate(args):
    layout = load_selected_map(args.map)
    if isinstance(layout, Course):
        track = layout.track
        print(f"{track.name} is valid ({track.length_m:g} m terrain, goal at {layout.goal_m:g} m).")
        return
    track = layout
    print(f"{track.name} is valid ({track.length_m:g} m, {len(track.elevations_m)} samples).")


def _list_maps(_args):
    for name in list_maps():
        print(name)


def _simulation_args(parser, *, controller_required):
    parser.add_argument("--map", required=True, help="Map name from list-maps, or a JSON/CSV file path.")
    parser.add_argument("--controller", type=Path, required=controller_required,
                        help="Controller file. Live play defaults to examples/controller.py or the installed starter.")
    parser.add_argument("--out", type=Path, help="Destination .run.json (default: a unique file in runs/).")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--goal", type=float, help="Required horizontal distance in metres (default: full track).")
    parser.add_argument("--fuel", type=float, default=DEFAULT_FUEL_CAPACITY,
                        help=f"Tank capacity and starting fuel (default: {DEFAULT_FUEL_CAPACITY:g}).")
    parser.add_argument("--fuel-rate", type=float, default=1, help="Flat-ground full-throttle fuel units per second.")
    parser.add_argument("--uphill-factor", type=float, default=3, help="Extra fuel rate per unit of uphill grade.")
    parser.add_argument("--fuel-spawn-distance", type=float,
                        help="Distance ahead of the car for the first low-fuel pickup (default: 10 m).")
    parser.add_argument("--timeout", type=float, help="Optional run limit in simulated seconds.")


def main(argv=None):
    parser = argparse.ArgumentParser(description="Generate, run, and inspect student hill racing experiments.")
    commands = parser.add_subparsers(required=True)

    catalog = commands.add_parser("list-maps", help="List map names in the student_maps package.")
    catalog.set_defaults(handler=_list_maps)

    validate = commands.add_parser("validate-map", help="Check a named map or map file.")
    validate.add_argument("map")
    validate.set_defaults(handler=_validate)

    run = commands.add_parser("run", help="Run a Python controller headlessly and save a run recording.")
    _simulation_args(run, controller_required=True)
    run.set_defaults(handler=_simulate, mode=None)

    play = commands.add_parser("play", help="Open the live window with keyboard and Python controller modes.")
    _simulation_args(play, controller_required=False)
    play.add_argument("--mode", choices=("keyboard", "controller"), default="keyboard",
                      help="Initial mode (default: keyboard).")
    play.set_defaults(handler=_simulate)

    args = parser.parse_args(argv)
    try:
        args.handler(args)
    except (OSError, ValueError) as error:
        parser.exit(2, f"{error}\n")


if __name__ == "__main__":
    main()
