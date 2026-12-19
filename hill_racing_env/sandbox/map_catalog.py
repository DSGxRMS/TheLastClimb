"""Resolve CLI course names from the student map package."""

import re
from importlib.resources import as_file, files
from pathlib import Path

from .maps import Course, Track, load_map


MAP_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]*")


def _map_directory():
    try:
        return files("student_maps")
    except ModuleNotFoundError:
        # An editable install created before the catalog was added may only expose the simulator.
        return Path(__file__).resolve().parents[2] / "student_maps"


def list_maps() -> list[str]:
    return sorted(
        entry.name.removesuffix(".json")
        for entry in _map_directory().iterdir()
        if entry.is_file() and entry.name.endswith(".json")
        and MAP_NAME.fullmatch(entry.name.removesuffix(".json"))
    )


def load_selected_map(selector: str) -> Track | Course:
    path = Path(selector)
    if not MAP_NAME.fullmatch(selector) or path.is_file():
        return load_map(path)

    resource = _map_directory().joinpath(f"{selector}.json")
    if not resource.is_file():
        raise ValueError(f"Unknown map '{selector}'. Use list-maps or pass a file path.")
    with as_file(resource) as course_file:
        course = load_map(course_file)
    if not isinstance(course, Course):
        raise ValueError(f"Map '{selector}' must contain terrain and an element list.")
    return course
