"""Track files use elevations in metres, sampled every half metre from spawn."""

import csv
import io
import json
import math
from dataclasses import dataclass, field
from numbers import Real
from pathlib import Path


SPACING_M = 0.5
MIN_LENGTH_M = 20
MAX_LENGTH_M = 1000
START_FLAT_M = 10
MAX_GRADE = 0.65
MAX_GRADE_CHANGE = 0.25


@dataclass(frozen=True)
class Track:
    name: str
    elevations_m: tuple[float, ...]
    enforce_grade_limits: bool = field(default=True, kw_only=True, repr=False, compare=False)

    def __post_init__(self):
        if not isinstance(self.name, str) or not self.name.strip() or len(self.name) > 80:
            raise ValueError("Track name must contain 1–80 characters.")
        if not isinstance(self.elevations_m, (tuple, list)):
            raise ValueError("elevations_m must be an array of numbers.")
        count = len(self.elevations_m)
        if not MIN_LENGTH_M <= (count - 1) * SPACING_M <= MAX_LENGTH_M:
            raise ValueError(f"Track length must be {MIN_LENGTH_M}–{MAX_LENGTH_M} m.")
        if any(
            isinstance(height, bool) or not isinstance(height, Real) for height in self.elevations_m
        ):
            raise ValueError("Elevations must be finite numbers.")
        try:
            heights = tuple(float(height) for height in self.elevations_m)
        except OverflowError as error:
            raise ValueError("Elevations must be finite numbers.") from error
        if not all(map(math.isfinite, heights)):
            raise ValueError("Elevations must be finite numbers.")
        object.__setattr__(self, "elevations_m", heights)
        if any(heights[: int(START_FLAT_M / SPACING_M) + 1]):
            raise ValueError(f"Elevations from 0 to {START_FLAT_M} m must be zero.")

        if self.enforce_grade_limits:
            # Include the flat runout when checking the change in grade at the finish.
            grades = [(b - a) / SPACING_M for a, b in zip(heights, heights[1:])]
            grades.append(0)
            for i, (before, after) in enumerate(zip(grades, grades[1:]), start=1):
                if abs(before) > MAX_GRADE + 1e-9:
                    raise ValueError(f"Grade starting at {(i - 1) * SPACING_M:g} m exceeds ±{MAX_GRADE}.")
                if abs(after - before) > MAX_GRADE_CHANGE + 1e-9:
                    raise ValueError(f"Grade changes by more than {MAX_GRADE_CHANGE} at {i * SPACING_M:g} m.")

    @property
    def length_m(self):
        return (len(self.elevations_m) - 1) * SPACING_M

    def elevation(self, x_m: float) -> float:
        if x_m <= 0:
            return self.elevations_m[0]
        if x_m >= self.length_m:
            return self.elevations_m[-1]
        index = int(x_m / SPACING_M)
        fraction = x_m / SPACING_M - index
        a, b = self.elevations_m[index:index + 2]
        return a + (b - a) * fraction

    def grade(self, x_m: float) -> float:
        """Return rise over run, positive uphill in the forward direction."""
        if not 0 <= x_m < self.length_m:
            return 0.0
        index = int(x_m / SPACING_M)
        a, b = self.elevations_m[index:index + 2]
        return (b - a) / SPACING_M

    def to_dict(self) -> dict:
        return {"name": self.name, "spacing_m": SPACING_M, "elevations_m": list(self.elevations_m)}

    def coordinates(self):
        """Return the exact (x, y) samples that define the course."""
        return ((i * SPACING_M, y) for i, y in enumerate(self.elevations_m))

    def to_csv(self) -> str:
        output = io.StringIO(newline="")
        writer = csv.writer(output)
        writer.writerow(("x_m", "y_m"))
        writer.writerows(self.coordinates())
        return output.getvalue()

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.suffix.lower() == ".csv":
            path.write_text(self.to_csv(), encoding="utf-8", newline="")
            return
        path.write_text(json.dumps(self.to_dict(), indent=2) + "\n", encoding="utf-8")

    @classmethod
    def from_dict(cls, data, *, enforce_grade_limits=True):
        if not isinstance(data, dict) or data.get("spacing_m") != SPACING_M:
            raise ValueError(f"Set spacing_m to {SPACING_M} in the track JSON.")
        return cls(data.get("name"), data.get("elevations_m"), enforce_grade_limits=enforce_grade_limits)

    @classmethod
    def load(cls, path: str | Path, *, enforce_grade_limits=True):
        path = Path(path)
        if path.suffix.lower() != ".csv":
            return cls.from_dict(json.loads(path.read_text(encoding="utf-8")), enforce_grade_limits=enforce_grade_limits)
        with path.open(encoding="utf-8-sig", newline="") as handle:
            rows = csv.reader(handle)
            if next(rows, None) != ["x_m", "y_m"]:
                raise ValueError("A track CSV must have an x_m,y_m header.")
            heights = []
            for i, row in enumerate(rows):
                try:
                    x, y = map(float, row)
                except ValueError:
                    raise ValueError(f"Track CSV line {i + 2} must contain two numeric coordinates.") from None
                if not math.isclose(x, i * SPACING_M, rel_tol=0, abs_tol=1e-8):
                    raise ValueError(f"Track CSV x_m must start at 0 and increase by {SPACING_M} m per row.")
                heights.append(y)
        return cls(path.stem[:80], heights, enforce_grade_limits=enforce_grade_limits)


def sample_track(name, length_m, elevation_at):
    """Sample a student's function elevation_at(x_m) and validate the resulting track."""
    if (
        isinstance(length_m, bool) or not isinstance(length_m, Real)
        or not MIN_LENGTH_M <= length_m <= MAX_LENGTH_M
        or not float(length_m / SPACING_M).is_integer()
    ):
        raise ValueError(f"Length must be a multiple of {SPACING_M} m within {MIN_LENGTH_M}–{MAX_LENGTH_M} m.")
    return Track(name, tuple(elevation_at(i * SPACING_M) for i in range(round(length_m / SPACING_M) + 1)))


@dataclass(frozen=True)
class Course:
    """Terrain and ground-relative marker positions submitted as one file."""

    track: Track
    goal_m: float

    def __post_init__(self):
        def check_position(x):
            if (isinstance(x, bool) or not isinstance(x, Real)
                    or not 0 <= x <= self.track.length_m
                    or x % SPACING_M != 0):
                raise ValueError("Element x_m must be on the 0.5 m grid within the terrain.")

        check_position(self.goal_m)
        if self.goal_m <= 0:
            raise ValueError("The goal must be after spawn.")

    @classmethod
    def from_dict(cls, data, *, enforce_grade_limits=True):
        if (set(data) != {"version", "terrain", "elements"}
                or type(data["version"]) is not int or data["version"] != 1):
            raise ValueError("A course must contain version 1, terrain, and elements.")
        terrain = data["terrain"]
        if not isinstance(terrain, dict) or set(terrain) != {"name", "spacing_m", "elevations_m"}:
            raise ValueError("Course terrain must contain name, spacing_m, and elevations_m.")
        if not isinstance(data["elements"], list):
            raise ValueError("Course elements must be an array.")
        positions = {"spawn": [], "goal": []}
        for element in data["elements"]:
            if (not isinstance(element, dict) or set(element) != {"type", "x_m"}
                    or element["type"] not in ("spawn", "goal", "fuel")):
                raise ValueError("Each element must contain type (spawn or goal) and x_m.")
            # Accept old version-1 files. Fuel positions now come from the simulator.
            if element["type"] == "fuel":
                continue
            positions[element["type"]].append(element["x_m"])
        spawns = positions["spawn"]
        if len(spawns) != 1 or isinstance(spawns[0], bool) or spawns[0] != 0:
            raise ValueError("Include exactly one spawn at x_m = 0.")
        if len(positions["goal"]) != 1:
            raise ValueError("Include exactly one goal.")
        return cls(Track.from_dict(terrain, enforce_grade_limits=enforce_grade_limits), positions["goal"][0])


def load_map(path: str | Path, *, enforce_grade_limits=True) -> Track | Course:
    """Load a course manifest or a legacy terrain file."""
    path = Path(path)
    if path.suffix.lower() == ".csv":
        return Track.load(path, enforce_grade_limits=enforce_grade_limits)
    data = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(data, dict) and {"version", "terrain", "elements"} & data.keys():
        return Course.from_dict(data, enforce_grade_limits=enforce_grade_limits)
    return Track.from_dict(data, enforce_grade_limits=enforce_grade_limits)
