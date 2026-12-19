"""Example of writing a seeded map generator for the student sandbox."""

import argparse
import math
import random

from hill_racing_env.sandbox.maps import START_FLAT_M, sample_track


def generate_track(seed, length_m):
    rng = random.Random(seed)
    waves = (
        (rng.uniform(0.8, 1.3), rng.uniform(24, 38), rng.uniform(0, math.tau)),
        (rng.uniform(0.15, 0.32), rng.uniform(12, 18), rng.uniform(0, math.tau)),
    )

    def smoothstep(value):
        value = min(max(value, 0), 1)
        return value * value * (3 - 2 * value)

    def elevation_at(x_m):
        distance = max(0.0, x_m - START_FLAT_M)
        blend = smoothstep(distance / 10) * smoothstep((length_m - x_m) / 12)
        return blend * sum(
            amplitude * math.sin(math.tau * distance / wavelength + phase)
            for amplitude, wavelength, phase in waves
        )

    return sample_track(f"Rolling hills · seed {seed}", length_m, elevation_at)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--length", type=float, default=100)
    parser.add_argument("--output", default="maps/example.json")
    args = parser.parse_args()
    track = generate_track(args.seed, args.length)
    track.save(args.output)
    print(f"Saved {track.length_m:g} m to {args.output}")


if __name__ == "__main__":
    main()
