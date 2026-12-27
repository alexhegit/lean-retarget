"""Plot online training difficulty from FlashSAC segment_diagnostics windows."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def aggregate(values, times, bin_seconds, bin_count):
    """Sum counts before dividing; never average frame-level success rates."""
    bins = np.minimum((times[:len(values)] / bin_seconds).astype(int), bin_count - 1)
    return np.bincount(bins, weights=values, minlength=bin_count)


def draw(ax, x, y, values, title, *, probability=False):
    cmap = plt.get_cmap("viridis").copy()
    cmap.set_bad("lightgray")
    mesh = ax.pcolormesh(
        x, y, np.ma.masked_invalid(values), shading="flat", cmap=cmap,
        vmin=0, vmax=1 if probability else None,
    )
    ax.set(title=title, xlabel="Reference time (s)", ylabel="Collected transitions (millions)")
    ax.figure.colorbar(mesh, ax=ax)


def ratio(numerator, denominator, min_count):
    return np.divide(
        numerator, denominator, out=np.full_like(numerator, np.nan, dtype=float),
        where=(denominator > 0) & (denominator >= min_count),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="training_logs/segment_diagnostics")
    parser.add_argument("--output", type=Path, help="Defaults to DIRECTORY/plots")
    parser.add_argument("--bin-seconds", type=float, default=1.0)
    parser.add_argument("--min-count", type=int, default=20)
    parser.add_argument("--max-iteration", type=int, help="Select early training (includes warmup)")
    args = parser.parse_args()
    if args.bin_seconds <= 0 or not np.isfinite(args.bin_seconds) or args.min_count < 1:
        parser.error("bin-seconds must be positive and finite; min-count must be positive")

    windows = []
    for path in sorted(args.directory.glob("window-*.npz")):
        with np.load(path) as data:
            if (args.max_iteration is None
                    or int(data["learner_iteration"]) <= args.max_iteration):
                windows.append(dict(data))
    if not windows:
        parser.error("no diagnostic windows match the selection")

    times = windows[0]["reference_time_s"]
    duration = times[-1]
    bin_count = max(1, int(np.ceil(duration / args.bin_seconds)))
    x = np.minimum(np.arange(bin_count + 1) * args.bin_seconds, duration)
    y = np.array([windows[0]["env_steps_start"], *(
        window["env_steps_end"] for window in windows
    )], dtype=float) / 1e6

    def counts(name, role=None):
        return np.stack([
            aggregate(
                window[name] if role is None else window[name][role],
                times, args.bin_seconds, bin_count,
            ) for window in windows
        ])

    output = args.output or args.directory / "plots"
    output.mkdir(parents=True, exist_ok=True)
    successes = counts("start_success_count")
    completed = successes + counts("start_failure_count")
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), constrained_layout=True)
    draw(axes[0], x, y, ratio(successes, completed, args.min_count),
         "Success by reset time", probability=True)
    draw(axes[1], x, y, completed, "Resolved short outcomes per window")
    horizon = int(windows[0]["success_horizon_steps"])
    if horizon > 0:
        horizon_seconds = horizon * (times[1] - times[0])
        tail_start = max(0, duration - horizon_seconds)
        for ax in axes:
            ax.axvline(tail_start, color="white", linestyle="--", linewidth=1)
        horizon_label = f"horizon {horizon} steps ({horizon_seconds:g}s); shorter near demo end"
    else:
        horizon_label = "success requires reaching demo end"
    fig.suptitle(
        f"Online short episodes: {horizon_label}\nGray = fewer than {args.min_count} outcomes"
    )
    fig.savefig(output / "start_success.png", dpi=160)
    plt.close(fig)

    fig, axes = plt.subplots(2, 2, figsize=(13, 9), constrained_layout=True)
    for role, name in enumerate(("short", "full")):
        visits = counts("visit_count", role)
        failures = counts("failure_count", role)
        draw(axes[role, 0], x, y, ratio(failures, visits, args.min_count),
             f"{name}: failures / visited transitions")
        draw(axes[role, 1], x, y, visits, f"{name}: visited transitions per window")
    fig.suptitle(f"Failure location before autoreset; gray = fewer than {args.min_count} visits")
    fig.savefig(output / "failure_location.png", dpi=160)
    plt.close(fig)
    print(f"Plotted {len(windows)} windows in {output}")


if __name__ == "__main__":
    main()
