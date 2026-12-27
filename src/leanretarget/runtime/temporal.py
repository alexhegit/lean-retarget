"""Timestamp-aware temporal resampling primitives for dataset preprocessors."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True, slots=True)
class TemporalResamplePlan:
    """Describe how a target timestamp grid maps onto source samples.

    ``lower_indices``, ``upper_indices``, and ``upper_weights`` form a linear
    interpolation plan. Entries flagged by ``exact_source_samples`` are exact
    source samples and must be copied instead of numerically reconstructed when
    callers need bitwise preservation of source values.
    """

    target_timestamps: np.ndarray
    lower_indices: np.ndarray
    upper_indices: np.ndarray
    upper_weights: np.ndarray
    exact_source_samples: np.ndarray


def build_temporal_resample_plan(
    source_timestamps: np.ndarray, target_fps: float
) -> TemporalResamplePlan:
    """Build a target grid and interpolation brackets from source timestamps.

    The grid begins at the first source timestamp, advances by exactly
    ``1 / target_fps``, and includes the final source timestamp exactly. When
    the source duration is not an integer number of target periods, the final
    interval is shorter so that preprocessing never shortens a demonstration.

    Args:
        source_timestamps: Strictly increasing finite source sample times.
        target_fps: Desired positive output sampling frequency in Hz.

    Returns:
        A reusable plan describing target times and source interpolation brackets.

    Raises:
        ValueError: If the source clock or target frequency is invalid.
    """
    source = np.asarray(source_timestamps, dtype=np.float64)
    if source.ndim != 1 or source.size < 1:
        raise ValueError("source_timestamps must be a non-empty vector")
    if not np.all(np.isfinite(source)):
        raise ValueError("source_timestamps must contain only finite values")
    if np.any(np.diff(source) <= 0.0):
        raise ValueError("source_timestamps must be strictly increasing")
    if not np.isfinite(target_fps) or target_fps <= 0.0:
        raise ValueError("target_fps must be finite and positive")

    if source.size == 1:
        target = source.copy()
    else:
        start = float(source[0])
        stop = float(source[-1])
        period = 1.0 / target_fps
        duration = stop - start
        tolerance = _time_tolerance(start, stop, period)
        regular_count = int(np.floor((duration + tolerance) / period))
        target = start + np.arange(regular_count + 1, dtype=np.float64) * period
        if abs(float(target[-1]) - stop) <= tolerance:
            target[-1] = stop
        elif float(target[-1]) < stop:
            target = np.concatenate([target, np.asarray([stop], dtype=np.float64)])
        else:
            # The tolerance above can round a nearly aligned grid point upward.
            target = target[:-1]
            if target.size == 0 or abs(float(target[-1]) - stop) > tolerance:
                target = np.concatenate([target, np.asarray([stop], dtype=np.float64)])
            else:
                target[-1] = stop

    lower, upper, weights, exact = _brackets(source, target)
    return TemporalResamplePlan(
        target_timestamps=np.ascontiguousarray(target),
        lower_indices=np.ascontiguousarray(lower),
        upper_indices=np.ascontiguousarray(upper),
        upper_weights=np.ascontiguousarray(weights),
        exact_source_samples=np.ascontiguousarray(exact),
    )


def linear_resample(values: np.ndarray, plan: TemporalResamplePlan) -> np.ndarray:
    """Resample a floating source track according to a temporal plan.

    Exact target samples are copied directly from the source array. Other
    samples use linear interpolation along the first (time) axis.

    Args:
        values: Floating source track whose first dimension is time.
        plan: Source-to-target mapping returned by ``build_temporal_resample_plan``.

    Returns:
        A contiguous target track with the input dtype and target time length.

    Raises:
        ValueError: If the source track is not a non-empty floating time series
            compatible with the plan.
    """
    source = np.asarray(values)
    if source.ndim < 1 or source.shape[0] < 1:
        raise ValueError("values must be a non-empty time series")
    if not np.issubdtype(source.dtype, np.floating):
        raise ValueError("linear_resample requires a floating source track")
    _validate_plan_indices(source.shape[0], plan)

    shape = (plan.target_timestamps.size,) + source.shape[1:]
    result = np.empty(shape, dtype=source.dtype)
    exact = plan.exact_source_samples
    if bool(np.any(~exact)):
        expansion = (slice(None),) + (None,) * (source.ndim - 1)
        weights = plan.upper_weights[~exact][expansion]
        lower = source[plan.lower_indices[~exact]]
        upper = source[plan.upper_indices[~exact]]
        result[~exact] = lower + weights * (upper - lower)
    if bool(np.any(exact)):
        result[exact] = source[plan.lower_indices[exact]]
    return np.ascontiguousarray(result)


def quaternion_slerp_resample(
    quaternions_wxyz: np.ndarray, plan: TemporalResamplePlan
) -> np.ndarray:
    """Resample scalar-first unit quaternions with shortest-path SLERP.

    Exact samples are copied without a normalization or representation round
    trip. Interpolated samples are normalized and use a linearized branch for
    nearly identical endpoint rotations.

    Args:
        quaternions_wxyz: Source quaternions with time as axis zero and a final
            dimension of four in scalar-first order.
        plan: Source-to-target mapping returned by ``build_temporal_resample_plan``.

    Returns:
        Target quaternions with the same floating dtype as the source track.

    Raises:
        ValueError: If the quaternion track has an invalid shape, dtype, norm, or
            time length for the plan.
    """
    source = np.asarray(quaternions_wxyz)
    if source.ndim < 2 or source.shape[-1] != 4:
        raise ValueError("quaternions_wxyz must end in a wxyz dimension of size four")
    if not np.issubdtype(source.dtype, np.floating):
        raise ValueError("quaternions_wxyz must use a floating dtype")
    _validate_plan_indices(source.shape[0], plan)

    shape = (plan.target_timestamps.size,) + source.shape[1:]
    result = np.empty(shape, dtype=source.dtype)
    exact = plan.exact_source_samples
    if bool(np.any(~exact)):
        q0 = _normalized(source[plan.lower_indices[~exact]])
        q1 = _normalized(source[plan.upper_indices[~exact]])
        dot = np.sum(q0 * q1, axis=-1, keepdims=True)
        q1 = np.where(dot < 0.0, -q1, q1)
        dot = np.clip(np.abs(dot), -1.0, 1.0)
        expansion = (slice(None),) + (None,) * (source.ndim - 2) + (None,)
        alpha = plan.upper_weights[~exact][expansion]
        linear = q0 + alpha * (q1 - q0)
        theta = np.arccos(dot)
        sine = np.sin(theta)
        safe_sine = np.where(dot > 0.9995, 1.0, sine)
        spherical = (
            np.sin((1.0 - alpha) * theta) / safe_sine * q0
            + np.sin(alpha * theta) / safe_sine * q1
        )
        result[~exact] = _normalized(
            np.where(dot > 0.9995, linear, spherical)
        ).astype(source.dtype, copy=False)
    if bool(np.any(exact)):
        result[exact] = source[plan.lower_indices[exact]]
    return np.ascontiguousarray(result)


def _brackets(
    source_timestamps: np.ndarray, target_timestamps: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Resolve source brackets and exact samples for every target timestamp.

    Args:
        source_timestamps: Validated source clock.
        target_timestamps: Validated target clock within source bounds.

    Returns:
        Lower indices, upper indices, upper interpolation weights, and exact mask.
    """
    source_count = source_timestamps.size
    lower = np.empty(target_timestamps.size, dtype=np.int64)
    upper = np.empty(target_timestamps.size, dtype=np.int64)
    weights = np.empty(target_timestamps.size, dtype=np.float64)
    exact = np.zeros(target_timestamps.size, dtype=np.bool_)
    tolerance = _time_tolerance(
        float(source_timestamps[0]), float(source_timestamps[-1]), 0.0
    )
    for index, timestamp in enumerate(target_timestamps):
        insertion = int(np.searchsorted(source_timestamps, timestamp, side="left"))
        candidates = [
            candidate
            for candidate in (insertion - 1, insertion)
            if 0 <= candidate < source_count
        ]
        matched = next(
            (
                candidate
                for candidate in candidates
                if abs(float(source_timestamps[candidate] - timestamp)) <= tolerance
            ),
            None,
        )
        if matched is not None:
            lower[index] = matched
            upper[index] = matched
            weights[index] = 0.0
            exact[index] = True
            continue
        if insertion <= 0 or insertion >= source_count:
            raise ValueError("target timestamp lies outside source timestamp bounds")
        lower[index] = insertion - 1
        upper[index] = insertion
        span = float(source_timestamps[insertion] - source_timestamps[insertion - 1])
        weights[index] = float((timestamp - source_timestamps[insertion - 1]) / span)
    return lower, upper, weights, exact


def _validate_plan_indices(source_count: int, plan: TemporalResamplePlan) -> None:
    """Validate that a temporal plan references a candidate source track.

    Args:
        source_count: Number of source samples in the candidate track.
        plan: Plan whose source brackets must be checked.

    Returns:
        None.

    Raises:
        ValueError: If plan arrays are inconsistent or index another time series.
    """
    count = plan.target_timestamps.size
    if any(
        array.shape != (count,)
        for array in (
            plan.lower_indices,
            plan.upper_indices,
            plan.upper_weights,
            plan.exact_source_samples,
        )
    ):
        raise ValueError("temporal resample plan arrays must align with target timestamps")
    if (
        np.any(plan.lower_indices < 0)
        or np.any(plan.upper_indices < 0)
        or np.any(plan.lower_indices >= source_count)
        or np.any(plan.upper_indices >= source_count)
    ):
        raise ValueError("temporal resample plan indices do not match source track length")


def _normalized(quaternions: np.ndarray) -> np.ndarray:
    """Return normalized quaternions while rejecting zero-length inputs.

    Args:
        quaternions: Quaternion array ending in a four-vector.

    Returns:
        Unit quaternions in floating-point precision.

    Raises:
        ValueError: If any quaternion norm is non-finite or zero.
    """
    values = np.asarray(quaternions, dtype=np.float64)
    norms = np.linalg.norm(values, axis=-1, keepdims=True)
    if not np.all(np.isfinite(norms)) or np.any(norms <= np.finfo(np.float64).eps):
        raise ValueError("quaternions_wxyz must contain finite non-zero quaternions")
    return np.asarray(values / norms, dtype=np.float64)


def _time_tolerance(start: float, stop: float, period: float) -> float:
    """Return a scale-aware tolerance for matching floating timestamp values.

    Args:
        start: First timestamp in the relevant clock domain.
        stop: Last timestamp in the relevant clock domain.
        period: Candidate grid period.

    Returns:
        Absolute timestamp comparison tolerance.
    """
    duration_scale = max(1.0, abs(stop - start), abs(period))
    clock_scale = max(abs(start), abs(stop), abs(period), 1.0)
    return max(1.0e-10 * duration_scale, 8.0 * float(np.spacing(clock_scale)))
