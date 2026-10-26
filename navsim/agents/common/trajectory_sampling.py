"""Ego-frame pose resampling shared by offline target builders."""
import numpy as np


def interpolate_trajectory(
    poses: np.ndarray,
    future_len: int,
    drift_dt: float,
    interval: float,
) -> np.ndarray:
    """Linearly resample ``[N, 3]`` 2 Hz poses to ``future_len`` 10 Hz poses."""
    if poses.ndim != 2 or poses.shape[1] != 3:
        raise ValueError(f"Expected poses [N, 3], got {tuple(poses.shape)}")
    if len(poses) == 0 or future_len < 1 or min(drift_dt, interval) <= 0 or not np.isfinite(poses).all():
        raise ValueError("Trajectory and sampling must be non-empty, finite and positive")
    if poses.shape[0] == future_len and abs(float(interval) - float(drift_dt)) < 1e-9:
        return poses.astype(np.float32)

    source_t = np.concatenate([[0.0], np.arange(1, poses.shape[0] + 1, dtype=np.float64) * float(interval)])
    target_t = np.arange(1, future_len + 1, dtype=np.float64) * float(drift_dt)
    if target_t[-1] > source_t[-1] + 1e-6:
        raise ValueError(
            f"future_len={future_len} at dt={drift_dt} exceeds the GT horizon {source_t[-1]}s"
        )

    source = np.concatenate([np.zeros((1, 3), dtype=np.float64), poses.astype(np.float64)], axis=0)
    source[:, 2] = np.unwrap(source[:, 2])
    refined = np.stack([np.interp(target_t, source_t, source[:, i]) for i in range(3)], axis=-1)
    refined[:, 2] = (refined[:, 2] + np.pi) % (2 * np.pi) - np.pi
    return refined.astype(np.float32)


