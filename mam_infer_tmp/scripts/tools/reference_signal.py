#!/usr/bin/env python3
"""Pure, offline construction of recorder reference-signal artifacts.

This module deliberately has no robot or camera dependencies.  It turns the
training-aligned CSV written by :mod:`get_control_reference` into the fixed
7-D control-reference and 8-D MAS contracts used by MAM inference.
"""

from __future__ import annotations

import csv
import hashlib
import json
import os
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np


ACTION_COLUMNS = (
    "training_action_x_m",
    "training_action_y_m",
    "training_action_z_m",
    "training_action_rx_rad_intrinsic_XYZ",
    "training_action_ry_rad_intrinsic_XYZ",
    "training_action_rz_rad_intrinsic_XYZ",
    "training_action_gripper_minus1_closed_plus1_open",
)
ACTION_DIMENSION_NAMES = ("x", "y", "z", "rx", "ry", "rz", "gripper")
NORMALIZED_ACTION_DIMS = tuple(range(6))
FINGERPRINT_ALGORITHM = "sha256-canonical-json-v1"
SOURCE_FILE_DIGEST_ALGORITHM = "sha256-file-v1"

SIGNAL_ALIASES = {
    "a": "3d_point",
    "3d_point": "3d_point",
    "3d-point": "3d_point",
    "b": "pose",
    "pose": "pose",
    "c": "3d_flow",
    "3d_flow": "3d_flow",
    "3d-flow": "3d_flow",
    "d": "7d_flow",
    "7d_flow": "7d_flow",
    "7d-flow": "7d_flow",
    "e": "2d_point",
    "2d_point": "2d_point",
    "2d-point": "2d_point",
    "f": "2d_flow",
    "2d_flow": "2d_flow",
    "2d-flow": "2d_flow",
}
POINT_SIGNALS = frozenset(("3d_point", "pose", "2d_point"))
FLOW_SIGNALS = frozenset(("3d_flow", "7d_flow", "2d_flow"))
SIGNAL_DIMENSIONS = {
    "3d_point": (0, 1, 2),
    "pose": tuple(range(7)),
    "3d_flow": (0, 1, 2),
    "7d_flow": tuple(range(7)),
    "2d_point": (0, 1),
    "2d_flow": (0, 1),
}


class ReferenceSignalError(ValueError):
    """A malformed recording, normalization file, or signal specification."""


@dataclass(frozen=True)
class ActionNormalization:
    """Exact q01/q99 action-normalization contract used during training."""

    q01: np.ndarray
    q99: np.ndarray
    normalized_action_dims: tuple[int, ...]
    source: str
    fingerprint: str

    def normalize(self, action: np.ndarray) -> np.ndarray:
        values = np.asarray(action, dtype=np.float32)
        if values.ndim != 2 or values.shape[1] != 7:
            raise ReferenceSignalError(
                f"expected action shape [T,7], received {values.shape}"
            )
        result = values.copy()
        dims = np.asarray(self.normalized_action_dims, dtype=np.int64)
        lower = self.q01[dims]
        upper = self.q99[dims]
        width = upper - lower
        if np.any(width <= np.float32(1e-8)):
            raise ReferenceSignalError("action q01/q99 has a zero-width dimension")
        clipped = np.clip(result[:, dims], lower, upper)
        result[:, dims] = 2.0 * (clipped - lower) / width - 1.0
        if not np.all(np.isfinite(result)):
            raise ReferenceSignalError("normalized action contains NaN or Inf")
        return result.astype(np.float32, copy=False)

    def metadata(self) -> dict[str, Any]:
        return {
            "mode": "q99",
            "source": self.source,
            "q01": [float(value) for value in self.q01],
            "q99": [float(value) for value in self.q99],
            "normalized_action_dims": list(self.normalized_action_dims),
            "fingerprint_algorithm": FINGERPRINT_ALGORITHM,
            "fingerprint": self.fingerprint,
        }


@dataclass(frozen=True)
class RecordedTrajectory:
    """Deduplicated raw recorder trajectory, before policy-rate resampling."""

    elapsed_s: np.ndarray
    host_time_s: np.ndarray | None
    action: np.ndarray
    source_index: np.ndarray
    source_path: Path


@dataclass(frozen=True)
class ResampledTrajectory:
    """Raw physical 7-D master trajectory on the policy time axis."""

    elapsed_s: np.ndarray
    host_time_s: np.ndarray | None
    action: np.ndarray
    source_index: np.ndarray
    source_samples: int
    duration_s: float


@dataclass(frozen=True)
class ReferenceArtifacts:
    session_dir: Path
    master_csv: Path
    compact_npz: Path
    control_npz: Path
    mas_npz: Path
    metadata_json: Path
    samples: int
    action_norm_fingerprint: str
    source_recording_sha256: str = ""


def canonical_signal_type(value: str) -> str:
    """Return the canonical CLI/storage name for one of the six signals."""

    key = str(value).strip().lower().replace(" ", "_")
    try:
        return SIGNAL_ALIASES[key]
    except KeyError as exc:
        choices = ", ".join(
            ("3d_point", "pose", "3d_flow", "7d_flow", "2d_point", "2d_flow")
        )
        raise ReferenceSignalError(
            f"unknown signal type {value!r}; choose one of {choices}"
        ) from exc


def _as_finite_vector(value: Any, name: str) -> np.ndarray:
    vector = np.asarray(value, dtype=np.float32).reshape(-1)
    if vector.size == 0 or not np.all(np.isfinite(vector)):
        raise ReferenceSignalError(
            f"invalid {name}: expected a non-empty finite vector"
        )
    return vector


def action_normalization_fingerprint(
    q01: Sequence[float],
    q99: Sequence[float],
    normalized_action_dims: Sequence[int],
) -> str:
    """Fingerprint a canonical float32 q99 contract for server cross-checking."""

    lower = _as_finite_vector(q01, "action q01")
    upper = _as_finite_vector(q99, "action q99")
    payload = {
        "normalized_action_dims": [int(value) for value in normalized_action_dims],
        "q01": [float(value) for value in lower],
        "q99": [float(value) for value in upper],
    }
    encoded = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def file_sha256(path: str | Path) -> str:
    """Hash one immutable-on-read file snapshot with a before/after caller check."""

    digest = hashlib.sha256()
    with Path(path).expanduser().resolve().open("rb") as stream:
        while chunk := stream.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _normalization_from_arrays(
    q01: Any,
    q99: Any,
    dims_value: Any,
    source: Path,
) -> ActionNormalization:
    lower = _as_finite_vector(q01, "action q01")
    upper = _as_finite_vector(q99, "action q99")
    if lower.shape != upper.shape or lower.size < 6:
        raise ReferenceSignalError(
            f"action q01/q99 must have matching length >= 6, got {lower.shape}/{upper.shape}"
        )
    if dims_value is None:
        dims = NORMALIZED_ACTION_DIMS
    elif isinstance(dims_value, (int, np.integer)):
        dims = tuple(range(int(dims_value)))
    else:
        dims = tuple(int(value) for value in np.asarray(dims_value).reshape(-1))
    if dims != NORMALIZED_ACTION_DIMS:
        raise ReferenceSignalError(
            "real Franka action normalization must cover exactly dimensions "
            f"[0,1,2,3,4,5], got {list(dims)}"
        )
    if np.any(upper[:6] - lower[:6] <= np.float32(1e-8)):
        raise ReferenceSignalError(
            "action q01/q99 has a zero-width first-six dimension"
        )
    fingerprint = action_normalization_fingerprint(lower, upper, dims)
    return ActionNormalization(lower, upper, dims, str(source), fingerprint)


def _json_stats_candidates(data: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    candidates: list[Mapping[str, Any]] = []
    action = data.get("action")
    if isinstance(action, Mapping):
        candidates.append(action)
    candidates.append(data)
    for key in ("norm_stats", "stats", "meta"):
        child = data.get(key)
        if isinstance(child, Mapping):
            child_action = child.get("action")
            if isinstance(child_action, Mapping):
                candidates.append(child_action)
            candidates.append(child)
    return candidates


def load_action_normalization(path: str | Path) -> ActionNormalization:
    """Load q01/q99 from exported JSON, LeRobot stats JSON, or q99 HDF5."""

    source = Path(path).expanduser().resolve()
    if not source.is_file():
        raise ReferenceSignalError(
            f"action normalization file does not exist: {source}"
        )
    if source.suffix.lower() in (".h5", ".hdf5"):
        try:
            import h5py
        except ImportError as exc:
            raise ReferenceSignalError(
                "reading HDF5 action stats requires h5py"
            ) from exc
        with h5py.File(source, "r") as handle:
            if "meta/action_q01" in handle and "meta/action_q99" in handle:
                lower = handle["meta/action_q01"][...]
                upper = handle["meta/action_q99"][...]
            elif "meta/action_min" in handle and "meta/action_max" in handle:
                if "meta/action_robust_margin" not in handle:
                    raise ReferenceSignalError(
                        "ambiguous HDF5 action_min/action_max: missing action_robust_margin"
                    )
                margin = float(handle["meta/action_robust_margin"][()])
                if not np.isclose(margin, 0.01, rtol=0.0, atol=1e-6):
                    raise ReferenceSignalError(
                        f"HDF5 action_robust_margin={margin:g}; q99 requires 0.01"
                    )
                lower = handle["meta/action_min"][...]
                upper = handle["meta/action_max"][...]
            else:
                raise ReferenceSignalError("HDF5 has no action q01/q99 datasets")
            if "meta/normalized_action_dims" in handle:
                dims: Any = handle["meta/normalized_action_dims"][...]
            else:
                dims = handle.get("meta", {}).attrs.get("normalized_action_dims", 6)
        return _normalization_from_arrays(lower, upper, dims, source)

    try:
        data = json.loads(source.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ReferenceSignalError(
            f"cannot read action normalization JSON {source}: {exc}"
        ) from exc
    if not isinstance(data, Mapping):
        raise ReferenceSignalError(
            f"action normalization JSON must contain an object: {source}"
        )
    for item in _json_stats_candidates(data):
        lower = item.get("q01")
        upper = item.get("q99")
        if lower is None or upper is None:
            mode = item.get("normalization_mode", data.get("normalization_mode"))
            if mode == "q99":
                lower = item.get("action_min")
                upper = item.get("action_max")
        if lower is None or upper is None:
            continue
        dims = item.get("normalized_action_dims", data.get("normalized_action_dims", 6))
        return _normalization_from_arrays(lower, upper, dims, source)
    raise ReferenceSignalError(f"cannot find action q01/q99 statistics in {source}")


def read_recorded_trajectory(
    path: str | Path,
    *,
    require_teach_active: bool = False,
) -> RecordedTrajectory:
    """Read, validate, sort, and time-deduplicate a recorder CSV.

    ``require_teach_active`` is deliberately fail-closed: every exported row
    must explicitly carry ``teach_active_0_or_1=1``. Automatically trimming
    hold rows could hide a recording-state transition and silently change the
    demonstrated trajectory.
    """

    source = Path(path).expanduser().resolve()
    if not source.is_file():
        raise ReferenceSignalError(f"recording CSV does not exist: {source}")
    elapsed: list[float] = []
    host_times: list[float] = []
    actions: list[list[float]] = []
    indices: list[int] = []
    host_available = True
    with source.open("r", encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        fields = set(reader.fieldnames or ())
        missing = [
            name for name in ("elapsed_s", *ACTION_COLUMNS) if name not in fields
        ]
        if missing:
            raise ReferenceSignalError(
                f"{source} is not a training-aligned recorder CSV; missing {missing}"
            )
        if require_teach_active and "teach_active_0_or_1" not in fields:
            raise ReferenceSignalError(
                f"Teach reference CSV {source} has no teach_active_0_or_1 column"
            )
        for row_number, row in enumerate(reader, start=2):
            try:
                elapsed_value = float(row["elapsed_s"])
                action_value = [float(row[name]) for name in ACTION_COLUMNS]
                index_value = int(row.get("sample_index") or (row_number - 2))
                host_text = row.get("host_time_s")
                host_value = float(host_text) if host_text not in (None, "") else np.nan
            except (TypeError, ValueError) as exc:
                raise ReferenceSignalError(
                    f"invalid numeric data at {source}:{row_number}"
                ) from exc
            if not np.isfinite(elapsed_value) or not np.all(np.isfinite(action_value)):
                raise ReferenceSignalError(
                    f"non-finite trajectory data at {source}:{row_number}"
                )
            gripper = action_value[6]
            if gripper < -1.0 or gripper > 1.0:
                raise ReferenceSignalError(
                    f"raw gripper at {source}:{row_number} is {gripper:g}; expected [-1,1]"
                )
            if require_teach_active:
                try:
                    teach_active = int(row["teach_active_0_or_1"])
                except (TypeError, ValueError) as exc:
                    raise ReferenceSignalError(
                        f"invalid teach_active_0_or_1 at {source}:{row_number}"
                    ) from exc
                if teach_active != 1:
                    raise ReferenceSignalError(
                        "Teach reference contains a non-Teach/hold row at "
                        f"{source}:{row_number}; every exported row must have "
                        "teach_active_0_or_1=1"
                    )
            if not np.isfinite(host_value):
                host_available = False
            elapsed.append(elapsed_value)
            host_times.append(host_value)
            actions.append(action_value)
            indices.append(index_value)
    if len(elapsed) < 2:
        raise ReferenceSignalError("reference trajectory requires at least two samples")
    elapsed_array = np.asarray(elapsed, dtype=np.float64)
    host_array = np.asarray(host_times, dtype=np.float64)
    action_array = np.asarray(actions, dtype=np.float32)
    index_array = np.asarray(indices, dtype=np.int64)
    order = np.argsort(elapsed_array, kind="stable")
    elapsed_array = elapsed_array[order]
    host_array = host_array[order]
    action_array = action_array[order]
    index_array = index_array[order]
    keep = np.concatenate(([True], np.diff(elapsed_array) > 1e-9))
    elapsed_array = elapsed_array[keep]
    host_array = host_array[keep]
    action_array = action_array[keep]
    index_array = index_array[keep]
    if elapsed_array.size < 2 or elapsed_array[-1] <= elapsed_array[0]:
        raise ReferenceSignalError("reference trajectory has no positive time span")
    elapsed_array = elapsed_array - elapsed_array[0]
    return RecordedTrajectory(
        elapsed_s=elapsed_array,
        host_time_s=host_array if host_available else None,
        action=action_array,
        source_index=index_array,
        source_path=source,
    )


def _nearest_indices(source_times: np.ndarray, targets: np.ndarray) -> np.ndarray:
    right = np.searchsorted(source_times, targets, side="left")
    right = np.clip(right, 0, source_times.size - 1)
    left = np.maximum(right - 1, 0)
    use_left = np.abs(targets - source_times[left]) <= np.abs(
        source_times[right] - targets
    )
    return np.where(use_left, left, right).astype(np.int64)


def resample_trajectory(
    recorded: RecordedTrajectory,
    policy_hz: float = 15.0,
) -> ResampledTrajectory:
    """Resample xyz/gripper linearly and intrinsic-XYZ rotations with Slerp."""

    if not np.isfinite(policy_hz) or policy_hz <= 0:
        raise ReferenceSignalError(f"policy_hz must be positive, got {policy_hz!r}")
    step = 1.0 / float(policy_hz)
    duration = float(recorded.elapsed_s[-1])
    targets = np.arange(0.0, duration + step * 0.25, step, dtype=np.float64)
    targets = targets[targets <= duration + 1e-9]
    # Preserve the actual final demonstrated pose.  When duration is not an
    # integer multiple of 1/policy_hz, the last interval is intentionally
    # shorter than the nominal policy period.
    if targets.size == 0 or duration - targets[-1] > 1e-9:
        targets = np.concatenate((targets, np.asarray((duration,), dtype=np.float64)))
    else:
        targets[-1] = duration
    if targets.size < 2:
        targets = np.asarray((0.0, duration), dtype=np.float64)
    result = np.empty((targets.size, 7), dtype=np.float32)
    for dimension in (0, 1, 2, 6):
        result[:, dimension] = np.interp(
            targets,
            recorded.elapsed_s,
            recorded.action[:, dimension],
        )
    try:
        from scipy.spatial.transform import Rotation, Slerp
    except ImportError as exc:
        raise ReferenceSignalError(
            "rotation-safe reference resampling requires scipy"
        ) from exc
    try:
        rotations = Rotation.from_euler("XYZ", recorded.action[:, 3:6], degrees=False)
        result[:, 3:6] = Slerp(recorded.elapsed_s, rotations)(targets).as_euler(
            "XYZ", degrees=False
        )
    except ValueError as exc:
        raise ReferenceSignalError(f"cannot Slerp reference rotations: {exc}") from exc
    nearest = _nearest_indices(recorded.elapsed_s, targets)
    host_times = (
        np.interp(targets, recorded.elapsed_s, recorded.host_time_s)
        if recorded.host_time_s is not None
        else None
    )
    if result.shape[0] < 2 or not np.all(np.isfinite(result)):
        raise ReferenceSignalError(
            "resampled reference must contain at least two finite samples"
        )
    return ResampledTrajectory(
        elapsed_s=targets,
        host_time_s=host_times,
        action=result,
        source_index=recorded.source_index[nearest],
        source_samples=int(recorded.action.shape[0]),
        duration_s=duration,
    )


def uniformly_select_indices(elapsed_s: Sequence[float], count: int) -> np.ndarray:
    """Select exactly K unique time-uniform indices, including endpoints for K>1."""

    times = np.asarray(elapsed_s, dtype=np.float64).reshape(-1)
    if times.size < 2 or not np.all(np.isfinite(times)) or np.any(np.diff(times) <= 0):
        raise ReferenceSignalError(
            "selection times must be finite and strictly increasing"
        )
    if isinstance(count, bool) or int(count) != count:
        raise ReferenceSignalError(f"num_points must be an integer, got {count!r}")
    count = int(count)
    if count < 1 or count > times.size:
        raise ReferenceSignalError(
            f"num_points must satisfy 1 <= K <= T={times.size}, got {count}"
        )
    if count == 1:
        return np.asarray((times.size - 1,), dtype=np.int64)
    target_times = np.linspace(times[0], times[-1], count, dtype=np.float64)
    selected = np.empty(count, dtype=np.int64)
    selected[0], selected[-1] = 0, times.size - 1
    previous = 0
    for point in range(1, count - 1):
        lower = previous + 1
        upper = times.size - (count - point)
        candidates = times[lower : upper + 1]
        nearest = int(np.argmin(np.abs(candidates - target_times[point]))) + lower
        selected[point] = nearest
        previous = nearest
    if np.unique(selected).size != count or np.any(np.diff(selected) <= 0):
        raise AssertionError(f"internal uniform-selection failure: {selected.tolist()}")
    return selected


def _write_npz_atomic(path: Path, **arrays: Any) -> None:
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        with temporary.open("wb") as stream:
            np.savez_compressed(stream, **arrays)
        temporary.replace(path)
    finally:
        if temporary.exists():
            temporary.unlink()


def _write_json_atomic(path: Path, payload: Mapping[str, Any]) -> None:
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        temporary.write_text(
            json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        temporary.replace(path)
    finally:
        if temporary.exists():
            temporary.unlink()


def _write_master_csv(
    path: Path, master: ResampledTrajectory, progress: np.ndarray
) -> None:
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    fields = (
        "sample_index",
        "source_sample_index",
        "host_time_s",
        "elapsed_s",
        "reference_progress",
        *ACTION_COLUMNS,
    )
    try:
        with temporary.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(fields)
            for index in range(master.action.shape[0]):
                host = (
                    ""
                    if master.host_time_s is None
                    else f"{master.host_time_s[index]:.9f}"
                )
                writer.writerow(
                    (
                        index,
                        int(master.source_index[index]),
                        host,
                        f"{master.elapsed_s[index]:.9f}",
                        f"{progress[index]:.9f}",
                        *(f"{value:.9f}" for value in master.action[index]),
                    )
                )
        temporary.replace(path)
    finally:
        if temporary.exists():
            temporary.unlink()


def _existing_metadata(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ReferenceSignalError(
            f"cannot read existing metadata {path}: {exc}"
        ) from exc
    if not isinstance(payload, dict):
        raise ReferenceSignalError(f"existing metadata must be a JSON object: {path}")
    return payload


def generate_reference_artifacts(
    recording_csv: str | Path,
    *,
    signal_type: str,
    action_normalization: ActionNormalization | str | Path,
    num_points: int | None = None,
    policy_hz: float = 15.0,
    session_dir: str | Path | None = None,
    require_teach_active: bool = False,
) -> ReferenceArtifacts:
    """Generate master/compact/control/MAS files and reference-status metadata."""

    signal = canonical_signal_type(signal_type)
    if signal in POINT_SIGNALS:
        if num_points is None:
            raise ReferenceSignalError(f"{signal} requires num_points")
        if (
            isinstance(num_points, bool)
            or int(num_points) != num_points
            or int(num_points) < 1
        ):
            raise ReferenceSignalError(
                f"num_points must be a positive integer, got {num_points!r}"
            )
        point_count: int | None = int(num_points)
    else:
        if num_points is not None:
            raise ReferenceSignalError(
                f"{signal} is a flow and does not accept num_points"
            )
        point_count = None
    normalizer = (
        action_normalization
        if isinstance(action_normalization, ActionNormalization)
        else load_action_normalization(action_normalization)
    )
    source_path = Path(recording_csv).expanduser().resolve()
    source_digest_before = file_sha256(source_path)
    recorded = read_recorded_trajectory(
        recording_csv,
        require_teach_active=require_teach_active,
    )
    source_digest_after = file_sha256(source_path)
    if source_digest_before != source_digest_after:
        raise ReferenceSignalError(
            "recording CSV changed while the reference was being validated; retry "
            "from an immutable Teach recording"
        )
    master = resample_trajectory(recorded, policy_hz=policy_hz)
    total = master.action.shape[0]
    progress = np.linspace(0.0, 1.0, total, dtype=np.float32)
    if signal in POINT_SIGNALS:
        assert point_count is not None
        selected = uniformly_select_indices(master.elapsed_s, point_count)
        compact_indices = selected
    else:
        selected = np.empty((0,), dtype=np.int64)
        compact_indices = np.arange(total, dtype=np.int64)
    dimensions = np.asarray(SIGNAL_DIMENSIONS[signal], dtype=np.int64)
    compact = master.action[np.ix_(compact_indices, dimensions)].astype(
        np.float32, copy=False
    )

    action_mask = np.zeros((total, 7), dtype=np.float32)
    if signal in POINT_SIGNALS:
        action_mask[np.ix_(selected, dimensions)] = 1.0
    else:
        action_mask[:, dimensions] = 1.0
    normalized = normalizer.normalize(master.action)
    control_value = (normalized * action_mask).astype(np.float32, copy=False)
    mas_value = np.concatenate((control_value, progress[:, None]), axis=1).astype(
        np.float32
    )
    mas_mask = np.concatenate((action_mask, progress[:, None]), axis=1).astype(
        np.float32
    )

    if mas_value.shape != (total, 8) or mas_mask.shape != (total, 8):
        raise AssertionError("internal MAS shape error")
    if not np.all(np.isfinite(mas_value)) or not np.all(np.isfinite(mas_mask)):
        raise ReferenceSignalError("MAS contains NaN or Inf")
    if not np.array_equal(
        np.unique(action_mask), np.asarray((0.0, 1.0), dtype=np.float32)
    ):
        # A valid mask can be all ones for 7D flow, so accept either binary subset.
        if not set(np.unique(action_mask).tolist()).issubset({0.0, 1.0}):
            raise AssertionError("internal non-binary action mask")
    if np.any(control_value[action_mask == 0] != 0):
        raise AssertionError("masked control-reference values must be exactly zero")
    if not (
        np.array_equal(mas_value[:, 7], progress)
        and np.array_equal(mas_mask[:, 7], progress)
        and progress[0] == 0.0
        and progress[-1] == 1.0
        and np.all(np.diff(progress) > 0)
    ):
        raise AssertionError("internal reference-progress contract error")

    output_dir = (
        Path(session_dir).expanduser().resolve()
        if session_dir is not None
        else recorded.source_path.parent
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    master_path = output_dir / "master_7d.csv"
    compact_path = output_dir / "compact_signal.npz"
    control_path = output_dir / "control_reference.npz"
    mas_path = output_dir / "mas_reference.npz"
    metadata_path = output_dir / "metadata.json"

    metadata = _existing_metadata(metadata_path)
    metadata.update(
        {
            "schema_version": 1,
            "updated_at": datetime.now(tz=timezone.utc).isoformat(),
            "reference_status": "incomplete",
            "reference_error": None,
            # Never carry artifact bindings across a regeneration attempt.
            # The complete digest set is installed only after every output
            # below has been atomically replaced and successfully hashed.
            "artifact_digests": None,
            # A newly generated reference invalidates any Replay result that
            # may remain in a reused directory.  Only the explicit post-Teach
            # confirmation/execution path may promote this status again.
            "replay_status": "declined",
            "replay_error": None,
            "replay": None,
            "source_recording_csv": str(recorded.source_path),
            "source_recording_sha256": source_digest_after,
            "source_recording_sha256_algorithm": SOURCE_FILE_DIGEST_ALGORITHM,
            "recording_metadata_file": (
                recorded.source_path.with_suffix(".metadata.json").name
                if recorded.source_path.with_suffix(".metadata.json").is_file()
                else None
            ),
            "signal_type": signal,
            "num_points": point_count,
            "signal_dimensions": [
                ACTION_DIMENSION_NAMES[index] for index in dimensions
            ],
            "coordinate_frame": "robot_base_action_xyz",
            "flow_semantics": "dense_absolute_trajectory"
            if signal in FLOW_SIGNALS
            else None,
            "point_selection": "elapsed_s_uniform_endpoints"
            if signal in POINT_SIGNALS
            else None,
            "source_samples": master.source_samples,
            "resampled_samples": total,
            "duration_s": master.duration_s,
            "policy_hz": float(policy_hz),
            "master_action_format": list(ACTION_DIMENSION_NAMES),
            "action_normalization": normalizer.metadata(),
            "progress": {
                "definition": "linspace(0,1,T)",
                "samples": total,
                "stored_raw_0_to_1": True,
                "mas_value_column": 7,
                "mas_mask_column": 7,
            },
            "outputs": {
                "master_7d": master_path.name,
                "compact_signal": compact_path.name,
                "control_reference": control_path.name,
                "mas_reference": mas_path.name,
            },
        }
    )
    _write_json_atomic(metadata_path, metadata)
    common = {
        "signal_type": np.asarray(signal),
        "elapsed_s": master.elapsed_s.astype(np.float64),
        "host_time_s": (
            master.host_time_s.astype(np.float64)
            if master.host_time_s is not None
            else np.empty((0,), dtype=np.float64)
        ),
        "progress": progress,
        "action_dimension_names": np.asarray(ACTION_DIMENSION_NAMES),
        "action_norm_fingerprint": np.asarray(normalizer.fingerprint),
        "action_norm_fingerprint_algorithm": np.asarray(FINGERPRINT_ALGORITHM),
        "fingerprint_algorithm": np.asarray(FINGERPRINT_ALGORITHM),
    }
    try:
        _write_master_csv(master_path, master, progress)
        _write_npz_atomic(
            compact_path,
            value=compact,
            master_index=compact_indices,
            selected_index=compact_indices,
            source_index=master.source_index[compact_indices],
            elapsed_s=master.elapsed_s[compact_indices].astype(np.float64),
            host_time_s=(
                master.host_time_s[compact_indices].astype(np.float64)
                if master.host_time_s is not None
                else np.empty((0,), dtype=np.float64)
            ),
            progress=progress[compact_indices],
            dimension_names=np.asarray(
                [ACTION_DIMENSION_NAMES[index] for index in dimensions]
            ),
            signal_type=np.asarray(signal),
            coordinate_frame=np.asarray("robot_base_action_xyz"),
        )
        _write_npz_atomic(
            control_path,
            value=control_value,
            mask=action_mask,
            selected_index=selected,
            **common,
        )
        _write_npz_atomic(
            mas_path,
            value=mas_value,
            mask=mas_mask,
            selected_index=selected,
            **common,
        )
        metadata["artifact_digests"] = {
            "algorithm": SOURCE_FILE_DIGEST_ALGORITHM,
            master_path.name: file_sha256(master_path),
            compact_path.name: file_sha256(compact_path),
            control_path.name: file_sha256(control_path),
            mas_path.name: file_sha256(mas_path),
        }
    except BaseException as exc:
        metadata["updated_at"] = datetime.now(tz=timezone.utc).isoformat()
        metadata["reference_status"] = "incomplete"
        metadata["reference_error"] = f"{type(exc).__name__}: {exc}"
        metadata["artifact_digests"] = None
        _write_json_atomic(metadata_path, metadata)
        raise
    metadata["updated_at"] = datetime.now(tz=timezone.utc).isoformat()
    metadata["reference_status"] = "complete"
    metadata["reference_error"] = None
    _write_json_atomic(metadata_path, metadata)
    return ReferenceArtifacts(
        session_dir=output_dir,
        master_csv=master_path,
        compact_npz=compact_path,
        control_npz=control_path,
        mas_npz=mas_path,
        metadata_json=metadata_path,
        samples=total,
        action_norm_fingerprint=normalizer.fingerprint,
        source_recording_sha256=source_digest_after,
    )
