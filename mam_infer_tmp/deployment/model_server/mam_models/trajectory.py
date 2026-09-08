"""Load recorder MAS trajectories and exact training q01/q99 action stats."""

from __future__ import annotations

import csv
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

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

ACTION_NORM_FINGERPRINT_ALGORITHM = "sha256-canonical-json-v1"
ARTIFACT_DIGEST_ALGORITHM = "sha256-file-v1"
MODEL_READY_REFERENCE_NAME = "mas_reference.npz"
MASTER_REFERENCE_NAME = "master_7d.csv"
SESSION_METADATA_NAME = "metadata.json"

ACTION_DIMENSION_NAMES = ("x", "y", "z", "rx", "ry", "rz", "gripper")
SIGNAL_ACTION_DIMENSIONS = {
    "3d_point": (0, 1, 2),
    "pose": tuple(range(7)),
    "3d_flow": (0, 1, 2),
    "7d_flow": tuple(range(7)),
    "2d_point": (0, 1),
    "2d_flow": (0, 1),
}
POINT_SIGNAL_TYPES = frozenset(("3d_point", "pose", "2d_point"))


@dataclass(frozen=True)
class ActionNormalizer:
    """Training-compatible q99 normalizer for the first six action dimensions."""

    minimum: np.ndarray
    maximum: np.ndarray
    normalized_dims: int
    source: str

    def normalize(self, action: np.ndarray) -> np.ndarray:
        action = np.asarray(action, dtype=np.float32).copy()
        if action.shape[-1] != 7:
            raise ValueError(f"expected seven-dimensional action, got {action.shape}")
        dims = min(self.normalized_dims, action.shape[-1])
        scale = self.maximum[:dims] - self.minimum[:dims]
        if np.any(scale <= 1e-8):
            raise ValueError("action q01/q99 range contains a zero-width dimension")
        clipped = np.clip(action[..., :dims], self.minimum[:dims], self.maximum[:dims])
        action[..., :dims] = 2.0 * (clipped - self.minimum[:dims]) / scale - 1.0
        return action

    def denormalize(self, action: np.ndarray) -> np.ndarray:
        action = np.asarray(action, dtype=np.float32).copy()
        dims = min(self.normalized_dims, action.shape[-1])
        action[..., :dims] = self.minimum[:dims] + 0.5 * (
            action[..., :dims] + 1.0
        ) * (self.maximum[:dims] - self.minimum[:dims])
        return action


def action_normalizer_fingerprint(normalizer: ActionNormalizer) -> str:
    """Return a stable fingerprint of the q01/q99 normalization contract.

    Values are first represented as float32 because that is the precision used
    by both training normalization and inference.  Keeping this function here
    gives the recorder/exporter and server one canonical implementation.
    """

    payload = {
        "normalized_action_dims": list(range(normalizer.normalized_dims)),
        "q01": [
            float(value)
            for value in np.asarray(normalizer.minimum, dtype=np.float32)
        ],
        "q99": [
            float(value)
            for value in np.asarray(normalizer.maximum, dtype=np.float32)
        ],
    }
    canonical = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def _as_vector(value: Any, field: str) -> np.ndarray:
    vector = np.asarray(value, dtype=np.float32).reshape(-1)
    if vector.size == 0 or not np.all(np.isfinite(vector)):
        raise ValueError(f"invalid {field}: {value!r}")
    return vector


def _find_json_stats(data: dict[str, Any]) -> tuple[np.ndarray, np.ndarray, int] | None:
    # Match the recorder/exporter's precedence exactly.  LeRobot stats files
    # may contain unrelated top-level observation quantiles as well as the
    # nested action contract; the nested action statistics are authoritative.
    candidates: list[dict[str, Any]] = []
    action = data.get("action")
    if isinstance(action, dict):
        candidates.append(action)
    candidates.append(data)
    for key in ("norm_stats", "stats", "meta"):
        child = data.get(key)
        if isinstance(child, dict):
            if isinstance(child.get("action"), dict):
                candidates.append(child["action"])
            candidates.append(child)
    for item in candidates:
        # A LeRobot stats.json contains both true extrema and q01/q99.  Training
        # uses q99 normalization, so the quantiles must take precedence.
        minimum = item.get("q01")
        maximum = item.get("q99")
        if minimum is None or maximum is None:
            # Compatibility for explicitly q99-tagged artifacts that store
            # quantile bounds under the historical action_min/action_max names.
            # Untagged true extrema are intentionally never accepted.
            mode = item.get("normalization_mode", data.get("normalization_mode"))
            if mode == "q99":
                minimum = item.get("action_min")
                maximum = item.get("action_max")
        if minimum is None or maximum is None:
            continue
        mins = _as_vector(minimum, "action q01")
        maxs = _as_vector(maximum, "action q99")
        dims_value = item.get("normalized_action_dims", data.get("normalized_action_dims"))
        if isinstance(dims_value, (list, tuple)):
            if list(dims_value) != list(range(len(dims_value))):
                raise ValueError(
                    f"unsupported normalized_action_dims: {list(dims_value)}"
                )
            dims = len(dims_value)
        elif dims_value is None:
            dims = min(6, mins.size)
        else:
            dims = int(dims_value)
        return mins, maxs, dims
    return None


def load_action_normalizer(path: str | Path) -> ActionNormalizer:
    path = Path(path).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"action normalization file does not exist: {path}")
    if path.suffix.lower() in {".h5", ".hdf5"}:
        try:
            import h5py
        except ImportError as exc:
            raise ImportError("loading action stats from HDF5 requires h5py") from exc
        with h5py.File(path, "r") as handle:
            if "meta/action_q01" in handle and "meta/action_q99" in handle:
                mins = _as_vector(handle["meta/action_q01"][...], "meta/action_q01")
                maxs = _as_vector(handle["meta/action_q99"][...], "meta/action_q99")
            elif "meta/action_min" in handle and "meta/action_max" in handle:
                if "meta/action_robust_margin" not in handle:
                    raise ValueError(
                        f"{path} only has ambiguous action_min/action_max fields; "
                        "q99 inference requires action_q01/action_q99 or "
                        "action_robust_margin=0.01"
                    )
                margin = float(handle["meta/action_robust_margin"][()])
                if not np.isclose(margin, 0.01, rtol=0.0, atol=1e-6):
                    raise ValueError(
                        f"{path} uses action_robust_margin={margin:g}, but q99 "
                        "inference requires 0.01"
                    )
                # preprocess_franka.py historically stored q01/q99 under these
                # names.  The 0.01 metadata above makes that alias unambiguous.
                mins = _as_vector(handle["meta/action_min"][...], "meta/action_min (q01)")
                maxs = _as_vector(handle["meta/action_max"][...], "meta/action_max (q99)")
            else:
                raise KeyError(f"{path} has no action q01/q99 statistics")
            if "meta/normalized_action_dims" in handle:
                normalized_dims = np.asarray(
                    handle["meta/normalized_action_dims"][...], dtype=np.int32
                ).reshape(-1)
                if not np.array_equal(
                    normalized_dims, np.arange(normalized_dims.size, dtype=np.int32)
                ):
                    raise ValueError(
                        f"unsupported normalized_action_dims: {normalized_dims.tolist()}"
                    )
                dims = int(normalized_dims.size)
            else:
                dims = int(handle["meta"].attrs.get("normalized_action_dims", min(6, mins.size)))
    else:
        with path.open("r", encoding="utf-8") as stream:
            data = json.load(stream)
        if not isinstance(data, dict) or (stats := _find_json_stats(data)) is None:
            raise ValueError(f"cannot find action q01/q99 statistics in {path}")
        mins, maxs, dims = stats
    if mins.shape != maxs.shape or mins.size < 6 or dims > mins.size:
        raise ValueError(
            f"invalid action q01/q99 shapes/dims: "
            f"q01={mins.shape}, q99={maxs.shape}, dims={dims}"
        )
    if dims != 6:
        raise ValueError(
            "real Franka action normalization must cover exactly dimensions "
            f"[0,1,2,3,4,5], got {list(range(max(dims, 0)))}"
        )
    if np.any(maxs[:6] - mins[:6] <= np.float32(1e-8)):
        raise ValueError("action q01/q99 range contains a zero-width first-six dimension")
    return ActionNormalizer(mins, maxs, dims, str(path))


def resolve_trajectory_csv(path: str | Path) -> Path:
    """Resolve a raw reference CSV without confusing auxiliary CSV files.

    New sessions always use the explicit ``master_7d.csv`` name.  The
    ``session.csv`` branch preserves the default name produced by the legacy
    recorder.  The final single-file fallback is only for old sessions whose
    recorder output was given a custom filename.
    """

    path = Path(path).expanduser().resolve()
    if path.is_file():
        if path.suffix.lower() != ".csv":
            raise ValueError(f"expected a CSV trajectory, got {path}")
        return path
    if not path.is_dir():
        raise FileNotFoundError(f"MAS recorder path does not exist: {path}")

    master = path / MASTER_REFERENCE_NAME
    if master.is_file():
        return master
    legacy_default = path / "session.csv"
    if legacy_default.is_file():
        return legacy_default
    matches = sorted(path.glob("*.csv"))
    if len(matches) != 1:
        raise ValueError(
            f"cannot identify a legacy trajectory CSV in {path}; expected "
            f"{MASTER_REFERENCE_NAME}, session.csv, or one unambiguous CSV, "
            f"found {len(matches)} CSV files"
        )
    return matches[0]


def _load_session_metadata(directory: Path) -> tuple[dict[str, Any] | None, Path]:
    metadata_path = directory / SESSION_METADATA_NAME
    if not metadata_path.exists():
        return None, metadata_path
    if not metadata_path.is_file():
        raise ValueError(f"session metadata is not a regular file: {metadata_path}")
    try:
        with metadata_path.open("r", encoding="utf-8") as stream:
            metadata = json.load(stream)
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"cannot read session metadata {metadata_path}: {exc}") from exc
    if not isinstance(metadata, dict):
        raise ValueError(f"session metadata must be a JSON object: {metadata_path}")
    return metadata, metadata_path


def _require_complete_reference(
    metadata: dict[str, Any] | None,
    metadata_path: Path,
    *,
    required: bool,
) -> str | None:
    if metadata is None:
        if required:
            raise ValueError(
                f"session reference requires metadata: {metadata_path}"
            )
        return None
    status = metadata.get("reference_status")
    if status is None:
        if required:
            raise ValueError(f"{metadata_path} has no reference_status")
        return None
    if status != "complete":
        raise ValueError(
            f"reference is not loadable: {metadata_path} has "
            f"reference_status={status!r}, expected 'complete'"
        )
    return status


def _fingerprint_text(value: np.ndarray, *, field: str) -> str:
    array = np.asarray(value)
    if array.dtype.kind not in {"U", "S"} or array.size != 1:
        raise ValueError(f"{field} must be one UTF-8 string scalar")
    item = array.reshape(-1)[0]
    if isinstance(item, bytes):
        try:
            result = item.decode("ascii")
        except UnicodeDecodeError as exc:
            raise ValueError(f"{field} must contain ASCII hexadecimal text") from exc
    else:
        result = str(item)
    result = result.lower()
    if len(result) != 64 or any(character not in "0123456789abcdef" for character in result):
        raise ValueError(f"{field} must be a 64-character SHA-256 hexadecimal digest")
    return result


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _require_artifact_digest(
    metadata: dict[str, Any], metadata_path: Path, artifact_path: Path
) -> str:
    digests = metadata.get("artifact_digests")
    if not isinstance(digests, dict):
        raise ValueError(f"{metadata_path} has no artifact_digests object")
    algorithm = digests.get("algorithm")
    if algorithm != ARTIFACT_DIGEST_ALGORITHM:
        raise ValueError(
            f"{metadata_path} uses unsupported artifact digest algorithm "
            f"{algorithm!r}"
        )
    declared = _fingerprint_text(
        np.asarray(digests.get(artifact_path.name)),
        field=f"{metadata_path}:artifact_digests.{artifact_path.name}",
    )
    try:
        actual = _file_sha256(artifact_path)
    except OSError as exc:
        raise ValueError(f"cannot hash reference artifact {artifact_path}: {exc}") from exc
    if actual != declared:
        raise ValueError(
            f"artifact digest mismatch for {artifact_path}: metadata declares "
            f"{declared}, file is {actual}"
        )
    return declared


def _string_scalar(value: np.ndarray, *, field: str) -> str:
    array = np.asarray(value)
    if array.dtype.kind not in {"U", "S"} or array.size != 1:
        raise ValueError(f"{field} must be one string scalar")
    item = array.reshape(-1)[0]
    if isinstance(item, bytes):
        try:
            return item.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise ValueError(f"{field} must contain UTF-8 text") from exc
    return str(item)


def _metadata_action_fingerprint(
    metadata: dict[str, Any], metadata_path: Path
) -> str:
    action_metadata = metadata.get("action_normalization")
    if not isinstance(action_metadata, dict):
        raise ValueError(f"{metadata_path} has no action_normalization object")
    if action_metadata.get("mode") != "q99":
        raise ValueError(f"{metadata_path} action normalization mode must be 'q99'")
    algorithm = action_metadata.get("fingerprint_algorithm")
    if algorithm != ACTION_NORM_FINGERPRINT_ALGORITHM:
        raise ValueError(
            f"{metadata_path} uses unsupported action normalization fingerprint "
            f"algorithm {algorithm!r}"
        )
    declared = _fingerprint_text(
        np.asarray(action_metadata.get("fingerprint")),
        field=f"{metadata_path}:action_normalization.fingerprint",
    )

    try:
        minimum = _as_vector(action_metadata["q01"], "metadata action q01")
        maximum = _as_vector(action_metadata["q99"], "metadata action q99")
        normalized_dims = action_metadata["normalized_action_dims"]
    except KeyError as exc:
        raise ValueError(
            f"{metadata_path} action_normalization is missing {exc.args[0]!r}"
        ) from exc
    if normalized_dims != list(range(6)):
        raise ValueError(
            f"{metadata_path} normalized_action_dims must be exactly [0,1,2,3,4,5]"
        )
    if minimum.shape != maximum.shape or minimum.size < 6:
        raise ValueError(f"{metadata_path} contains invalid action q01/q99 statistics")
    if np.any(maximum[:6] - minimum[:6] <= np.float32(1e-8)):
        raise ValueError(
            f"{metadata_path} action q01/q99 contains a zero-width first-six dimension"
        )
    metadata_normalizer = ActionNormalizer(
        minimum=minimum,
        maximum=maximum,
        normalized_dims=len(normalized_dims),
        source=str(metadata_path),
    )
    computed = action_normalizer_fingerprint(metadata_normalizer)
    if declared != computed:
        raise ValueError(
            f"{metadata_path} action normalization fingerprint does not match its q01/q99 content"
        )
    return declared


def _require_runtime_action_fingerprint(
    metadata: dict[str, Any],
    metadata_path: Path,
    normalizer: ActionNormalizer,
) -> str:
    metadata_fingerprint = _metadata_action_fingerprint(metadata, metadata_path)
    runtime_fingerprint = action_normalizer_fingerprint(normalizer)
    if metadata_fingerprint != runtime_fingerprint:
        raise ValueError(
            "action normalization fingerprint mismatch: reference was built with "
            f"{metadata_fingerprint}, runtime ACTION_NORM is {runtime_fingerprint} "
            f"({normalizer.source})"
        )
    return runtime_fingerprint


def _require_metadata_policy_hz(
    metadata: dict[str, Any], metadata_path: Path, policy_hz: float
) -> float:
    metadata_policy_hz = metadata.get("policy_hz")
    if isinstance(metadata_policy_hz, bool):
        raise ValueError(f"{metadata_path} policy_hz must be a positive number")
    try:
        metadata_policy_hz = float(metadata_policy_hz)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"{metadata_path} policy_hz must be a positive number"
        ) from exc
    if not np.isfinite(metadata_policy_hz) or metadata_policy_hz <= 0:
        raise ValueError(f"{metadata_path} policy_hz must be a positive number")
    if not np.isclose(metadata_policy_hz, policy_hz, rtol=0.0, atol=1e-9):
        raise ValueError(
            f"reference policy_hz mismatch: {metadata_path} has "
            f"{metadata_policy_hz:g}, runtime requested {policy_hz:g}"
        )
    return metadata_policy_hz


def _uniformly_select_indices(elapsed_s: np.ndarray, count: int) -> np.ndarray:
    """Mirror the recorder's elapsed-time uniform point-selection contract."""

    total = elapsed_s.size
    if count < 1 or count > total:
        raise ValueError(f"num_points must satisfy 1 <= K <= T={total}, got {count}")
    if count == 1:
        return np.asarray((total - 1,), dtype=np.int64)
    targets = np.linspace(elapsed_s[0], elapsed_s[-1], count, dtype=np.float64)
    selected = np.empty(count, dtype=np.int64)
    selected[0], selected[-1] = 0, total - 1
    previous = 0
    for point in range(1, count - 1):
        lower = previous + 1
        upper = total - (count - point)
        candidates = elapsed_s[lower : upper + 1]
        selected[point] = (
            int(np.argmin(np.abs(candidates - targets[point]))) + lower
        )
        previous = int(selected[point])
    return selected


def _metadata_signal_definition(
    metadata: dict[str, Any], metadata_path: Path
) -> tuple[str, tuple[int, ...], int | None]:
    signal_type = metadata.get("signal_type")
    if signal_type not in SIGNAL_ACTION_DIMENSIONS:
        raise ValueError(
            f"{metadata_path} has unsupported signal_type={signal_type!r}"
        )
    dimensions = SIGNAL_ACTION_DIMENSIONS[signal_type]
    expected_names = [ACTION_DIMENSION_NAMES[index] for index in dimensions]
    if metadata.get("signal_dimensions") != expected_names:
        raise ValueError(
            f"{metadata_path} signal_dimensions does not match signal_type "
            f"{signal_type!r}; expected {expected_names}"
        )
    if "num_points" not in metadata:
        raise ValueError(f"{metadata_path} has no num_points")
    num_points = metadata["num_points"]
    if signal_type in POINT_SIGNAL_TYPES:
        if (
            isinstance(num_points, bool)
            or not isinstance(num_points, int)
            or num_points < 1
        ):
            raise ValueError(
                f"{metadata_path} {signal_type} requires a positive integer num_points"
            )
    elif num_points is not None:
        raise ValueError(
            f"{metadata_path} {signal_type} is a flow and requires num_points=null"
        )
    return signal_type, dimensions, num_points


def _validate_signal_mask(
    *,
    reference: np.ndarray,
    action_mask: np.ndarray,
    selected_index: np.ndarray,
    elapsed_s: np.ndarray,
    metadata: dict[str, Any],
    metadata_path: Path,
    artifact_signal_type: str,
    npz_path: Path,
) -> None:
    signal_type, dimensions, num_points = _metadata_signal_definition(
        metadata, metadata_path
    )
    if artifact_signal_type != signal_type:
        raise ValueError(
            f"{npz_path} signal_type={artifact_signal_type!r} does not match "
            f"{metadata_path} signal_type={signal_type!r}"
        )
    if selected_index.dtype != np.int64 or selected_index.ndim != 1:
        raise ValueError(
            f"{npz_path} selected_index must be a one-dimensional int64 array"
        )
    total = reference.shape[0]
    if elapsed_s.dtype != np.float64 or elapsed_s.shape != (total,):
        raise ValueError(
            f"{npz_path} elapsed_s must be a float64 array with shape [{total}]"
        )
    if (
        not np.all(np.isfinite(elapsed_s))
        or not np.isclose(elapsed_s[0], 0.0, rtol=0.0, atol=1e-9)
        or np.any(np.diff(elapsed_s) <= 0.0)
    ):
        raise ValueError(
            f"{npz_path} elapsed_s must start at zero and be finite, strictly increasing"
        )
    if selected_index.size and (
        np.any(selected_index < 0)
        or np.any(selected_index >= total)
        or np.any(np.diff(selected_index) <= 0)
    ):
        raise ValueError(
            f"{npz_path} selected_index must contain sorted, unique in-range indices"
        )

    expected_mask = np.zeros((total, 7), dtype=np.float32)
    if signal_type in POINT_SIGNAL_TYPES:
        assert num_points is not None
        if num_points > total or selected_index.size != num_points:
            raise ValueError(
                f"{npz_path} selected_index size {selected_index.size} does not "
                f"match num_points={num_points} for T={total}"
            )
        if num_points == 1:
            if selected_index[0] != total - 1:
                raise ValueError(
                    f"{npz_path} a one-point signal must select the final index"
                )
        elif selected_index[0] != 0 or selected_index[-1] != total - 1:
            raise ValueError(
                f"{npz_path} a multi-point signal must include first and final indices"
            )
        expected_selected = _uniformly_select_indices(elapsed_s, num_points)
        if not np.array_equal(selected_index, expected_selected):
            raise ValueError(
                f"{npz_path} selected_index is not the required elapsed_s-uniform "
                f"selection; expected {expected_selected.tolist()}"
            )
        expected_mask[np.ix_(selected_index, dimensions)] = 1.0
    else:
        if selected_index.size:
            raise ValueError(f"{npz_path} a flow signal requires empty selected_index")
        expected_mask[:, dimensions] = 1.0
    if not np.array_equal(action_mask, expected_mask):
        raise ValueError(
            f"{npz_path} action mask does not match {signal_type} signal semantics"
        )

    kept_values = reference[:, :7][expected_mask == 1.0]
    tolerance = np.float32(1e-6)
    if np.any(kept_values < -1.0 - tolerance) or np.any(
        kept_values > 1.0 + tolerance
    ):
        raise ValueError(
            f"{npz_path} kept normalized action values must lie in [-1,1]"
        )


def _validate_model_ready_reference(
    npz_path: Path,
    metadata: dict[str, Any] | None,
    metadata_path: Path,
    normalizer: ActionNormalizer,
    policy_hz: float,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    status = _require_complete_reference(
        metadata, metadata_path, required=True
    )
    assert metadata is not None  # narrowed by the required check above
    expected_artifact_digest = _require_artifact_digest(
        metadata, metadata_path, npz_path
    )
    runtime_fingerprint = _require_runtime_action_fingerprint(
        metadata, metadata_path, normalizer
    )
    metadata_fingerprint = runtime_fingerprint

    _require_metadata_policy_hz(metadata, metadata_path, policy_hz)

    try:
        with np.load(npz_path, allow_pickle=False) as archive:
            required_arrays = (
                "value",
                "mask",
                "progress",
                "elapsed_s",
                "selected_index",
                "signal_type",
                "action_norm_fingerprint",
                "action_norm_fingerprint_algorithm",
            )
            missing = [key for key in required_arrays if key not in archive]
            if missing:
                raise ValueError(f"{npz_path} is missing required arrays {missing}")
            reference = np.asarray(archive["value"])
            reference_mask = np.asarray(archive["mask"])
            progress = np.asarray(archive["progress"])
            elapsed_s = np.asarray(archive["elapsed_s"])
            selected_index = np.asarray(archive["selected_index"])
            artifact_signal_type = _string_scalar(
                archive["signal_type"], field=f"{npz_path}:signal_type"
            )
            artifact_fingerprint = _fingerprint_text(
                archive["action_norm_fingerprint"],
                field=f"{npz_path}:action_norm_fingerprint",
            )
            artifact_algorithm = _string_scalar(
                archive["action_norm_fingerprint_algorithm"],
                field=f"{npz_path}:action_norm_fingerprint_algorithm",
            )
            if artifact_algorithm != ACTION_NORM_FINGERPRINT_ALGORITHM:
                raise ValueError(
                    f"{npz_path} uses unsupported fingerprint algorithm "
                    f"{artifact_algorithm!r}"
                )
    except (OSError, EOFError) as exc:
        raise ValueError(f"cannot read model-ready reference {npz_path}: {exc}") from exc
    try:
        digest_after_load = _file_sha256(npz_path)
    except OSError as exc:
        raise ValueError(f"cannot re-hash reference artifact {npz_path}: {exc}") from exc
    if digest_after_load != expected_artifact_digest:
        raise ValueError(f"reference artifact changed while it was read: {npz_path}")

    if artifact_fingerprint != metadata_fingerprint:
        raise ValueError(
            f"{npz_path} action normalization fingerprint does not match {metadata_path}"
        )
    if reference.dtype != np.float32 or reference_mask.dtype != np.float32:
        raise ValueError(f"{npz_path} value and mask must both have dtype float32")
    if progress.dtype != np.float32:
        raise ValueError(f"{npz_path} progress must have dtype float32")
    if reference.ndim != 2 or reference.shape[1:] != (8,) or reference.shape[0] < 2:
        raise ValueError(f"{npz_path} value must have shape [T,8] with T >= 2")
    if reference_mask.shape != reference.shape:
        raise ValueError(
            f"{npz_path} mask shape {reference_mask.shape} does not match value "
            f"shape {reference.shape}"
        )
    if progress.shape != (reference.shape[0],):
        raise ValueError(
            f"{npz_path} progress must have shape [{reference.shape[0]}], got {progress.shape}"
        )
    if not (
        np.all(np.isfinite(reference))
        and np.all(np.isfinite(reference_mask))
        and np.all(np.isfinite(progress))
    ):
        raise ValueError(f"{npz_path} contains NaN or Inf")

    expected_progress = np.linspace(
        0.0, 1.0, reference.shape[0], dtype=np.float32
    )
    if not np.allclose(progress, expected_progress, rtol=0.0, atol=1e-6):
        raise ValueError(f"{npz_path} progress is not linspace(0,1,T)")
    if not np.allclose(reference[:, 7], progress, rtol=0.0, atol=1e-6):
        raise ValueError(f"{npz_path} value[:,7] does not equal progress")
    if not np.allclose(reference_mask[:, 7], progress, rtol=0.0, atol=1e-6):
        raise ValueError(f"{npz_path} mask[:,7] does not equal progress")

    action_mask = reference_mask[:, :7]
    if not np.all((action_mask == 0.0) | (action_mask == 1.0)):
        raise ValueError(f"{npz_path} action mask must be binary")
    if np.any(reference[:, :7][action_mask == 0.0] != 0.0):
        raise ValueError(f"{npz_path} action value must be zero wherever its mask is zero")
    _validate_signal_mask(
        reference=reference,
        action_mask=action_mask,
        selected_index=selected_index,
        elapsed_s=elapsed_s,
        metadata=metadata,
        metadata_path=metadata_path,
        artifact_signal_type=artifact_signal_type,
        npz_path=npz_path,
    )

    result_metadata = dict(metadata)
    result_metadata.update(
        {
            "reference_status": status,
            "source_type": "mas_reference_npz",
            "mas_reference_path": str(npz_path),
            "metadata_path": str(metadata_path),
            "loaded_samples": int(reference.shape[0]),
            "action_normalizer": normalizer.source,
            "action_norm_fingerprint": runtime_fingerprint,
        }
    )
    # Return owned arrays after the NpzFile/mmap has been closed.
    return reference.copy(), reference_mask.copy(), result_metadata


def _read_csv(path: Path) -> tuple[np.ndarray, np.ndarray]:
    with path.open("r", encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        fields = set(reader.fieldnames or ())
        missing = [name for name in ("elapsed_s", *ACTION_COLUMNS) if name not in fields]
        if missing:
            raise ValueError(
                f"{path} is not a training-aligned get_control_reference CSV; missing {missing}"
            )
        times, actions = [], []
        for row_number, row in enumerate(reader, start=2):
            try:
                time_value = float(row["elapsed_s"])
                action = [float(row[name]) for name in ACTION_COLUMNS]
            except (TypeError, ValueError) as exc:
                raise ValueError(f"invalid numeric data at {path}:{row_number}") from exc
            if not np.isfinite(time_value) or not np.all(np.isfinite(action)):
                raise ValueError(f"non-finite trajectory data at {path}:{row_number}")
            if action[6] < -1.0 or action[6] > 1.0:
                raise ValueError(
                    f"raw gripper at {path}:{row_number} is {action[6]:g}; "
                    "expected [-1,1]"
                )
            times.append(time_value)
            actions.append(action)
    if len(times) < 2:
        raise ValueError(f"MAS trajectory requires at least two samples: {path}")
    times_array = np.asarray(times, dtype=np.float64)
    actions_array = np.asarray(actions, dtype=np.float32)
    order = np.argsort(times_array, kind="stable")
    times_array, actions_array = times_array[order], actions_array[order]
    keep = np.concatenate(([True], np.diff(times_array) > 1e-9))
    times_array, actions_array = times_array[keep], actions_array[keep]
    if times_array.size < 2 or times_array[-1] <= times_array[0]:
        raise ValueError("MAS trajectory has no positive time span")
    return times_array - times_array[0], actions_array


def _resample(times: np.ndarray, actions: np.ndarray, policy_hz: float) -> np.ndarray:
    if policy_hz <= 0:
        raise ValueError(f"policy_hz must be positive, got {policy_hz}")
    step = 1.0 / float(policy_hz)
    targets = np.arange(0.0, times[-1] + step * 0.25, step, dtype=np.float64)
    targets = targets[targets <= times[-1] + 1e-9]
    if targets.size == 0 or times[-1] - targets[-1] > 1e-9:
        targets = np.concatenate(
            (targets, np.asarray((times[-1],), dtype=np.float64))
        )
    else:
        targets[-1] = times[-1]
    if targets.size < 2:
        targets = np.asarray([0.0, times[-1]], dtype=np.float64)
    result = np.empty((targets.size, 7), dtype=np.float32)
    for dim in (0, 1, 2, 6):
        result[:, dim] = np.interp(targets, times, actions[:, dim])
    try:
        from scipy.spatial.transform import Rotation, Slerp
    except ImportError as exc:
        raise ImportError("rotation-safe MAS resampling requires scipy") from exc
    rotations = Rotation.from_euler("XYZ", actions[:, 3:6], degrees=False)
    result[:, 3:6] = Slerp(times, rotations)(targets).as_euler("XYZ", degrees=False)
    return result


def load_reference_trajectory(
    path: str | Path,
    normalizer: ActionNormalizer,
    *,
    policy_hz: float = 15.0,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    if not np.isfinite(policy_hz) or policy_hz <= 0:
        raise ValueError(f"policy_hz must be positive, got {policy_hz}")
    policy_hz = float(policy_hz)
    resolved_path = Path(path).expanduser().resolve()
    if not resolved_path.exists():
        raise FileNotFoundError(f"MAS recorder path does not exist: {resolved_path}")

    if resolved_path.is_dir():
        directory = resolved_path
        model_ready_path = directory / MODEL_READY_REFERENCE_NAME
        if model_ready_path.exists():
            if not model_ready_path.is_file():
                raise ValueError(
                    f"model-ready reference is not a regular file: {model_ready_path}"
                )
            metadata, metadata_path = _load_session_metadata(directory)
            return _validate_model_ready_reference(
                model_ready_path, metadata, metadata_path, normalizer, policy_hz
            )
        csv_path = resolve_trajectory_csv(directory)
    elif resolved_path.is_file() and resolved_path.suffix.lower() == ".npz":
        directory = resolved_path.parent
        metadata, metadata_path = _load_session_metadata(directory)
        return _validate_model_ready_reference(
            resolved_path, metadata, metadata_path, normalizer, policy_hz
        )
    else:
        csv_path = resolve_trajectory_csv(resolved_path)

    session_metadata, metadata_path = _load_session_metadata(csv_path.parent)
    is_master_reference = csv_path.name == MASTER_REFERENCE_NAME
    status = _require_complete_reference(
        session_metadata,
        metadata_path,
        required=is_master_reference,
    )
    runtime_fingerprint = action_normalizer_fingerprint(normalizer)
    expected_artifact_digest: str | None = None
    if session_metadata is not None:
        # A metadata.json denotes the new session schema.  Loading its raw
        # master as full-mask MAS is only semantically valid for 7D flow.
        status = _require_complete_reference(
            session_metadata, metadata_path, required=True
        )
        signal_type, _, _ = _metadata_signal_definition(
            session_metadata, metadata_path
        )
        if signal_type != "7d_flow":
            raise ValueError(
                f"{metadata_path} declares signal_type={signal_type!r}, but "
                f"{MODEL_READY_REFERENCE_NAME} is missing; refusing to replace "
                "its sparse/dimensional mask with a full 7D CSV mask"
            )
        runtime_fingerprint = _require_runtime_action_fingerprint(
            session_metadata, metadata_path, normalizer
        )
        _require_metadata_policy_hz(session_metadata, metadata_path, policy_hz)
        expected_artifact_digest = _require_artifact_digest(
            session_metadata, metadata_path, csv_path
        )
    times, actions = _read_csv(csv_path)
    if (
        expected_artifact_digest is not None
        and _file_sha256(csv_path) != expected_artifact_digest
    ):
        raise ValueError(f"reference artifact changed while it was read: {csv_path}")
    resampled = _resample(times, actions, policy_hz)
    normalized = normalizer.normalize(resampled)
    progress = np.linspace(0.0, 1.0, normalized.shape[0], dtype=np.float32)[:, None]
    reference = np.concatenate((normalized, progress), axis=1)
    reference_mask = np.ones_like(reference, dtype=np.float32)
    reference_mask[:, -1] = progress[:, 0]
    metadata = dict(session_metadata or {})
    metadata.setdefault("source_samples", int(actions.shape[0]))
    metadata.update({
        "csv_path": str(csv_path),
        "source_type": "master_7d_csv" if is_master_reference else "legacy_csv",
        "loaded_samples": int(actions.shape[0]),
        "resampled_samples": int(reference.shape[0]),
        "duration_s": float(times[-1]),
        "policy_hz": float(policy_hz),
        "action_normalizer": normalizer.source,
        "action_norm_fingerprint": runtime_fingerprint,
    })
    if status is not None:
        metadata["reference_status"] = status
        metadata["metadata_path"] = str(metadata_path)
    return reference, reference_mask, metadata
