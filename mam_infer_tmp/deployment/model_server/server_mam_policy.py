"""Websocket deployment server for STPM-guided MAM inference."""

from __future__ import annotations

import argparse
import hashlib
import logging
import socket
from pathlib import Path
from typing import Sequence

import numpy as np
import torch

from deployment.model_server.mam_models.mam_policy import MAMPolicy
from deployment.model_server.mam_models.progress import build_mas_conditioning
from deployment.model_server.mam_models.stpm import STPMProgressModel
from deployment.model_server.mam_models.trajectory import (
    load_action_normalizer,
    load_reference_trajectory,
)
from deployment.model_server.tools.websocket_policy_server import WebsocketPolicyServer


REAL_STATE_SCHEMA = {
    "obs/agent/qpos": (0, 9),
    "obs/agent/qvel": (9, 18),
    "obs/extra/tcp_pose": (18, 25),
}

CLIENT_STATE_DIM = 25
STPM_STATE_DIM = 25
SUPPORTED_MAM_STATE_DIMS = (CLIENT_STATE_DIM, CLIENT_STATE_DIM + 1)


def _sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).expanduser().resolve().open("rb") as stream:
        while chunk := stream.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _resolve_stpm_config(checkpoint_path: str, configured: str | None) -> str:
    if configured:
        return str(Path(configured).expanduser().resolve())
    checkpoint = Path(checkpoint_path).expanduser().resolve()
    candidates = (checkpoint.parent.parent / "config.yaml", checkpoint.parent / "config.yaml")
    for candidate in candidates:
        if candidate.is_file():
            return str(candidate)
    raise FileNotFoundError(
        "could not auto-discover STPM config.yaml beside checkpoint; pass --stpm-config-path"
    )


def _resolve_action_norm(checkpoint_path: str, configured: str | None) -> str:
    if configured:
        return str(Path(configured).expanduser().resolve())
    checkpoint = Path(checkpoint_path).expanduser().resolve()
    run_dir = checkpoint.parent.parent
    candidates = (
        run_dir / "action_norm.json",
        run_dir / "action_stats.json",
        checkpoint.parent / "action_norm.json",
    )
    for candidate in candidates:
        if candidate.is_file():
            return str(candidate)
    raise FileNotFoundError(
        "current MAM checkpoints do not persist action q01/q99. Pass --action-norm-path "
        "with the q99 training preprocessed H5, its stats.json, or an exported "
        "action_norm.json."
    )


def _history(value, name: str) -> list[np.ndarray]:
    if isinstance(value, np.ndarray) and value.ndim == 4:
        frames = [value[index] for index in range(value.shape[0])]
    elif isinstance(value, (list, tuple)):
        frames = [np.asarray(frame) for frame in value]
    else:
        frames = [np.asarray(value)]
    if not frames:
        raise ValueError(f"{name} history is empty")
    for frame in frames:
        if frame.ndim != 3 or frame.shape[-1] != 3:
            raise ValueError(f"{name} frames must be HWC RGB, got {frame.shape}")
        if not np.all(np.isfinite(frame)):
            raise ValueError(f"{name} history contains NaN/Inf")
    return frames


def _tail_pad(frames: list[np.ndarray], length: int) -> list[np.ndarray]:
    if len(frames) >= length:
        return frames[-length:]
    return [frames[0]] * (length - len(frames)) + frames


def _timestamps(value: object, name: str, expected_length: int) -> np.ndarray:
    timestamps = np.asarray(value, dtype=np.float64).reshape(-1)
    if timestamps.shape != (expected_length,):
        raise ValueError(
            f"{name} must have shape [{expected_length}], got {timestamps.shape}"
        )
    if not np.all(np.isfinite(timestamps)):
        raise ValueError(f"{name} contains NaN/Inf")
    # Left-padding at startup intentionally repeats the first observation.
    if np.any(np.diff(timestamps) < 0.0):
        raise ValueError(f"{name} must be monotonically non-decreasing")
    return timestamps


def _stack_cameras(camera_histories: Sequence[list[np.ndarray]]) -> torch.Tensor:
    lengths = {len(history) for history in camera_histories}
    if len(lengths) != 1:
        raise ValueError(f"camera history lengths differ: {sorted(lengths)}")
    shapes = {frame.shape for history in camera_histories for frame in history}
    if len(shapes) != 1:
        raise ValueError(f"all camera frames must share one HWC shape, got {sorted(shapes)}")
    array = np.stack(
        [np.stack(history, axis=0) for history in camera_histories], axis=1
    )
    return torch.from_numpy(np.ascontiguousarray(array)).permute(0, 1, 4, 2, 3)


def _prepare_stpm_state(raw: np.ndarray, model: STPMProgressModel) -> np.ndarray:
    raw = np.asarray(raw, dtype=np.float32)
    if raw.ndim != 2 or raw.shape[1] != STPM_STATE_DIM:
        raise ValueError(
            f"real rollout STPM state must have shape [T,{STPM_STATE_DIM}], got {raw.shape}"
        )
    if not np.all(np.isfinite(raw)):
        raise ValueError("STPM state contains NaN/Inf")
    if not model.state_paths:
        if model.state_dim != STPM_STATE_DIM:
            raise ValueError(
                "STPM checkpoint has no state_paths and expects "
                f"state_dim={model.state_dim}, not {STPM_STATE_DIM}"
            )
        return raw
    missing = [path for path in model.state_paths if path not in REAL_STATE_SCHEMA]
    if missing:
        raise ValueError(
            "STPM checkpoint is incompatible with the real Franka state schema; "
            f"unsupported state paths: {missing}"
        )
    mapped = np.concatenate(
        [raw[:, start:end] for start, end in (REAL_STATE_SCHEMA[path] for path in model.state_paths)],
        axis=1,
    )
    if mapped.shape[1] != model.state_dim:
        raise ValueError(
            f"mapped STPM state dim {mapped.shape[1]} != checkpoint state_dim {model.state_dim}"
        )
    return mapped


def _causal_observation_progress(
    model: STPMProgressModel,
    images: torch.Tensor,
    state: torch.Tensor,
    observation_count: int,
) -> np.ndarray:
    """Predict each trailing observation from its own history prefix.

    For a history of length ``H`` and ``observation_count=2``, STPM is called
    with ``[:H-1]`` and ``[:H]``.  The earlier observation therefore cannot
    see the newest frame, and the newest prediction is never copied backward.
    """
    if images.ndim != 5 or state.ndim != 2:
        raise ValueError(
            "causal STPM input must be images [T,N,3,H,W] and state [T,D], got "
            f"{tuple(images.shape)}/{tuple(state.shape)}"
        )
    if images.shape[0] != state.shape[0]:
        raise ValueError("causal STPM image/state history lengths differ")
    history_length = int(images.shape[0])
    if observation_count <= 0 or observation_count > history_length:
        raise ValueError(
            f"cannot predict {observation_count} observations from history length "
            f"{history_length}"
        )

    first_end = history_length - observation_count + 1
    result = []
    for end in range(first_end, history_length + 1):
        predicted = model.predict_progress(images[:end], state[:end])
        predicted = torch.as_tensor(predicted).detach()
        if predicted.numel() != 1:
            raise RuntimeError(
                "STPM must return one scalar progress per causal prefix, got "
                f"shape {tuple(predicted.shape)}"
            )
        progress = float(predicted.item())
        if not np.isfinite(progress):
            raise RuntimeError("STPM returned non-finite progress")
        result.append(float(np.clip(progress, 0.0, 1.0)))
    return np.asarray(result, dtype=np.float32)


def _camera_source_index(name: str) -> int:
    name = name.lower()
    if any(token in name for token in ("hand", "wrist", "gripper")):
        return 1
    if any(token in name for token in ("base", "third", "external", "front")):
        return 0
    raise ValueError(
        f"cannot map STPM camera {name!r} to deployment order; use base/third or hand/wrist names"
    )


class MAMInferencePolicy:
    def __init__(
        self,
        mam: MAMPolicy,
        stpm: STPMProgressModel,
        reference: np.ndarray,
        reference_mask: np.ndarray,
        trajectory_metadata: dict,
        device: torch.device,
    ):
        self.mam = mam
        self.stpm = stpm
        self.reference = reference
        self.reference_mask = reference_mask
        self.trajectory_metadata = trajectory_metadata
        self.device = device
        self.client_state_dim = CLIENT_STATE_DIM
        self.stpm_state_dim = STPM_STATE_DIM
        self.mam_state_dim = int(mam.state_dim)
        if int(stpm.state_dim) != self.stpm_state_dim:
            raise ValueError(
                "real deployment requires a 25D STPM checkpoint; got "
                f"state_dim={stpm.state_dim}"
            )
        if self.mam_state_dim not in SUPPORTED_MAM_STATE_DIMS:
            raise ValueError(
                "real deployment supports only an unchanged 25D MAM checkpoint or an "
                f"explicit 26D state-progress checkpoint; got state_dim={self.mam_state_dim}"
            )
        if self.mam_state_dim == self.client_state_dim + 1:
            contract = getattr(mam, "state_progress_contract", None)
            if not isinstance(contract, dict):
                raise ValueError(
                    "26D MAM checkpoint has no validated state_progress_contract"
                )
            actual_stpm_checkpoint = _sha256_file(stpm.checkpoint_path)
            actual_stpm_config = _sha256_file(stpm.config_path)
            expected_stpm_checkpoint = str(contract["stpm_checkpoint_sha256"]).lower()
            expected_stpm_config = str(contract["stpm_config_sha256"]).lower()
            if actual_stpm_checkpoint != expected_stpm_checkpoint:
                raise ValueError(
                    "26D MAM checkpoint was trained with a different STPM checkpoint: "
                    f"expected {expected_stpm_checkpoint}, got {actual_stpm_checkpoint}"
                )
            if actual_stpm_config != expected_stpm_config:
                raise ValueError(
                    "26D MAM checkpoint was trained with a different STPM config: "
                    f"expected {expected_stpm_config}, got {actual_stpm_config}"
                )
        if int(stpm.history_frames) < int(mam.obs_horizon):
            raise ValueError(
                f"STPM history_frames={stpm.history_frames} is shorter than MAM "
                f"obs_horizon={mam.obs_horizon}"
            )
        self.stpm_model_history_frames = int(stpm.history_frames)
        self.stpm_request_history_frames = self.stpm_model_history_frames + (
            self.mam.obs_horizon - 1
            if self.mam_state_dim == self.client_state_dim + 1
            else 0
        )
        if stpm.state_paths:
            missing = [path for path in stpm.state_paths if path not in REAL_STATE_SCHEMA]
            if missing:
                raise ValueError(
                    "STPM checkpoint is incompatible with the real Franka state schema; "
                    f"unsupported state paths: {missing}"
                )
            if len(set(stpm.state_paths)) != len(stpm.state_paths):
                raise ValueError(f"STPM state_paths contain duplicates: {stpm.state_paths}")
            omitted = sorted(set(REAL_STATE_SCHEMA) - set(stpm.state_paths))
            if omitted:
                raise ValueError(
                    "25D STPM checkpoint omits required real Franka state paths: "
                    f"{omitted}"
                )
            mapped_dim = sum(
                REAL_STATE_SCHEMA[path][1] - REAL_STATE_SCHEMA[path][0]
                for path in stpm.state_paths
            )
            if mapped_dim != self.stpm_state_dim:
                raise ValueError(
                    f"STPM state_paths map to {mapped_dim} dimensions, expected "
                    f"{self.stpm_state_dim}"
                )
        self.stpm_camera_indices = [_camera_source_index(name) for name in stpm.camera_names]
        if len(set(self.stpm_camera_indices)) != len(self.stpm_camera_indices):
            raise ValueError(
                f"STPM camera_names map to duplicate deployment cameras: {stpm.camera_names}"
            )

    @torch.inference_mode()
    def predict_action(self, examples: list[dict], **_: object) -> dict:
        if not isinstance(examples, list):
            examples = [examples]
        if not examples:
            raise ValueError("examples must not be empty")
        mam_images, mam_states = [], []
        progresses, observation_progresses, conditions = [], [], []
        for example_index, example in enumerate(examples):
            image_value = example.get("image")
            if not isinstance(image_value, (list, tuple)) or len(image_value) != 2:
                raise ValueError("image must be [base/third_person history, hand/wrist history]")
            raw_camera_history = [
                _history(value, f"image[{index}]")
                for index, value in enumerate(image_value)
            ]
            camera_history = [
                _tail_pad(history, self.mam.obs_horizon)
                for history in raw_camera_history
            ]
            mam_images.append(_stack_cameras(camera_history))
            client_state = np.asarray(example.get("state"), dtype=np.float32)
            if client_state.ndim == 1:
                client_state = client_state[None, :]
            if client_state.ndim != 2 or client_state.shape[1] != self.client_state_dim:
                raise ValueError(
                    f"example {example_index} client state must be "
                    f"[T,{self.client_state_dim}], got {client_state.shape}"
                )
            if client_state.shape[0] == 0:
                raise ValueError(f"example {example_index} client state history is empty")
            if not np.all(np.isfinite(client_state)):
                raise ValueError("client state contains NaN/Inf")
            client_history_length = int(client_state.shape[0])
            if client_state.shape[0] < self.mam.obs_horizon:
                client_state = np.concatenate(
                    (
                        np.repeat(
                            client_state[:1],
                            self.mam.obs_horizon - client_state.shape[0],
                            axis=0,
                        ),
                        client_state,
                    ),
                    axis=0,
                )
            client_observation_state = client_state[-self.mam.obs_horizon :]

            stpm_image_value = example.get("stpm_image")
            if not isinstance(stpm_image_value, (list, tuple)) or len(stpm_image_value) != 2:
                raise ValueError("stpm_image must contain both full camera histories")
            all_stpm_cameras = [
                _history(value, f"stpm_image[{index}]")
                for index, value in enumerate(stpm_image_value)
            ]
            selected = [all_stpm_cameras[index] for index in self.stpm_camera_indices]
            stpm_images = _stack_cameras(selected)
            raw_stpm_state = np.asarray(example.get("stpm_state"), dtype=np.float32)
            stpm_state = _prepare_stpm_state(raw_stpm_state, self.stpm)
            if stpm_images.shape[0] != stpm_state.shape[0]:
                raise ValueError(
                    f"STPM image/state history mismatch: {stpm_images.shape[0]} != {stpm_state.shape[0]}"
                )
            if stpm_images.shape[0] < self.stpm_request_history_frames:
                raise ValueError(
                    f"STPM history has {stpm_images.shape[0]} frames, but checkpoint "
                    f"and MAM state contract require at least "
                    f"{self.stpm_request_history_frames}"
                )

            if self.mam_state_dim == self.client_state_dim + 1:
                if any(
                    len(history) != client_history_length
                    for history in raw_camera_history
                ):
                    raise ValueError(
                        "26D state-progress inference requires MAM image/state "
                        "histories to have identical lengths"
                    )
                mam_timestamps = _timestamps(
                    example.get("mam_observation_timestamps"),
                    "mam_observation_timestamps",
                    client_history_length,
                )
                stpm_timestamps = _timestamps(
                    example.get("stpm_timestamps"),
                    "stpm_timestamps",
                    int(raw_stpm_state.shape[0]),
                )
                if client_history_length < self.mam.obs_horizon:
                    mam_timestamps = np.concatenate(
                        (
                            np.repeat(
                                mam_timestamps[:1],
                                self.mam.obs_horizon - client_history_length,
                            ),
                            mam_timestamps,
                        )
                    )
                if not np.allclose(
                    mam_timestamps[-self.mam.obs_horizon :],
                    stpm_timestamps[-self.mam.obs_horizon :],
                    rtol=0.0,
                    atol=1e-6,
                ):
                    raise ValueError(
                        "26D state-progress inference requires MAM and STPM "
                        "trailing observations to have identical timestamps"
                    )

            # A 25D checkpoint keeps the historical one-STPM-call behavior.  A
            # 26D checkpoint needs a distinct causal p_live for every state in
            # the MAM observation window.
            progress_count = (
                self.mam.obs_horizon
                if self.mam_state_dim == self.client_state_dim + 1
                else 1
            )
            causal_progress = _causal_observation_progress(
                self.stpm,
                stpm_images.to(self.device),
                torch.from_numpy(stpm_state).to(self.device),
                progress_count,
            )
            progress = float(causal_progress[-1])
            progresses.append(progress)
            observation_progresses.append(causal_progress)

            if self.mam_state_dim == self.client_state_dim:
                mam_state = client_observation_state
            else:
                raw_stpm_tail = raw_stpm_state[-self.mam.obs_horizon :]
                if raw_stpm_tail.shape != client_observation_state.shape or not np.allclose(
                    raw_stpm_tail,
                    client_observation_state,
                    rtol=0.0,
                    atol=1e-6,
                ):
                    raise ValueError(
                        "26D state-progress inference requires the MAM observations to be "
                        "the exact trailing observations of the STPM history"
                    )
                mam_state = np.concatenate(
                    (client_observation_state, causal_progress[:, None]), axis=1
                )
            mam_states.append(mam_state.astype(np.float32, copy=False))
            conditions.append(
                build_mas_conditioning(
                    self.reference,
                    self.reference_mask,
                    progress,
                    obs_horizon=self.mam.obs_horizon,
                    trajectory_length=self.reference.shape[0],
                    long_backward=self.mam.long_backward,
                    long_forward=self.mam.long_forward,
                    short_horizon=self.mam.short_horizon,
                )
            )

        rgb = torch.stack(mam_images).to(self.device)
        state = torch.from_numpy(np.stack(mam_states)).to(self.device)
        long_value = torch.from_numpy(np.stack([item.long_value for item in conditions])).to(self.device)
        long_mask = torch.from_numpy(np.stack([item.long_mask for item in conditions])).to(self.device)
        short_value = torch.from_numpy(np.stack([item.short_value for item in conditions])).to(self.device)
        short_mask = torch.from_numpy(np.stack([item.short_mask for item in conditions])).to(self.device)
        actions, normalized = self.mam.predict(
            rgb, state, long_value, long_mask, short_value, short_mask
        )
        result = {
            # Historical client contract: this key contains physical actions.
            "normalized_actions": actions,
            "raw_normalized_actions": normalized,
            "stpm_progress": np.asarray(progresses, dtype=np.float32),
            "mas_anchor_indices": np.stack([item.anchor_indices for item in conditions]),
        }
        if self.mam_state_dim == self.client_state_dim + 1:
            result["mam_observation_progress"] = np.stack(observation_progresses)
        return result

    def metadata(self) -> dict:
        metadata = self.mam.metadata()
        full_state_min = metadata.get("state_norm_min")
        full_state_max = metadata.get("state_norm_max")
        full_state_scale = metadata.get("state_norm_scale")
        if full_state_min is not None and full_state_max is not None:
            full_state_min = np.asarray(full_state_min, dtype=np.float32)
            full_state_max = np.asarray(full_state_max, dtype=np.float32)
            if full_state_min.shape != (self.mam_state_dim,) or full_state_max.shape != (
                self.mam_state_dim,
            ):
                raise ValueError("MAM metadata state normalization shape is inconsistent")
            # These legacy keys are consumed by the 25D client for diagnostics.
            # The full checkpoint statistics are exposed separately below.
            metadata["state_norm_min"] = full_state_min[: self.client_state_dim]
            metadata["state_norm_max"] = full_state_max[: self.client_state_dim]
            metadata["mam_state_norm_min"] = full_state_min
            metadata["mam_state_norm_max"] = full_state_max
            if full_state_scale is not None:
                full_state_scale = np.asarray(full_state_scale, dtype=np.float32)
                if full_state_scale.shape != (self.mam_state_dim,):
                    raise ValueError("MAM metadata state normalization scale is inconsistent")
                metadata["state_norm_scale"] = full_state_scale[: self.client_state_dim]
                metadata["mam_state_norm_scale"] = full_state_scale
            if self.mam_state_dim == self.client_state_dim + 1:
                metadata["mam_progress_norm_min"] = float(full_state_min[-1])
                metadata["mam_progress_norm_max"] = float(full_state_max[-1])
                if full_state_scale is not None:
                    metadata["mam_progress_norm_scale"] = float(full_state_scale[-1])
        metadata.update(
            {
                "env": "franka_real_mam",
                "obs_state_dim": self.client_state_dim,
                "client_state_dim": self.client_state_dim,
                "stpm_state_dim": self.stpm_state_dim,
                "mam_state_dim": self.mam_state_dim,
                "mam_state_has_progress": self.mam_state_dim == self.client_state_dim + 1,
                "mam_state_progress_source": (
                    "causal_stpm_prefix"
                    if self.mam_state_dim == self.client_state_dim + 1
                    else "not_appended"
                ),
                "requires_observation_timestamps": (
                    self.mam_state_dim == self.client_state_dim + 1
                ),
                "state_input": "raw_physical",
                "action_space": "absolute_ee_pose",
                "camera_order": ["base/third_person", "hand/wrist"],
                "returns_raw_normalized_actions": True,
                "normalized_pose_dims": self.mam.action_normalizer.normalized_dims,
                "stpm_camera_names": self.stpm.camera_names,
                "stpm_state_paths": self.stpm.state_paths,
                "stpm_n_obs_steps": self.stpm.n_obs_steps,
                "stpm_frame_gap": self.stpm.frame_gap,
                # The client uses this value as its rolling-buffer length.  A
                # 26D MAM needs one full STPM context ending at each observation.
                "stpm_history_frames": self.stpm_request_history_frames,
                "stpm_model_history_frames": self.stpm_model_history_frames,
                "stpm_checkpoint": self.stpm.checkpoint_path,
                "stpm_config": self.stpm.config_path,
                "mas_trajectory": self.trajectory_metadata,
            }
        )
        return metadata


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stpm-checkpoint", required=True)
    parser.add_argument("--mam-checkpoint", required=True)
    parser.add_argument("--mas-trajectory", required=True)
    parser.add_argument("--dino-model-path", required=True)
    parser.add_argument("--action-norm-path")
    parser.add_argument("--stpm-config-path")
    parser.add_argument("--clip-model-path")
    parser.add_argument("--stpm-state-norm-path")
    parser.add_argument("--checkpoint-key", choices=("ema_agent", "agent"), default="ema_agent")
    parser.add_argument("--vision-encoder", choices=("dino2", "dino3"), default="dino2")
    parser.add_argument("--obs-horizon", type=int, default=2)
    parser.add_argument("--pred-horizon", type=int, default=16)
    parser.add_argument("--act-horizon", type=int, default=15)
    parser.add_argument("--long-backward", type=int, default=0)
    parser.add_argument("--long-forward", type=int, default=16)
    parser.add_argument("--policy-hz", type=float, default=15.0)
    parser.add_argument("--port", type=int, default=10095)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--idle-timeout", type=int, default=-1)
    return parser


def main(args: argparse.Namespace) -> None:
    logging.basicConfig(level=logging.INFO, force=True)
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    action_norm_path = _resolve_action_norm(args.mam_checkpoint, args.action_norm_path)
    action_normalizer = load_action_normalizer(action_norm_path)
    reference, reference_mask, trajectory_metadata = load_reference_trajectory(
        args.mas_trajectory, action_normalizer, policy_hz=args.policy_hz
    )
    stpm_config = _resolve_stpm_config(args.stpm_checkpoint, args.stpm_config_path)
    logging.info("Loading STPM checkpoint/config: %s / %s", args.stpm_checkpoint, stpm_config)
    stpm = STPMProgressModel(
        args.stpm_checkpoint,
        stpm_config,
        device=device,
        clip_model_path=args.clip_model_path,
        state_norm_path=args.stpm_state_norm_path,
    )
    logging.info("Loading MAM checkpoint: %s (%s)", args.mam_checkpoint, args.checkpoint_key)
    mam = MAMPolicy(
        args.mam_checkpoint,
        args.dino_model_path,
        action_normalizer,
        device=device,
        checkpoint_key=args.checkpoint_key,
        vision_encoder=args.vision_encoder,
        obs_horizon=args.obs_horizon,
        pred_horizon=args.pred_horizon,
        act_horizon=args.act_horizon,
        long_backward=args.long_backward,
        long_forward=args.long_forward,
    )
    policy = MAMInferencePolicy(
        mam, stpm, reference, reference_mask, trajectory_metadata, device
    )
    hostname = socket.gethostname()
    logging.info("Creating MAM server (host=%s, ip=%s)", hostname, socket.gethostbyname(hostname))
    logging.info("MAM contract: %s", policy.metadata())
    WebsocketPolicyServer(
        policy=policy,
        host="0.0.0.0",
        port=args.port,
        idle_timeout=args.idle_timeout,
        metadata=policy.metadata(),
    ).serve_forever()


if __name__ == "__main__":
    main(build_argparser().parse_args())
