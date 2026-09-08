from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import h5py
import numpy as np
import torch
import torch.nn as nn


FRANKA_TRAIN = Path(__file__).resolve().parents[1]
INFER_ROOT = FRANKA_TRAIN.parent / "mam-realworld-infer"
for path in (FRANKA_TRAIN, INFER_ROOT):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from pose_abs6d import (  # noqa: E402
    absolute_abs6d_to_euler_action,
    absolute_euler_action_to_abs6d,
    expand_absolute_mask_to_abs6d,
    intrinsic_xyz_to_matrix,
    normalize_abs6d_action,
)
from preprocess_franka_abs6d import add_abs6d_metadata  # noqa: E402
from preprocess_franka import compute_robust_min_max  # noqa: E402
from dataset_abs6d import make_abs6d_dataset_class  # noqa: E402
import train_mam_franka_abs6d as abs6d_train  # noqa: E402
from deployment.model_server.mam_models.pose_abs6d import (  # noqa: E402
    abs6d_to_absolute_euler,
    absolute_euler_to_abs6d,
)
from deployment.model_server.mam_models.mam_policy_abs6d import MAMPolicyAbs6d  # noqa: E402
from deployment.model_server.mam_models import mam_policy_umi as deploy_umi  # noqa: E402
from deployment.model_server.mam_models.trajectory import ActionNormalizer  # noqa: E402
from deployment.model_server import server_mam_policy_abs6d as abs6d_server  # noqa: E402
from gymnasium import spaces  # noqa: E402


class TestAbsoluteRotation6d(unittest.TestCase):
    def test_per_dimension_quantile_margins(self):
        values = np.arange(60, dtype=np.float32).reshape(10, 6)
        margins = np.asarray([0.1, 0.1, 0.1, 0.2, 0.2, 0.2])
        lower, upper = compute_robust_min_max(
            [values], margins, "test_action_margins"
        )
        expected_lower = np.asarray(
            [np.quantile(values[:, dim], margins[dim]) for dim in range(6)]
        )
        expected_upper = np.asarray(
            [np.quantile(values[:, dim], 1.0 - margins[dim]) for dim in range(6)]
        )
        np.testing.assert_allclose(lower, expected_lower)
        np.testing.assert_allclose(upper, expected_upper)

    def test_roundtrip_preserves_rotation_matrix(self):
        rng = np.random.default_rng(7)
        action = np.concatenate(
            (
                rng.uniform(-1.0, 1.0, size=(1000, 3)),
                rng.uniform(-np.pi, np.pi, size=(1000, 3)),
                rng.uniform(0.0, 1.0, size=(1000, 1)),
            ),
            axis=-1,
        ).astype(np.float32)
        encoded = absolute_euler_action_to_abs6d(action)
        decoded = absolute_abs6d_to_euler_action(encoded)
        np.testing.assert_allclose(decoded[:, :3], action[:, :3], atol=1e-6)
        np.testing.assert_allclose(decoded[:, 6], action[:, 6], atol=1e-6)
        np.testing.assert_allclose(
            intrinsic_xyz_to_matrix(decoded[:, 3:6]),
            intrinsic_xyz_to_matrix(action[:, 3:6]),
            atol=1e-5,
        )

    def test_training_and_deployment_conversions_match(self):
        action = np.asarray(
            [[0.4, -0.1, 0.2, 2.9, -1.2, -2.8, 0.03]], dtype=np.float32
        )
        train_encoded = absolute_euler_action_to_abs6d(action)
        deploy_encoded = absolute_euler_to_abs6d(action)
        np.testing.assert_allclose(train_encoded, deploy_encoded, atol=1e-7)
        np.testing.assert_allclose(
            intrinsic_xyz_to_matrix(absolute_abs6d_to_euler_action(train_encoded)[:, 3:6]),
            intrinsic_xyz_to_matrix(abs6d_to_absolute_euler(deploy_encoded)[:, 3:6]),
            atol=1e-7,
        )

    def test_only_absolute_xyz_is_normalized_and_clipped(self):
        action = absolute_euler_action_to_abs6d(
            np.asarray([[2.0, 0.5, -2.0, 0.2, -0.4, 0.7, 0.08]], dtype=np.float32)
        )
        normalized = normalize_abs6d_action(
            action,
            np.asarray([-1.0, 0.0, -1.0]),
            np.asarray([1.0, 1.0, 1.0]),
        )
        np.testing.assert_allclose(normalized[0, :3], [1.0, 0.0, -1.0], atol=1e-7)
        np.testing.assert_array_equal(normalized[0, 3:], action[0, 3:])

    def test_mask_expansion_requires_complete_groups(self):
        source = np.asarray(
            [
                [1, 1, 1, 1, 1, 1, 1],
                [0, 0, 0, 1, 1, 1, 0],
                [1, 1, 1, 0, 0, 0, 1],
            ],
            dtype=np.float32,
        )
        expanded = expand_absolute_mask_to_abs6d(source)
        np.testing.assert_array_equal(expanded[0], np.ones(10))
        np.testing.assert_array_equal(expanded[1], [0, 0, 0, 1, 1, 1, 1, 1, 1, 0])
        np.testing.assert_array_equal(expanded[2], [1, 1, 1, 0, 0, 0, 0, 0, 0, 1])
        with self.assertRaisesRegex(ValueError, "partially masked Euler"):
            expand_absolute_mask_to_abs6d(np.asarray([[0, 0, 0, 1, 0, 1, 0]]))

    def test_add_metadata_materializes_actions(self):
        with tempfile.TemporaryDirectory(prefix="abs6d-test-") as directory:
            root = Path(directory)
            raw_path = root / "raw.h5"
            output_path = root / "tiny_abs6d.h5"
            actions = np.asarray(
                [
                    [0.0, 0.1, 0.2, 0.0, 0.0, 0.0, 0.01],
                    [0.5, 0.2, 0.3, 0.1, -0.2, 0.3, 0.02],
                    [1.0, 0.3, 0.4, 0.2, -0.4, 0.6, 0.03],
                ],
                dtype=np.float32,
            )
            with h5py.File(raw_path, "w") as handle:
                trajectory = handle.create_group("traj_4")
                trajectory.create_dataset("actions", data=actions)
            with h5py.File(output_path, "w") as handle:
                meta = handle.create_group("meta")
                meta.create_dataset("action_dim", data=np.int32(7))
                meta.create_dataset("actions_normalized", data=np.bool_(True))
                trajectory = handle.create_group("traj_0")
                trajectory.create_dataset("source_episode_id", data=np.int32(4))
                trajectory.create_dataset("actions", data=np.zeros_like(actions))
                trajectory.create_dataset("mask", data=np.ones_like(actions))

            add_abs6d_metadata(
                output_path,
                source_h5=raw_path,
                position_robust_margin=0.0,
            )
            with h5py.File(output_path, "r") as handle:
                self.assertEqual(int(handle["meta/abs6d_schema_version"][()]), 1)
                self.assertEqual(int(handle["meta/abs6d_action_dim"][()]), 10)
                np.testing.assert_array_equal(handle["traj_0/abs6d_source_actions"], actions)
                np.testing.assert_allclose(
                    handle["traj_0/abs6d_actions"],
                    absolute_euler_action_to_abs6d(actions),
                    atol=1e-7,
                )
                np.testing.assert_allclose(handle["meta/abs6d_position_q01"], [0.0, 0.1, 0.2])
                np.testing.assert_allclose(handle["meta/abs6d_position_q99"], [1.0, 0.3, 0.4])

    def test_dataset_converts_targets_and_mas_to_10d(self):
        class FakeBase:
            def __init__(self, **_kwargs):
                self.obs_horizon = 2
                self.pred_horizon = 4
                self.long_window_horizon = 2
                self.short_window_horizon = 0
                self.enable_long_window = True
                self.enable_short_window = False
                self.slices = [(0, 0, 4)]

            def __getitem__(self, _index):
                long_value = np.zeros((2, 2, 8), dtype=np.float32)
                long_value[..., 7] = [[0.0, 1.0 / 3.0], [2.0 / 3.0, 1.0]]
                long_mask = np.zeros_like(long_value)
                long_mask[0, 1, :7] = 1.0
                long_mask[1, 0, 3:6] = 1.0
                long_mask[..., 7] = long_value[..., 7]
                return {
                    "actions": torch.zeros((4, 7)),
                    "action_mask": torch.ones((4, 7)),
                    "observations": {
                        "mas_long_window": torch.from_numpy(long_value.reshape(2, -1)),
                        "mas_long_window_mask": torch.from_numpy(long_mask.reshape(2, -1)),
                        "mas_short_window": torch.empty((2, 0)),
                        "mas_short_window_mask": torch.empty((2, 0)),
                    },
                }

        class FakeMam:
            args = type("Args", (), {"action_dim": 10})()
            MAS_ACTION_DIM = 10
            MAS_STEP_DIM = 11
            SmallDemoDataset_MasWindowDiffusionPolicy = FakeBase

            @classmethod
            def configure_mas_dimensions(cls, action_dim):
                cls.MAS_ACTION_DIM = int(action_dim)
                cls.MAS_STEP_DIM = int(action_dim) + 1

        with tempfile.TemporaryDirectory(prefix="abs6d-dataset-test-") as directory:
            path = Path(directory) / "dataset_abs6d.h5"
            euler_actions = np.asarray(
                [
                    [0, 0, 0, 0, 0, 0, 0.01],
                    [1, 1, 1, 0.1, 0.2, 0.3, 0.02],
                    [2, 2, 2, 0.2, 0.3, 0.4, 0.03],
                    [3, 3, 3, 0.3, 0.4, 0.5, 0.04],
                ],
                dtype=np.float32,
            )
            abs6d_actions = absolute_euler_action_to_abs6d(euler_actions)
            with h5py.File(path, "w") as handle:
                meta = handle.create_group("meta")
                meta.create_dataset("abs6d_schema_version", data=np.int32(1))
                meta.create_dataset("abs6d_action_dim", data=np.int32(10))
                meta.create_dataset("abs6d_position_q01", data=np.zeros(3, dtype=np.float32))
                meta.create_dataset("abs6d_position_q99", data=np.full(3, 3.0, dtype=np.float32))
                trajectory = handle.create_group("traj_0")
                trajectory.create_dataset("abs6d_actions", data=abs6d_actions)

            dataset_class = make_abs6d_dataset_class(FakeMam)
            dataset = dataset_class(
                data_path=str(path),
                obs_process_fn=None,
                obs_space=None,
                device=torch.device("cpu"),
                num_traj=None,
            )
            sample = dataset[0]
            self.assertEqual(tuple(sample["actions"].shape), (4, 10))
            self.assertEqual(tuple(sample["action_mask"].shape), (4, 10))
            self.assertEqual(tuple(sample["observations"]["mas_long_window"].shape), (2, 22))
            mas_value = sample["observations"]["mas_long_window"].numpy().reshape(2, 2, 11)
            mas_mask = sample["observations"]["mas_long_window_mask"].numpy().reshape(2, 2, 11)
            np.testing.assert_array_equal(mas_value[0, 0, :10], np.zeros(10))
            np.testing.assert_array_equal(mas_mask[0, 1, :10], np.ones(10))
            np.testing.assert_array_equal(
                mas_mask[1, 0, :10], [0, 0, 0, 1, 1, 1, 1, 1, 1, 0]
            )

    def test_strict_checkpoint_reconstruction_and_prediction(self):
        class FakeCameraEncoder(nn.Module):
            def __init__(self):
                super().__init__()
                self.image_size = 252
                self.backbone = nn.Linear(3, 4)
                self.proj = nn.Linear(4, 256)

            def forward(self, image):
                return self.proj(self.backbone(image.mean(dim=(-2, -1))))

        class FakeDualVision(nn.Module):
            def __init__(self):
                super().__init__()
                self.num_cameras = 2
                self.encoders = nn.ModuleList(
                    [FakeCameraEncoder(), FakeCameraEncoder()]
                )
                self.fusion = nn.Linear(512, 256)

            def forward(self, image):
                features = [
                    encoder(camera)
                    for encoder, camera in zip(
                        self.encoders, image.split(3, dim=1), strict=True
                    )
                ]
                return self.fusion(torch.cat(features, dim=-1))

        contract = {
            "schema_version": 1,
            "contract_type": "franka_mam_abs6d_training",
            "model": {
                "action_dim": 10,
                "state_dim": 25,
                "num_cameras": 2,
                "camera_names": ["base_camera", "hand_camera"],
                "obs_horizon": 2,
                "pred_horizon": 16,
                "act_horizon": 15,
                "long_backward": 0,
                "long_forward": 16,
                "short_horizon": 0,
                "mas_step_dim": 11,
                "mas_long_encode_mode": "2DConv",
                "mas_long_feature_dim": 16,
                "noise_model": "Unet",
                "diffusion_train_steps": 100,
                "diffusion_step_embed_dim": 16,
                "unet_dims": [8, 16],
                "n_groups": 8,
                "vision_encoder": "dino2",
                "dino_image_size": 252,
            },
            "normalization": {
                "normalized_action_dims": [0, 1, 2],
                "position_q01": [-1.0, -2.0, -3.0],
                "position_q99": [1.0, 2.0, 3.0],
            },
            "artifacts": {},
            "action_representation": {
                "name": "absolute_xyz_row_rotation6d_gripper",
                "coordinate_frame": "robot_base",
            },
        }
        normalizer = ActionNormalizer(
            minimum=-np.ones(7, dtype=np.float32),
            maximum=np.ones(7, dtype=np.float32),
            normalized_dims=6,
            source="synthetic-absolute-7d",
        )
        with tempfile.TemporaryDirectory(prefix="abs6d-checkpoint-test-") as directory:
            checkpoint = Path(directory) / "abs6d.pt"
            args = abs6d_train.Args(
                action_dim=10,
                obs_horizon=2,
                pred_horizon=16,
                act_horizon=15,
                long_window_backward_length=0,
                long_window_forward_length=16,
                short_window_horizon=0,
                mas_long_conv_output_dim=16,
                diffusion_step_embed_dim=16,
                unet_dims=[8, 16],
                n_groups=8,
                noise_model="Unet",
                vision_encoder="dino2",
                dino_data_aug=False,
                obs_mode="rgb",
            )
            args.long_window_horizon = 16
            training_module = abs6d_train.mam_mod
            training_module.args = args
            training_module.device = torch.device("cpu")
            training_module.MAS_ACTION_DIM = 10
            training_module.MAS_STEP_DIM = 11
            fake_env = type(
                "FakeEnv",
                (),
                {
                    "single_observation_space": spaces.Dict(
                        {
                            "state": spaces.Box(
                                low=-np.inf,
                                high=np.inf,
                                shape=(2, 25),
                                dtype=np.float32,
                            ),
                            "rgb": spaces.Box(
                                low=0,
                                high=255,
                                shape=(2, 16, 16, 6),
                                dtype=np.uint8,
                            ),
                        }
                    ),
                    "single_action_space": spaces.Box(
                        low=-np.inf,
                        high=np.inf,
                        shape=(10,),
                        dtype=np.float32,
                    ),
                },
            )()
            original_training_factory = training_module.make_vision_encoder
            training_module.make_vision_encoder = (
                lambda **_kwargs: FakeDualVision()
            )
            try:
                source = training_module.Agent(fake_env, args)
            finally:
                training_module.make_vision_encoder = original_training_factory
            source.set_state_normalizer(
                -np.ones(25, dtype=np.float32),
                np.ones(25, dtype=np.float32),
                torch.device("cpu"),
            )
            torch.save(
                {
                    "ema_agent": source.state_dict(),
                    "mam_training_contract": contract,
                },
                checkpoint,
            )
            original_factory = deploy_umi.make_vision_encoder
            deploy_umi.make_vision_encoder = lambda *_args, **_kwargs: FakeDualVision()
            try:
                policy = MAMPolicyAbs6d(
                    checkpoint,
                    "unused-dino-path",
                    normalizer,
                    device=torch.device("cpu"),
                    obs_horizon=2,
                    pred_horizon=16,
                    act_horizon=15,
                    long_backward=0,
                    long_forward=16,
                )
            finally:
                deploy_umi.make_vision_encoder = original_factory
            policy.noise_scheduler.set_timesteps(2)
            rgb = torch.randint(
                0, 256, (1, 2, 2, 3, 16, 16), dtype=torch.uint8
            )
            state = torch.zeros((1, 2, 25), dtype=torch.float32)
            progress = torch.linspace(0, 1, 16).repeat(2, 1)
            long_value = torch.zeros((1, 2, 16, 11), dtype=torch.float32)
            long_value[0, :, :, -1] = progress
            long_value = long_value.reshape(1, 2, -1)
            long_mask = torch.ones_like(long_value)
            short = torch.empty((1, 2, 0), dtype=torch.float32)
            physical, normalized = policy.predict(
                rgb, state, long_value, long_mask, short, short
            )
            self.assertEqual(physical.shape, (1, 15, 10))
            self.assertEqual(normalized.shape, (1, 15, 10))
            self.assertTrue(np.all(np.isfinite(physical)))
            decoded = abs6d_to_absolute_euler(physical)
            self.assertEqual(decoded.shape, (1, 15, 7))
            self.assertTrue(np.all(np.isfinite(decoded)))

    def test_server_reference_and_output_keep_legacy_7d_wire(self):
        normalizer = ActionNormalizer(
            minimum=-np.ones(7, dtype=np.float32),
            maximum=np.ones(7, dtype=np.float32),
            normalized_dims=6,
            source="synthetic-absolute-7d",
        )

        class FakeMam:
            state_dim = 25
            obs_horizon = 2
            position_q01 = np.asarray([-1.0, -1.0, -1.0], dtype=np.float32)
            position_q99 = np.asarray([1.0, 1.0, 1.0], dtype=np.float32)
            action_normalizer = normalizer

            @staticmethod
            def metadata():
                return {}

        class FakeStpm:
            state_dim = 25
            history_frames = 2
            state_paths = []
            camera_names = ["base_camera", "hand_camera"]

        reference = np.zeros((4, 8), dtype=np.float32)
        reference[:, 3:6] = np.asarray(
            [[0.0, 0.0, 0.0], [0.1, -0.2, 0.3], [0.2, -0.3, 0.4], [0.3, -0.4, 0.5]]
        )
        reference[:, 7] = np.linspace(0.0, 1.0, 4)
        reference_mask = np.zeros_like(reference)
        reference_mask[[0, -1], :7] = 1.0
        reference_mask[:, 7] = reference[:, 7]
        policy = abs6d_server.MAMInferencePolicyAbs6d(
            FakeMam(),
            FakeStpm(),
            reference,
            reference_mask,
            {},
            torch.device("cpu"),
        )
        self.assertEqual(policy.reference.shape, (4, 11))
        self.assertEqual(policy.reference_mask.shape, (4, 11))
        np.testing.assert_array_equal(policy.reference_mask[0, :10], np.ones(10))
        np.testing.assert_array_equal(policy.reference_mask[1, :10], np.zeros(10))

        physical_abs6d = absolute_euler_to_abs6d(
            np.asarray([[[0.2, -0.1, 0.4, 0.3, -0.2, 0.1, 0.02]]], dtype=np.float32)
        )
        normalized_abs6d = physical_abs6d.copy()
        original_predict = abs6d_server.base.MAMInferencePolicy.predict_action
        original_builder = abs6d_server.base.build_mas_conditioning
        abs6d_server.base.MAMInferencePolicy.predict_action = (
            lambda _self, _examples, **_kwargs: {
                "normalized_actions": physical_abs6d.copy(),
                "raw_normalized_actions": normalized_abs6d.copy(),
            }
        )
        try:
            result = policy.predict_action([{}])
        finally:
            abs6d_server.base.MAMInferencePolicy.predict_action = original_predict
        self.assertIs(abs6d_server.base.build_mas_conditioning, original_builder)
        self.assertEqual(result["normalized_actions"].shape, (1, 1, 7))
        self.assertEqual(result["raw_normalized_actions"].shape, (1, 1, 7))
        np.testing.assert_array_equal(result["abs6d_actions"], physical_abs6d)
        np.testing.assert_array_equal(
            result["abs6d_raw_normalized_actions"], normalized_abs6d
        )


if __name__ == "__main__":
    unittest.main()
