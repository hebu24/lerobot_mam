import csv
import json
import sys
from pathlib import Path

import numpy as np
import pytest


ROOT = Path(__file__).resolve().parents[2]
MAM_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(MAM_ROOT))

from deployment.model_server.mam_models.mas_encoder import (  # noqa: E402
    MasConv1dEncoder,
    MasConv2dEncoder,
)
from deployment.model_server.mam_models.progress import build_mas_conditioning  # noqa: E402
from deployment.model_server.mam_models.trajectory import (  # noqa: E402
    ACTION_COLUMNS,
    load_action_normalizer,
    load_reference_trajectory,
)


def test_mas_encoder_checkpoint_shapes_match_training():
    training_root = ROOT / "examples" / "baselines" / "diffusion_policy"
    sys.path.insert(0, str(training_root))
    from models.mas_conv1d import MasConv1D
    from models.mas_conv2d import MasConv

    pairs = (
        (MasConv2dEncoder(output_dim=128), MasConv(in_channels=2, out_dim=128)),
        (
            MasConv1dEncoder(input_dim=8, output_dim=128),
            MasConv1D(in_channels=2, mas_dim=8, out_dim=128),
        ),
    )
    for deployment, training in pairs:
        deployed = deployment.state_dict()
        trained = training.state_dict()
        assert deployed.keys() == trained.keys()
        assert {key: tuple(value.shape) for key, value in deployed.items()} == {
            key: tuple(value.shape) for key, value in trained.items()
        }


def test_progress_window_matches_training_only_mas_semantics():
    reference = np.zeros((6, 8), dtype=np.float32)
    reference[:, 0] = np.arange(6, dtype=np.float32)
    reference[:, -1] = np.linspace(0, 1, 6, dtype=np.float32)
    mask = np.ones_like(reference)
    mask[:, -1] = reference[:, -1]
    result = build_mas_conditioning(
        reference,
        mask,
        current_progress=0.62,
        obs_horizon=2,
        trajectory_length=6,
        long_backward=1,
        long_forward=2,
        short_horizon=2,
    )
    # delta=0.2 -> anchor progress [0.42, 0.62] -> nearest reference [2, 3].
    np.testing.assert_array_equal(result.anchor_indices, [2, 3])
    np.testing.assert_allclose(result.long_value.reshape(2, 3, 8)[:, :, 0], [[1, 2, 3], [2, 3, 4]])
    np.testing.assert_allclose(result.short_value.reshape(2, 2, 8)[:, :, 0], [[2, 3], [3, 4]])
    np.testing.assert_allclose(
        result.long_mask.reshape(2, 3, 8)[:, :, -1],
        result.long_value.reshape(2, 3, 8)[:, :, -1],
    )


def test_recorder_csv_is_resampled_normalized_and_augmented(tmp_path):
    normalizer_file = tmp_path / "action_norm.json"
    normalizer_file.write_text(
        json.dumps(
            {
                "q01": [-1, -1, -1, -1, -1, -1, -1],
                "q99": [1, 1, 1, 1, 1, 1, 1],
                "normalized_action_dims": [0, 1, 2, 3, 4, 5],
            }
        ),
        encoding="utf-8",
    )
    csv_file = tmp_path / "record.csv"
    with csv_file.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=["elapsed_s", *ACTION_COLUMNS])
        writer.writeheader()
        for index, elapsed in enumerate((0.0, 0.1, 0.2)):
            values = [0.1 * index, 0.0, 0.0, 0.0, 0.0, 0.1 * index, -1.0 + index]
            writer.writerow({
                "elapsed_s": elapsed,
                **dict(zip(ACTION_COLUMNS, values, strict=True)),
            })
    normalizer = load_action_normalizer(normalizer_file)
    reference, mask, metadata = load_reference_trajectory(
        csv_file, normalizer, policy_hz=10
    )
    assert reference.shape == (3, 8)
    assert mask.shape == reference.shape
    np.testing.assert_allclose(reference[:, -1], [0.0, 0.5, 1.0])
    np.testing.assert_allclose(mask[:, -1], reference[:, -1])
    # Gripper remains in its training encoding and is not q99 normalized.
    np.testing.assert_allclose(reference[:, 6], [-1.0, 0.0, 1.0])
    assert metadata["source_samples"] == metadata["resampled_samples"] == 3


def test_raw_only_csv_is_rejected(tmp_path):
    normalizer_file = tmp_path / "action_norm.json"
    normalizer_file.write_text(
        json.dumps({"q01": [-1] * 7, "q99": [1] * 7}),
        encoding="utf-8",
    )
    csv_file = tmp_path / "raw.csv"
    csv_file.write_text("elapsed_s,raw_eef_x\n0,0\n1,1\n", encoding="utf-8")
    with pytest.raises(ValueError, match="training-aligned"):
        load_reference_trajectory(csv_file, load_action_normalizer(normalizer_file))


def test_action_q99_takes_precedence_over_true_min_max(tmp_path):
    stats_file = tmp_path / "stats.json"
    stats_file.write_text(
        json.dumps(
            {
                "action": {
                    "min": [-10.0] * 7,
                    "max": [10.0] * 7,
                    "q01": [-1.0] * 7,
                    "q99": [1.0] * 7,
                }
            }
        ),
        encoding="utf-8",
    )
    normalizer = load_action_normalizer(stats_file)
    normalized = normalizer.normalize(np.asarray([[0.5] * 7], dtype=np.float32))
    np.testing.assert_allclose(normalized[0, :6], 0.5)
    assert normalized[0, 6] == pytest.approx(0.5)
