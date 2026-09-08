import csv
import json
import sys
from pathlib import Path

import numpy as np
import pytest


MAM_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(MAM_ROOT))

from deployment.model_server.mam_models.trajectory import (  # noqa: E402
    ACTION_COLUMNS,
    load_action_normalizer,
    load_reference_trajectory,
)


def test_resample_grid_never_extrapolates_past_last_rotation(tmp_path):
    norm = tmp_path / "norm.json"
    norm.write_text(
        json.dumps({"q01": [-1] * 7, "q99": [1] * 7}),
        encoding="utf-8",
    )
    record = tmp_path / "record.csv"
    with record.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=["elapsed_s", *ACTION_COLUMNS])
        writer.writeheader()
        for time_value in (0.0, 0.095, 0.195):
            writer.writerow(
                {"elapsed_s": time_value, **dict.fromkeys(ACTION_COLUMNS, 0.0)}
            )
    reference, mask, _ = load_reference_trajectory(
        record, load_action_normalizer(norm), policy_hz=10.0
    )
    # 0.195 s is not on the 10-Hz grid; the real demonstrated endpoint is
    # appended instead of silently dropping the final pose.
    assert reference.shape == mask.shape == (3, 8)
    assert np.all(np.isfinite(reference))
    np.testing.assert_allclose(reference[:, -1], [0.0, 0.5, 1.0])


def test_legacy_csv_rejects_gripper_outside_physical_contract(tmp_path):
    norm = tmp_path / "norm.json"
    norm.write_text(
        json.dumps({"q01": [-1] * 7, "q99": [1] * 7}),
        encoding="utf-8",
    )
    record = tmp_path / "bad_gripper.csv"
    with record.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=["elapsed_s", *ACTION_COLUMNS])
        writer.writeheader()
        for time_value, gripper in ((0.0, -1.0), (0.1, 1.01)):
            action = dict.fromkeys(ACTION_COLUMNS, 0.0)
            action[ACTION_COLUMNS[6]] = gripper
            writer.writerow({"elapsed_s": time_value, **action})

    with pytest.raises(ValueError, match=r"raw gripper.*expected \[-1,1\]"):
        load_reference_trajectory(
            record, load_action_normalizer(norm), policy_hz=10.0
        )
