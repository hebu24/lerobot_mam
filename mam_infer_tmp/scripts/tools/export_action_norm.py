#!/usr/bin/env python3
"""Export the q99 action normalization contract from a preprocessed training H5."""

import argparse
import json
from pathlib import Path

import h5py
import numpy as np


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("input_h5")
    parser.add_argument("output_json", nargs="?", default="action_norm.json")
    args = parser.parse_args()
    with h5py.File(args.input_h5, "r") as handle:
        if "meta/action_q01" in handle and "meta/action_q99" in handle:
            q01 = np.asarray(handle["meta/action_q01"][...], dtype=np.float32)
            q99 = np.asarray(handle["meta/action_q99"][...], dtype=np.float32)
        else:
            if "meta/action_robust_margin" not in handle:
                raise ValueError(
                    "input H5 only has ambiguous action_min/action_max fields; "
                    "q99 export requires action_q01/action_q99 or "
                    "action_robust_margin=0.01"
                )
            margin = float(handle["meta/action_robust_margin"][()])
            if not np.isclose(margin, 0.01, rtol=0.0, atol=1e-6):
                raise ValueError(
                    f"input H5 uses action_robust_margin={margin:g}, expected 0.01 for q99"
                )
            q01 = np.asarray(handle["meta/action_min"][...], dtype=np.float32)
            q99 = np.asarray(handle["meta/action_max"][...], dtype=np.float32)
        if "meta/normalized_action_dims" in handle:
            normalized_dims = np.asarray(
                handle["meta/normalized_action_dims"][...], dtype=np.int32
            ).tolist()
        else:
            normalized_dims = list(range(min(6, q01.size)))
    if normalized_dims != list(range(len(normalized_dims))) or len(normalized_dims) > 6:
        raise ValueError(f"unsupported normalized_action_dims: {normalized_dims}")
    payload = {
        "normalization_mode": "q99",
        "q01": q01.tolist(),
        "q99": q99.tolist(),
        "normalized_action_dims": normalized_dims,
        "source_h5": str(Path(args.input_h5).expanduser().resolve()),
    }
    output = Path(args.output_json)
    output.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(output.resolve())


if __name__ == "__main__":
    main()
