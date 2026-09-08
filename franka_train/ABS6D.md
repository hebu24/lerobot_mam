# Franka absolute row-Rotation6D MAM

This is an isolated third action pipeline. It does not change the legacy
absolute-Euler or relative-UMI entrypoints.

## Contract

- Source/reference wire action: absolute 7D
  `[x, y, z, intrinsic_X, intrinsic_Y, intrinsic_Z, gripper]`.
- Model action: absolute 10D
  `[x, y, z, r00, r01, r02, r10, r11, r12, gripper]`.
- The six rotation values are the first two **rows** of the absolute rotation
  matrix in the robot-base frame.
- Model MAS step: 10D action plus progress, for 11 dimensions total.
- Only absolute xyz (dimensions 0, 1, 2) uses robust min-max normalization.
  Rotation-6D and gripper are left unchanged.
- Decoding applies Gram--Schmidt to the two predicted rows before returning a
  canonical intrinsic-XYZ Euler action to the existing client.

## Training

The wrapper preprocesses a separate HDF5 and then selects the single- or
multi-GPU entrypoint:

```bash
RAW_DEMO_H5=/path/raw.h5 \
DEMO_PATH=/path/task_abs6d_train.h5 \
MASK_TYPE=pose_motion_planning \
RETAIN_RATIO=0.01 \
MASK_INCLUDE_ENDPOINTS=true \
ACTION_ROBUST_MARGIN=0.01 \
ACTION_ROTATION_ROBUST_MARGIN=0.001 \
ABS6D_POSITION_ROBUST_MARGIN=0.01 \
EXP_NAME=FrankaReal_task_abs6d \
NUM_DEMOS=100 \
NPROC_PER_NODE=8 \
BATCH_SIZE=12 \
bash franka_train/run_train_mam_franka_abs6d.sh
```

The checked water reproduction (100 demonstrations, minimum two random pose
rows plus endpoints, 8 A10 GPUs, per-GPU batch 12/global batch 96, learning
rate `5e-5`, 100k steps, and all other original pose0.01 settings) has a
dedicated launcher:

```bash
bash franka_train/launch_mamwater_pose0p01_abs6d_a10x8_20260903.sh
```

For eight A800 GPUs with the same global batch and training configuration, use:

```bash
bash franka_train/launch_mamwater_pose0p01_abs6d_a800x8_20260903.sh
```

Both launchers write their checkpoints to the shared project directory
`/cephfs/shared/Yanbang/maniskill/runs/<experiment-name>/`. The generated HDF5
is also shared under `/cephfs/shared/Yanbang/maniskill/franka_train/data/franka_mam/`,
and launcher logs/status are stored in a matching `_queue_mamwater_pose0p01_abs6d_*`
directory under `runs/`. Set `ABS6D_H5` only when the generated dataset needs an
explicit alternate shared path.

`DEMO_PATH` must contain `abs6d`. Checkpoints strictly embed
`contract_type=franka_mam_abs6d_training` and cannot be loaded by the legacy or
UMI servers. Training completion writes an abs6d `action_norm.json` and the
usual `state_norm.json` beside the checkpoints. The abs6d action file contains
three model-side xyz bounds (`normalized_action_dims=[0,1,2]`); it is not the
legacy absolute-7D normalizer used to materialize a reference session.

## Deployment

`ACTION_NORM` below is deliberately the existing absolute-7D normalizer bound
to the materialized reference session. Absolute xyz statistics for the 10D
model are read from the checkpoint contract, not from this reference artifact.

```bash
export STPM_CKPT=/path/stpm.pt
export MAM_CKPT=/path/abs6d/latest.pt
export MAS_TRAJECTORY=/path/materialized_reference_session
export ACTION_NORM=/path/reference_absolute_7d_action_norm.json
export DINO_PATH=/path/dinov2-small

bash mam-realworld-infer/start_mam_abs6d.sh check
bash mam-realworld-infer/start_mam_abs6d.sh server
bash mam-realworld-infer/start_mam_abs6d.sh dry
```

The client-facing action remains physical absolute 7D for compatibility.
