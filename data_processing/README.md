# GeomVLA data-processing utilities

## Normalization stats

Use `compute_normalization_stats.py` as the single entry point for training-time
normalization JSONs.

By default, outputs are written to `stats/`:

- `stats/<benchmark>_scene_trajectory_normalization_stats.json`
- `stats/<benchmark>_action_normalization_stats.json`
- `stats/<benchmark>_joint_action_normalization_stats.json`

Scene-trajectory denoiser stats:

```bash
python data_processing/compute_normalization_stats.py \
  --benchmark calvin \
  --mode scene_trajectory \
  --source-root /path/to/calvin/motion_annotations \
  --source-kind npz
```

```bash
python data_processing/compute_normalization_stats.py \
  --benchmark libero \
  --mode scene_trajectory \
  --source-root /path/to/libero_motion_zarr
```

```bash
python data_processing/compute_normalization_stats.py \
  --benchmark robotwin2 \
  --mode scene_trajectory \
  --source-root /path/to/robotwin2_motion_zarr/train_rechunked8.zarr
```

Use `--output-json /path/to/file.json` to override the default output path.

The SceneTrajectoryDenoiser training configs expect these default `stats/`
paths, so no extra flag is needed if you use the default output names.

Action rel-action stats:

```bash
python data_processing/compute_normalization_stats.py \
  --benchmark calvin \
  --mode action \
  --source-root /path/to/calvin_zarr
```

```bash
python data_processing/compute_normalization_stats.py \
  --benchmark libero \
  --mode action \
  --source-root /path/to/libero_zarr
```

```bash
python data_processing/compute_normalization_stats.py \
  --benchmark robotwin2 \
  --mode action \
  --source-root /path/to/robotwin2_zarr
```

Conventions:

- `calvin` action labels are `xyz + XYZ Euler + gripper`.
- `libero` action labels are `xyz + axis-angle + signed gripper command`.
- `robotwin2` action labels are `anchor-relative xyz + relative quat_wxyz + binary openness`.

The `scene_trajectory` JSON schema is consumed directly by the scene-model
configs. The `action` output includes full relative-action statistics plus a
`training_normalization_range` block showing the current trainer range and a
percentile-derived suggestion.

Action-denoiser training does not automatically consume the action stats JSONs
for the current fixed, checkpoint-compatible ranges:

- CALVIN uses fixed Euler rel-action ranges in `utils/trainers/calvin.py`.
- LIBERO uses fixed xyz + axis-angle ranges in `utils/trainers/libero.py`.
- RoboTwin2 uses fixed anchor-relative xyz, internal 6D rotation, and openness
  ranges in `utils/trainers/robotwin2.py`.

For these cases, the action stats file is useful for auditing the fixed ranges,
not required for training or inference.

Scene-trajectory statistics default to the 0.5th and 99.5th percentiles. The
matching YAML config loads the default JSON automatically, stores the resulting
normalization buffers in the scene checkpoint, and keeps the 2x normalized
clamp used by the released checkpoints.

## Joint-action data

Joint-angle training uses the same observations and Cartesian targets as
action-denoiser training, plus two arrays in the same Zarr store. All arrays
must share the same sample dimension.

| Array | Shape | Contents |
| --- | --- | --- |
| `rel_joint_action` | `(N, T, hands, joints + 1)` | Future arm-joint deltas in radians, followed by gripper command |
| `proprioception_joint` | `(N, history, hands, joints + 1)` | Absolute arm joints in radians, followed by gripper state |

For each chunk beginning at step `t`, subtract the arm joint angles at `t`
from every future arm joint waypoint. Use the same observations, history,
future indices and episode boundaries as the Cartesian targets.

| Benchmark | Hands | Arm joints per hand | Gripper fields |
| --- | ---: | ---: | --- |
| CALVIN | 1 | 7 | Binary openness (1 = open) |
| LIBERO | 1 | 7 | Signed action command (-1 = open, +1 = close), continuous finger width in proprioception |
| RoboTwin2.0 | 2 | 6 | Binary openness (1 = open) |

For LIBERO, use the Franka arm position from each demonstration's Mujoco
state, with future positions from steps `t+1` through `t+10`. Keep gripper
commands from the original OSC actions at steps `t` through `t+9` (use
`source_actions` when available) and the same oldest-to-current history as
the Cartesian proprioception. The dataset converts both gripper fields to
binary openness during loading.

Compute joint range statistics from a training Zarr store with:

```bash
python data_processing/compute_normalization_stats.py \
  --benchmark libero \
  --mode joint_action \
  --source-root /path/to/joint_train.zarr
```

Joint normalization uses symmetric ranges based on the 99.9th percentile of
absolute arm-joint deltas with a 15% margin. LIBERO computes these statistics
from its training store when starting a new joint run. CALVIN and RoboTwin2.0
use the fixed ranges from the original joint training configurations. Joint
checkpoints store their own normalization ranges for resume and evaluation.
