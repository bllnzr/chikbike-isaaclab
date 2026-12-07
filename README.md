# CHIKBIKE — biped locomotion

An external Isaac Lab project extracted from the working CHIKBIKE velocity-tracking task.

## Prerequisites

- Linux, NVIDIA RTX GPU and a supported driver for your Isaac Sim release.
- Compatible Isaac Sim and Isaac Lab checkout with RSL-RL installed. See [Isaac Lab installation](https://isaac-sim.github.io/IsaacLab/).
- Original Isaac Lab revision: `v2.2.1-97-g1103a0f38f` (`1103a0f38f0ca480ff739944cf829c989f5cb8cf`). See `environment.json` for captured package versions. Reproduce that stack, not an arbitrary latest version.
- Git LFS installed before cloning large assets or checkpoints. Run `git lfs pull` after cloning.

## Quick start

Activate your working Isaac Lab Python environment, then from this repository:

```bash
export ISAACLAB_ROOT=/path/to/IsaacLab
# Optional if the environment is not already active:
# export ISAACLAB_VENV=/path/to/venv
./run.sh play
./run.sh teleop
./run.sh train --num_envs 2048 --max_iterations 1500 --run_name first_run
```

`./run.sh scene` is available if a scene task and teleop script are present. To select a specific checkpoint, use `./run.sh play --checkpoint /absolute/path/model_N.pt`. The launcher injects `src/` on PYTHONPATH; no edits to Isaac Lab are required. An optional editable install is `python -m pip install -e . --no-deps` (keep the checkout; assets are not packaged into a wheel).

## Project layout

- `assets/`: robot USD and sidecar layers, meshes, source URDF/XACRO and optional environment USD. Keep the directory structure intact.
- `src/chikbike_project/`: task registration, articulation configuration, environment/rewards and agent settings.
- `scripts/rsl_rl/`: copied training, playback and teleop launchers.
- `checkpoints/`: optional chosen model.
- `environment.json`: source versions and checkpoint provenance.

The exported task IDs have a `ChikbikePublic-` prefix to avoid collision with the original in-tree task. The original command convention was Y-forward; verify the current configuration and teleop code before documenting controls.

## Caveats

This export preserves current source files, not necessarily the exact configuration used for an older checkpoint. Verify joint order, observation layout, command ranges and USD version. Binary USD layers can hide external dependencies: open both robot and scene in Isaac Sim and verify references, textures, colliders and asset rights. Review the local export audit and remove absolute paths. The original workstation used a legacy driver-verification workaround; that is not a supported installation fix and is not applied automatically.

## Publication checklist

Test playback and short training on an unmodified compatible Isaac Lab checkout. Verify the checkpoint, teleop, scene and dependencies. Choose a license for your own work and check third-party asset permissions. Keep original upstream notices. Do not commit credentials, private assets, virtual environments or training logs.
