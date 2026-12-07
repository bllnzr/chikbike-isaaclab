<div align="center">

# CHIKBIKE

**A custom biped I designed in CAD that learned to walk, run and turn through reinforcement learning, from a blank sketch to a keyboard-driven policy in NVIDIA Isaac Lab.**

[![Isaac Sim](https://img.shields.io/badge/Isaac%20Sim-5.0-76B900?logo=nvidia&logoColor=white)](https://developer.nvidia.com/isaac/sim)
[![Isaac Lab](https://img.shields.io/badge/Isaac%20Lab-2.2.1-76B900)](https://github.com/isaac-sim/IsaacLab)
[![RL](https://img.shields.io/badge/RL-PPO%20(RSL--RL)-E8710A)](https://github.com/leggedrobotics/rsl_rl)
[![Python](https://img.shields.io/badge/python-3.11-3776AB?logo=python&logoColor=white)](environment.json)
[![License](https://img.shields.io/badge/license-MIT-green)](LICENSE)

<img src="docs/media/chikbike-demo.gif" width="100%" alt="CHIKBIKE running, turning and walking under keyboard control in a custom scene">

<sub>The bundled policy (<code>model_600.pt</code>) under live keyboard teleoperation in a custom scene, at 1.5× speed. <a href="docs/media/chikbike-demo.mp4">MP4 version</a>.</sub>

</div>

---

## Highlights

- **An original robot.** CHIKBIKE was designed from scratch in Fusion, with a central body and two three-link legs, and taken through CAD → URDF/XACRO → USD into Isaac Sim.
- **No hand-written gait.** There are no reference trajectories or scripted footsteps. A PPO policy learns to track velocity commands from reward signals alone, across thousands of parallel simulations on one GPU.
- **Interactive control.** The same policy is driven live from the keyboard (walk, run, turn, strafe) in a hand-built scene, with no retraining for the new environment.
- **Pretrained policy included.** `./run.sh play` works straight after cloning.
- **Reproducible by construction.** The stack is pinned to an exact Isaac Lab commit, the checkpoint is verified by SHA-256, the task runs on **unmodified** Isaac Lab, and CI checks every asset path, mesh, USD layer and reward term without needing a GPU.
- **ROS 2 ready description.** The `assets/` folder doubles as a ROS 2 `CHIKBIKE_description` package with RViz and Gazebo launch files.

---

## How it works

```mermaid
flowchart LR
    CAD[Fusion CAD<br/>original design] --> URDF[URDF / XACRO<br/>+ STL meshes]
    URDF --> USD[USD articulation<br/>Isaac Lab convert_urdf]
    USD --> ENV[Isaac Lab<br/>ManagerBasedRLEnv<br/>thousands of parallel envs]
    ENV <--> PPO[PPO · RSL-RL<br/>actor-critic MLP]
    PPO --> CKPT[(model_600.pt)]
    CKPT --> PLAY[Playback · flat ground]
    CKPT --> TELE[Keyboard teleop<br/>custom USD scene]
```

At run time, the policy closes the loop at 50 Hz:

```mermaid
flowchart LR
    K[Keyboard<br/>W A S D Q E X] --> C[Velocity command<br/>v_x, v_y, ω_z]
    C --> O[Observation · 30-D]
    S[Robot state] --> O
    O --> P[Policy MLP<br/>128-128-128, ELU]
    P --> A[6 joint position targets]
    A --> PD[Implicit PD actuators] --> PH[PhysX · 200 Hz] --> S
```

---

## The robot

<p align="center"><img src="docs/figures/collision-geometry.png" width="85%" alt="CHIKBIKE legs with collision geometry shown in Isaac Sim"></p>

| | |
|---|---|
| Morphology | Central body + two legs, each with upper leg, lower leg and foot |
| Actuated joints | 6 revolute (`Revolute_1` … `Revolute_6`) |
| Actuators | Implicit PD. Stiffness 80 / 80 / 60, damping 6 / 6 / 4 per leg (same order as the joint list), effort limit 250, armature 0.01 |
| Collision | Convex hulls per link; self-collision off |
| Frames | Z-up stage; the robot's local **Y axis is forward** |
| Spawn height | 0.65 m |
| Sources | `assets/urdf/` (URDF, XACRO), `assets/meshes/` (STL), `assets/CHIKBIKE.usd` + `configuration/` layers |

---

## Learning setup

The task is derived from Isaac Lab's locomotion velocity-tracking environment (`src/chikbike_project/`).

| | |
|---|---|
| **Observation (30-D)** | base linear velocity (3), base angular velocity (3), projected gravity (3), velocity command (3), joint positions (6), joint velocities (6), last action (6) |
| **Action (6-D)** | Joint position targets, scaled by 0.5 around the default pose |
| **Timing** | Physics 200 Hz (`dt = 0.005`), policy 50 Hz (decimation 4), 20 s episodes |
| **Commands** | Forward/backward speed `v_y ∈ [−1, 1]` m/s; yaw from Isaac Lab's heading controller, clipped to ±1.5 rad/s; resampled every 10 s; 2 % of envs told to stand still |
| **Terminations** | Time-out, or `base_link` touching the ground |
| **Resets** | Random x, y within ±0.5 m and random yaw; zero initial velocity; default joint pose |
| **Randomisation** | Pushes, added mass and COM shifts are **off** for this stage: learn to walk first |

**Reward terms** (flat-ground task):

| Term | Weight | Purpose |
|---|---:|---|
| `track_lin_vel_xy_exp` | **+1.0** | Track commanded planar velocity (yaw frame, σ = 0.5) |
| `feet_air_time` | **+1.0** | Reward real steps: foot air time above 0.6 s (biped variant) |
| `track_ang_vel_z_exp` | **+0.75** | Track commanded yaw rate (body frame, σ = 0.5) |
| `termination_penalty` | −200 | Falling ends the episode, expensively |
| `flat_orientation_l2` | −1.0 | Keep the body level |
| `undesired_contacts` | −1.0 | Legs (not feet) must not touch the ground |
| `dof_pos_limits` | −0.5 | Stay away from joint limits |
| `feet_slide` | −0.25 | No skating while a foot is in contact |
| `ang_vel_xy_l2` | −0.05 | Damp roll/pitch rates |
| `joint_deviation_default` | −0.02 | Weak pull towards the default pose |
| `action_rate_l2` | −0.005 | Smooth actions |
| `dof_acc_l2` | −1.25e-7 | Smooth joint accelerations |

Vertical-velocity and torque penalties are deliberately disabled, so the policy can find its own gait before mass and inertia are tuned.

**PPO** (`agents/rsl_rl_ppo_cfg.py`): actor and critic MLPs 128-128-128 (ELU) · 24 steps/env per update · 5 epochs × 4 mini-batches · lr 1e-3, adaptive (target KL 0.01) · clip 0.2 · γ = 0.99 · λ = 0.95 · entropy 0.01.

<p align="center"><img src="docs/figures/parallel-envs.png" width="85%" alt="Several CHIKBIKE instances with velocity command arrows"></p>
<p align="center"><sub>Parallel environments with commanded (green) and measured (blue) velocity arrows.</sub></p>

---

## Quick start

**Prerequisites:** Linux, an NVIDIA RTX GPU, and Isaac Sim 5.0 + Isaac Lab 2.2.1 with RSL-RL ([install guide](https://isaac-sim.github.io/IsaacLab/)). See [Reproducibility](#reproducibility) for the exact versions.

```bash
git clone https://github.com/bllnzr/chikbike-isaaclab.git && cd chikbike-isaaclab
export ISAACLAB_ROOT=/path/to/IsaacLab        # defaults to ~/IsaacLab
# export ISAACLAB_VENV=/path/to/venv          # if your env isn't already active

./run.sh play                                 # bundled policy, flat ground
./run.sh teleop                               # drive it from the keyboard
./run.sh train --num_envs 2048 --max_iterations 1500 --run_name my_run
./run.sh scene                                # teleop in a custom USD scene (see below)
```

`run.sh` puts `src/` on `PYTHONPATH` and calls Isaac Lab's launcher, so Isaac Lab itself needs no changes. To use another checkpoint: `./run.sh play --checkpoint /abs/path/model_N.pt`.

### Keyboard controls (`teleop`, `scene`)

| Key | Command |
|---|---|
| **W** / **S** | Forward / backward, 1.0 m/s along local Y |
| **A** / **D** | Turn left / right, 1.0 rad/s |
| **Q** / **E** | Strafe, 0.15 m/s |
| **X** | Stop |

Hold a key to keep moving: the command drops to zero when no key is pressed. The terminal running the script needs keyboard focus.

### Custom scene

`./run.sh scene` loads `assets/CHIKBIKE_Scene.usd`, which pulls its environment from `assets/maps/the_skeld/scene.usd`. The demo used a fan-made model of The Skeld from *Among Us*. It's third-party content, so it isn't included, but any USD environment with a walkable, collidable floor works. See [`assets/maps/README.md`](assets/maps/README.md).

---

## Repository layout

```
.
├── assets/                  Robot description (also a ROS 2 package)
│   ├── CHIKBIKE.usd         Robot entry layer → configuration/*.usd
│   ├── CHIKBIKE_Scene.usd   Teleop scene (map payload: maps/the_skeld/)
│   ├── urdf/  meshes/       Source URDF/XACRO and STL meshes
│   └── launch/  config/     RViz and Gazebo launch files
├── src/chikbike_project/
│   ├── __init__.py          Gym task registration
│   ├── chikbike_robot_cfg.py  Articulation and actuators
│   ├── rough_env_cfg.py     Rewards, commands, resets, terminations
│   ├── flat_env_cfg.py      Flat-ground, play and scene variants
│   ├── mdp.py               Stock locomotion MDP + body-frame yaw reward
│   └── agents/              RSL-RL (and skrl) PPO configs
├── scripts/rsl_rl/          train.py, play.py, play_chikbike_teleop.py
├── checkpoints/model.pt     Bundled policy
├── environment.json         Pinned versions and checkpoint provenance
├── tests/                   Simulator-free reproducibility checks
└── run.sh                   One-command launcher
```

Registered tasks: `ChikbikePublic-Isaac-Velocity-Flat-CHIKBIKE-v0` (train), `…-Flat-CHIKBIKE-Play-v0`, `…-Scene-CHIKBIKE-Play-v0`.

---

## Reproducibility

| Component | Version |
|---|---|
| Isaac Lab | `v2.2.1-97-g1103a0f38f` ([`1103a0f`](https://github.com/isaac-sim/IsaacLab/commit/1103a0f38f0ca480ff739944cf829c989f5cb8cf)) |
| Isaac Sim | 5.0.0 (pip) |
| RSL-RL | 3.0.1 |
| PyTorch | 2.7.0 + CUDA 12.8 |
| Python | 3.11 |

The full package list is in [`environment.json`](environment.json). Use this stack rather than the latest releases.

**Checkpoint:** `model_600.pt` from the run `2026-07-09_16-48-09_turnandrun` (experiment `chick_flat`), SHA-256 `78e08739…3964a`. The test suite verifies it.

**Runs on stock Isaac Lab.** The original workstation had a custom `track_ang_vel_z_body_exp` reward in its local copy of Isaac Lab. It now lives in `src/chikbike_project/mdp.py`, and a test fails if the task ever references an MDP term that isn't in stock Isaac Lab or that module.

```bash
pip install pytest usd-core && pytest     # no GPU or Isaac Sim needed
```

---

## Limitations

- **Simulation only.** CHIKBIKE has not been built or deployed on hardware.
- **No quantitative benchmark.** There are no published success rates or tracking errors yet; the demo is qualitative.
- **Release-candidate checkpoint.** `model_600.pt` is the latest checkpoint of the run, not a selected best. The sources here are the current configuration, which may differ slightly from the one that produced the checkpoint.
- **Physical parameters not audited.** The CAD-exported URDF gives `base_link` a mass of about 129 kg against roughly 1.6 kg per leg. Check the masses and inertias in the USD before drawing physical conclusions.
- **Rebuilt reward term.** `track_ang_vel_z_body_exp` is rebuilt as standard body-frame yaw-rate tracking. If the workstation version differed, retraining may not match exactly, though playback is unaffected.

## Roadmap

- [ ] Register and train the rough-terrain variant (`CHIKBIKERoughEnvCfg` already exists)
- [ ] Turn on domain randomisation (pushes, mass, friction) for robustness
- [ ] Wider command ranges: strafing and simultaneous turn-and-run in training
- [ ] Quantitative evaluation: velocity-tracking error and fall rate
- [ ] Audit mass and inertia properties
- [ ] Sim-to-real: physical prototype and a ROS 2 control bridge

---

## License and acknowledgements

Original work (robot design, task configuration, launcher, tests) is released under the [MIT License](LICENSE). Files derived from Isaac Lab keep their BSD-3-Clause headers; see [`licenses/`](licenses/). Third-party scene assets are not included.

Built with [NVIDIA Isaac Sim](https://developer.nvidia.com/isaac/sim), [Isaac Lab](https://github.com/isaac-sim/IsaacLab) and [RSL-RL](https://github.com/leggedrobotics/rsl_rl). The training scripts are adapted from Isaac Lab's RSL-RL workflow.
