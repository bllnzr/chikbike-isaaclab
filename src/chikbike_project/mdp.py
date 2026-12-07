# Copyright (c) 2022-2025, The Isaac Lab Project Developers
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""MDP terms for the CHIKBIKE task.

Re-exports Isaac Lab's locomotion-velocity MDP and adds the one term CHIKBIKE
uses that stock Isaac Lab does not ship.

Isaac Lab v2.2.1-97-g1103a0f38f has ``track_ang_vel_z_world_exp`` (world-frame
yaw rate) in the locomotion MDP, and ``track_ang_vel_z_exp`` (body-frame yaw
rate) in ``isaaclab.envs.mdp``. The original workstation added
``track_ang_vel_z_body_exp`` to its local copy of Isaac Lab's ``rewards.py``.
It is defined here instead, so the task runs on an unmodified Isaac Lab
checkout.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from isaaclab.managers import SceneEntityCfg
from isaaclab_tasks.manager_based.locomotion.velocity.mdp import *  # noqa: F401, F403

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def track_ang_vel_z_body_exp(
    env: ManagerBasedRLEnv,
    command_name: str,
    std: float,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Reward tracking of the commanded yaw rate in the robot body frame.

    ``exp(-(w_cmd - w_body_z)^2 / std^2)``. Unlike the world-frame variant,
    this stays correct while the base pitches or rolls during a stride.
    """
    asset = env.scene[asset_cfg.name]
    ang_vel_error = torch.square(
        env.command_manager.get_command(command_name)[:, 2] - asset.data.root_ang_vel_b[:, 2]
    )
    return torch.exp(-ang_vel_error / std**2)
