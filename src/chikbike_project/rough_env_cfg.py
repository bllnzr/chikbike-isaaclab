# Copyright (c) 2022-2025, The Isaac Lab Project Developers
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils import configclass

from . import mdp  # stock locomotion MDP + track_ang_vel_z_body_exp
from isaaclab_tasks.manager_based.locomotion.velocity.velocity_env_cfg import (
    LocomotionVelocityRoughEnvCfg,
    RewardsCfg,
)

from .chikbike_robot_cfg import CHIKBIKE_CFG


##
# Reward configuration
##


@configclass
class CHIKBIKERewards(RewardsCfg):
    """Reward terms for the CHIKBIKE velocity-tracking MDP."""

    # Strong penalty when an environment terminates because the robot falls / illegal contact happens.
    termination_penalty = RewTerm(func=mdp.is_terminated, weight=-200.0)

    # For this simple biped, do not punish vertical base velocity at first.
    # H1 disables this too. We can re-enable later if it learns to hop like an idiot.
    lin_vel_z_l2 = None

    # Track commanded x/y velocity in the yaw frame.
    track_lin_vel_xy_exp = RewTerm(
        func=mdp.track_lin_vel_xy_yaw_frame_exp,
        weight=1.0,
        params={"command_name": "base_velocity", "std": 0.5},
    )

    # Track commanded yaw velocity in world frame.
    track_ang_vel_z_exp = RewTerm(
        func=mdp.track_ang_vel_z_body_exp,
        weight=0.75,
        params={"command_name": "base_velocity", "std": 0.5},
    )

    # Reward useful biped stepping using the two foot bodies.
    feet_air_time = RewTerm(
        func=mdp.feet_air_time_positive_biped,
        weight=0.25,
        params={
            "command_name": "base_velocity",
            "sensor_cfg": SceneEntityCfg(
                "contact_forces",
                body_names=["left_feet_1", "right_feet_1"],
            ),
            "threshold": 0.4,
        },
    )

    # Penalize feet sliding while in contact with the ground.
    feet_slide = RewTerm(
        func=mdp.feet_slide,
        weight=-0.25,
        params={
            "sensor_cfg": SceneEntityCfg(
                "contact_forces",
                body_names=["left_feet_1", "right_feet_1"],
            ),
            "asset_cfg": SceneEntityCfg(
                "robot",
                body_names=["left_feet_1", "right_feet_1"],
            ),
        },
    )

    # Penalize all CHIKBIKE joints going near hard position limits.
    # We do not have clean ankle/hip/knee names yet, so use all Revolute joints.
    dof_pos_limits = RewTerm(
        func=mdp.joint_pos_limits,
        weight=-0.5,
        params={
            "asset_cfg": SceneEntityCfg(
                "robot",
                joint_names="Revolute.*",
            )
        },
    )

    # Very small penalty for moving far from the default joint pose.
    # Keep this weak: all six joints are useful for locomotion.
    joint_deviation_default = RewTerm(
        func=mdp.joint_deviation_l1,
        weight=-0.02,
        params={
            "asset_cfg": SceneEntityCfg(
                "robot",
                joint_names="Revolute.*",
            )
        },
    )

    # Penalize non-foot links touching the ground.
    undesired_contacts = RewTerm(
        func=mdp.undesired_contacts,
        weight=-1.0,
        params={
            "sensor_cfg": SceneEntityCfg(
                "contact_forces",
                body_names=[
                    "leftleg_up_1",
                    "leftleg_down_1",
                    "rightleg_up_1",
                    "rightleg_down_1",
                ],
            ),
            "threshold": 1.0,
        },
    )


##
# Environment configuration
##


@configclass
class CHIKBIKERoughEnvCfg(LocomotionVelocityRoughEnvCfg):
    """Rough-terrain velocity-tracking environment for CHIKBIKE."""

    rewards: CHIKBIKERewards = CHIKBIKERewards()

    def __post_init__(self):
        # Parent creates the generic locomotion MDP:
        # scene, commands, actions, observations, rewards, events, terminations.
        super().__post_init__()

        # ---------------------------------------------------------------------
        # Scene
        # ---------------------------------------------------------------------

        # Replace the generic/missing robot with the CHIKBIKE robot.
        self.scene.robot = CHIKBIKE_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")

        # Height scanner follows the base link.
        # In the flat env this scanner gets disabled anyway.
        if self.scene.height_scanner is not None:
            self.scene.height_scanner.prim_path = "{ENV_REGEX_NS}/Robot/base_link"

        # ---------------------------------------------------------------------
        # Randomization / reset behaviour
        # ---------------------------------------------------------------------

        # Disable random pushing for early training. We need it to stand/walk first.
        self.events.push_robot = None

        # Disable random extra mass until the basic robot works.
        self.events.add_base_mass = None

        # Disable COM randomization for now.
        self.events.base_com = None

        # Reset joints exactly to the default pose from CHIKBIKE_CFG.
        self.events.reset_robot_joints.params["position_range"] = (1.0, 1.0)

        # External force/torque event, if used, should apply to base_link.
        self.events.base_external_force_torque.params["asset_cfg"].body_names = ["base_link"]

        # Reset root pose with random x/y/yaw but zero initial velocity.
        self.events.reset_base.params = {
            "pose_range": {
                "x": (-0.5, 0.5),
                "y": (-0.5, 0.5),
                "yaw": (-3.14, 3.14),
            },
            "velocity_range": {
                "x": (0.0, 0.0),
                "y": (0.0, 0.0),
                "z": (0.0, 0.0),
                "roll": (0.0, 0.0),
                "pitch": (0.0, 0.0),
                "yaw": (0.0, 0.0),
            },
        }

        # ---------------------------------------------------------------------
        # Reward weights
        # ---------------------------------------------------------------------

        # Encourage upright body orientation.
        self.rewards.flat_orientation_l2.weight = -1.0

        # Do not punish torque yet. Imported robot mass/inertia may need tuning first.
        self.rewards.dof_torques_l2.weight = 0.0

        # Penalize action jitter, but gently.
        self.rewards.action_rate_l2.weight = -0.005

        # Penalize joint accelerations gently.
        self.rewards.dof_acc_l2.weight = -1.25e-7

        # ---------------------------------------------------------------------
        # Commands
        # ---------------------------------------------------------------------

        # Conservative first walking commands.
        # Later widen this to forward/back/yaw once standing is stable.
        self.commands.base_velocity.ranges.lin_vel_x = (0.0,0.0)
        self.commands.base_velocity.ranges.lin_vel_y = (-1, 1)
        self.commands.base_velocity.ranges.ang_vel_z = (-1.5, 1.5)

        # Heading command can stay available from the parent config.
        # If it causes weird behaviour, we can disable heading_command later.

        # ---------------------------------------------------------------------
        # Terminations
        # ---------------------------------------------------------------------

        # End episode if base_link hits the ground.
        self.terminations.base_contact.params["sensor_cfg"].body_names = ["base_link"]


@configclass
class CHIKBIKERoughEnvCfg_PLAY(CHIKBIKERoughEnvCfg):
    """Smaller CHIKBIKE rough-terrain environment for visualization/playback."""

    def __post_init__(self) -> None:
        super().__post_init__()

        self.scene.num_envs = 1
        self.scene.env_spacing = 2.5
        self.episode_length_s = 40.0

        # Important: make angular velocity command direct.
        self.commands.base_velocity.heading_command = False
        self.commands.base_velocity.rel_heading_envs = 0.0
        self.commands.base_velocity.rel_standing_envs = 0.0

        # Show command/debug markers.
        self.commands.base_velocity.debug_vis = True
        
        self.commands.base_velocity.resampling_time_range = (1.0e9, 1.0e9)

        # Pure turning test.
        self.commands.base_velocity.ranges.lin_vel_x = (0.0, 0.0)
        self.commands.base_velocity.ranges.lin_vel_y = (0, 0)
        self.commands.base_velocity.ranges.ang_vel_z = (0, 0)

        # Disable noise/randomization.
        self.observations.policy.enable_corruption = False

        # Remove pushes.
        self.events.base_external_force_torque = None
        self.events.push_robot = None
