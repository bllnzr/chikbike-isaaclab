# Copyright (c) 2022-2025, The Isaac Lab Project Developers
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Configuration for the CHIKBIKE biped robot."""

from chikbike_project.asset_paths import ASSET_DIR
from pathlib import Path

import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets.articulation import ArticulationCfg


##
# Local asset path
##

CHIKBIKE_USD_PATH = (
    (ASSET_DIR / 'CHIKBIKE.usd')
)


##
# Robot configuration
##

CHIKBIKE_CFG = ArticulationCfg(
    spawn=sim_utils.UsdFileCfg(
        usd_path=str(CHIKBIKE_USD_PATH),
        activate_contact_sensors=True,
        rigid_props=sim_utils.RigidBodyPropertiesCfg(
            disable_gravity=False,
            retain_accelerations=False,
            linear_damping=0.0,
            angular_damping=0.0,
            max_linear_velocity=1000.0,
            max_angular_velocity=1000.0,
            max_depenetration_velocity=1.0,
        ),
        articulation_props=sim_utils.ArticulationRootPropertiesCfg(
            enabled_self_collisions=False,
            solver_position_iteration_count=8,
            solver_velocity_iteration_count=4,
        ),
    ),
    init_state=ArticulationCfg.InitialStateCfg(
        pos=(0.0, 0.0, 0.65),
        
        joint_pos={
            # These regexes should match both names like:
            # "Revolute 1" and "Revolute_1"
            "Revolute_1": 0.0,
            "Revolute_2": 0.0,
            "Revolute_3": 0.0,
            "Revolute_4": 0.0,
            "Revolute_5": 0.0,
            "Revolute_6": 0.0,
        },
        joint_vel={
            ".*": 0.0,
        },
    ),
    soft_joint_pos_limit_factor=0.9,
    actuators={
        "legs": ImplicitActuatorCfg(
            joint_names_expr=[
                "Revolute.*",
            ],
            effort_limit_sim=250.0,
            stiffness={
                "Revolute_1": 80.0,
                "Revolute_2": 80.0,
                "Revolute_3": 60.0,
                "Revolute_4": 80.0,
                "Revolute_5": 80.0,
                "Revolute_6": 60.0,
            },
            damping={
                "Revolute_1": 6.0,
                "Revolute_2": 6.0,
                "Revolute_3": 4.0,
                "Revolute_4": 6.0,
                "Revolute_5": 6.0,
                "Revolute_6": 4.0,
            },
            armature=0.01,
        ),
    },
)
"""Configuration for the CHIKBIKE biped robot."""
