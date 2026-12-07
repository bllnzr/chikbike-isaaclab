from chikbike_project.asset_paths import ASSET_DIR
from isaaclab.utils import configclass

from .rough_env_cfg import CHIKBIKERoughEnvCfg
from .rough_env_cfg import CHIKBIKERoughEnvCfg_PLAY

from pathlib import Path

import isaaclab.sim as sim_utils
from isaaclab.terrains import TerrainImporterCfg

CHIKBIKE_SCENE_USD_PATH = (
    (ASSET_DIR / 'CHIKBIKE_Scene.usd')
)

@configclass
class CHIKBIKEFlatEnvCfg(CHIKBIKERoughEnvCfg):
    def __post_init__(self):
        super().__post_init__()

        self.scene.terrain.terrain_type = "plane"
        self.scene.terrain.terrain_generator = None

        self.scene.height_scanner = None
        self.observations.policy.height_scan = None

        self.curriculum.terrain_levels = None

        self.rewards.feet_air_time.weight = 1.0
        self.rewards.feet_air_time.params["threshold"] = 0.6


class CHIKBIKEFlatEnvCfg_PLAY(CHIKBIKERoughEnvCfg_PLAY):
    def __post_init__(self) -> None:
        super().__post_init__()
        
        self.scene.terrain.terrain_type = "plane"
        self.scene.terrain.terrain_generator = None

        self.scene.height_scanner = None
        self.observations.policy.height_scan = None

        self.curriculum.terrain_levels = None

        self.rewards.feet_air_time.weight = 1.0
        self.rewards.feet_air_time.params["threshold"] = 0.6

        self.scene.num_envs = 5
        self.scene.env_spacing = 2.5

        self.observations.policy.enable_corruption = False

        self.events.base_external_force_torque = None
        self.events.push_robot = None
        
@configclass
class CHIKBIKESceneEnvCfg_PLAY(CHIKBIKEFlatEnvCfg_PLAY):
    """CHIKBIKE playback/teleop inside custom USD scene."""

    def __post_init__(self) -> None:
        super().__post_init__()

        # One robot for teleop/demo.
        self.scene.num_envs = 1
        self.scene.env_spacing = 0.0

        # Replace flat plane with your custom USD scene.
        self.scene.terrain = TerrainImporterCfg(
            prim_path="/World/terrain",
            terrain_type="usd",
            usd_path=str(CHIKBIKE_SCENE_USD_PATH),
            collision_group=-1,
            physics_material=sim_utils.RigidBodyMaterialCfg(
                friction_combine_mode="multiply",
                restitution_combine_mode="multiply",
                static_friction=1.0,
                dynamic_friction=1.0,
                restitution=0.0,
            ),
        )

        # Disable terrain height scanner unless you deliberately configured it.
        self.scene.height_scanner = None
        self.observations.policy.height_scan = None

        # No terrain curriculum in a hand-made scene.
        self.curriculum.terrain_levels = None

        # Spawn robot at a fixed point in the scene.
        # Adjust x/y/yaw depending on where your scene floor/open area is.
        self.events.reset_base.params = {
            "pose_range": {
                "x": (0.0, 0.0),
                "y": (0.0, 0.0),
                "yaw": (0.0, 0.0),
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

        # Optional: if robot spawns too high/low, tune this.
        self.scene.robot.init_state.pos = (0.0, 0.0, 0.65)

        # For teleop: do not let Isaac randomly resample commands.
        self.commands.base_velocity.heading_command = False
        self.commands.base_velocity.rel_heading_envs = 0.0
        self.commands.base_velocity.rel_standing_envs = 0.0
        self.commands.base_velocity.resampling_time_range = (1.0e9, 1.0e9)
        self.commands.base_velocity.debug_vis = True

        # Start still. Your teleop script will overwrite these every frame.
        self.commands.base_velocity.ranges.lin_vel_x = (0.0, 0.0)
        self.commands.base_velocity.ranges.lin_vel_y = (0.0, 0.0)
        self.commands.base_velocity.ranges.ang_vel_z = (0.0, 0.0)

        # Disable randomness for playback.
        self.observations.policy.enable_corruption = False
        self.events.base_external_force_torque = None
        self.events.push_robot = None
        

