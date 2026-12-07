# Scene maps (not included)

`assets/CHIKBIKE_Scene.usd` loads its environment as a payload from:

```
assets/maps/the_skeld/scene.usd
```

The demo used a fan-made 3D model of **The Skeld**, the spaceship map from Innersloth's *Among Us*. It is third-party content and is **not redistributed** in this repository (everything under `assets/maps/` except this file is git-ignored).

To run the scene demo (`./run.sh scene`):

1. Get a USD (or a format Isaac Sim can convert to USD) of the map you want, with redistribution rights you are happy with.
2. Put it at `assets/maps/the_skeld/scene.usd`, keeping any textures next to it with **relative** paths.
3. The payload applies `scale = 0.01` and a −90° rotation about X, which suits a centimetre-unit, Y-up export. Adjust `/World/scene` in `CHIKBIKE_Scene.usd` (or your own copy of it) for other maps.
4. Adjust the spawn pose in `CHIKBIKESceneEnvCfg_PLAY` (`src/chikbike_project/flat_env_cfg.py`) so the robot starts on open floor.

Any other USD environment works the same way, since the policy only needs a walkable floor with colliders.

Without a map, `./run.sh play` and `./run.sh teleop` run on a flat ground plane.
