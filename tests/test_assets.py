"""Reproducibility checks that need no simulator.

They catch the problems that typically break an exported Isaac Lab project
on someone else's machine: absolute paths, missing meshes or USD layers,
a checkpoint that doesn't match its recorded hash, and task code that
depends on a locally modified Isaac Lab.
"""
import ast
import hashlib
import json
import re
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "assets"
TEXT_SUFFIXES = {".py", ".sh", ".yaml", ".yml", ".json", ".xml", ".urdf", ".xacro", ".trans", ".gazebo",
                 ".cfg", ".toml", ".md", ".rviz"}
FOOT_LINKS = {"left_feet_1", "right_feet_1"}
LEG_LINKS = {"leftleg_up_1", "leftleg_down_1", "rightleg_up_1", "rightleg_down_1"}


def tracked_text_files():
    for p in ROOT.rglob("*"):
        if p.is_file() and p.suffix in TEXT_SUFFIXES and ".git" not in p.parts and "tests" not in p.parts:
            yield p


def test_no_workstation_paths():
    pattern = re.compile(r"(/home/[a-z]|/Users/[A-Za-z]|C:\\\\Users|isacpython|Downloads/)")
    offenders = [f"{p.relative_to(ROOT)}:{i}" for p in tracked_text_files()
                 for i, line in enumerate(p.read_text(errors="replace").splitlines(), 1) if pattern.search(line)]
    assert not offenders, offenders


@pytest.fixture(scope="module")
def urdf():
    return ET.parse(ASSETS / "urdf" / "CHIKBIKE.urdf").getroot()


def test_urdf_meshes_resolve(urdf):
    meshes = [m.get("filename") for m in urdf.iter("mesh")]
    assert meshes
    for fn in meshes:
        assert not fn.startswith(("file://", "/")), fn
        assert (ASSETS / "urdf" / fn).resolve().is_file(), fn


def test_urdf_structure_matches_task_config(urdf):
    joints = [j for j in urdf.findall("joint") if j.get("type") in ("revolute", "continuous")]
    assert sorted(j.get("name") for j in joints) == [f"Revolute {i}" for i in range(1, 7)]
    links = {link.get("name") for link in urdf.findall("link")}
    # Body names referenced by rewards and terminations in rough_env_cfg.py
    assert {"base_link"} | FOOT_LINKS | LEG_LINKS <= links


def test_checkpoint_matches_recorded_hash():
    env = json.loads((ROOT / "environment.json").read_text())
    digest = hashlib.sha256((ROOT / "checkpoints" / "model.pt").read_bytes()).hexdigest()
    assert digest == env["checkpoint"]["sha256"]


def test_task_uses_only_stock_or_vendored_mdp_terms():
    stock = set(json.loads((ROOT / "tests" / "data" / "stock_mdp_terms.json").read_text())["names"])
    local_src = (ROOT / "src" / "chikbike_project" / "mdp.py").read_text()
    local = {n.name for n in ast.parse(local_src).body if isinstance(n, ast.FunctionDef)}
    used = set()
    for cfg in (ROOT / "src" / "chikbike_project").glob("*_env_cfg.py"):
        for node in ast.walk(ast.parse(cfg.read_text())):
            if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id == "mdp":
                used.add(node.attr)
    assert used, "no mdp terms found; did the import style change?"
    missing = used - stock - local
    assert not missing, f"Not in Isaac Lab @ pinned commit nor chikbike_project.mdp: {sorted(missing)}"


def test_reward_config_imports_local_mdp():
    src = (ROOT / "src" / "chikbike_project" / "rough_env_cfg.py").read_text()
    assert "from . import mdp" in src
    assert "import isaaclab_tasks.manager_based.locomotion.velocity.mdp as mdp" not in src


def test_registered_task_ids_match_environment_json():
    env = json.loads((ROOT / "environment.json").read_text())
    src = (ROOT / "src" / "chikbike_project" / "__init__.py").read_text()
    registered = set(re.findall(r'id="([^"]+)"', src))
    assert registered == set(env["task_ids"].values())


def test_run_sh_targets_registered_tasks():
    run = (ROOT / "run.sh").read_text()
    src = (ROOT / "src" / "chikbike_project" / "__init__.py").read_text()
    registered = set(re.findall(r'id="([^"]+)"', src))
    assert set(re.findall(r"task='([^']+)'", run)) <= registered


# ------------------------------------------------------------------ USD layers

pxr = pytest.importorskip("pxr", reason="pip install usd-core")


def _deps(layer_path):
    from pxr import Sdf
    layer = Sdf.Layer.FindOrOpen(str(layer_path))
    assert layer is not None, layer_path
    return [d for d in layer.GetCompositionAssetDependencies() if d]


@pytest.mark.parametrize("name", ["CHIKBIKE.usd", "CHIKBIKE_Scene.usd"])
def test_usd_dependencies_stay_inside_repo(name):
    layer = ASSETS / name
    for dep in _deps(layer):
        target = (layer.parent / dep).resolve()
        assert ROOT in target.parents, f"{name} -> {dep} escapes the repository"
        if "maps" in Path(dep).parts:
            continue  # third-party scene map, supplied by the user (assets/maps/README.md)
        assert target.is_file(), f"{name} -> {dep} is missing"


def test_robot_usd_composes():
    from pxr import Usd
    stage = Usd.Stage.Open(str(ASSETS / "CHIKBIKE.usd"))
    names = {p.GetName() for p in stage.Traverse()}
    assert {"base_link"} | FOOT_LINKS <= names
