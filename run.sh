#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
LAB="${ISAACLAB_ROOT:-$HOME/IsaacLab}"
if [[ ! -f "$LAB/isaaclab.sh" ]]; then
  echo 'Set ISAACLAB_ROOT to a compatible Isaac Lab checkout.' >&2; exit 1
fi
LAB="$(cd "$LAB" && pwd)"
# Optional: use a user-provided venv, never globally activate one.
if [[ -n "${ISAACLAB_VENV:-}" ]]; then
  source "$ISAACLAB_VENV/bin/activate"
fi
# Optional local workaround for legacy hybrid NVIDIA laptops. Not a driver fix.
if [[ "${CHIKBIKE_LEGACY_NVIDIA:-0}" == 1 ]]; then
  export VK_ICD_FILENAMES="${VK_ICD_FILENAMES:-/usr/share/vulkan/icd.d/nvidia_icd.json}"
  export __NV_PRIME_RENDER_OFFLOAD=1
  export __NV_PRIME_RENDER_OFFLOAD_PROVIDER="${__NV_PRIME_RENDER_OFFLOAD_PROVIDER:-NVIDIA-G0}"
  export __GLX_VENDOR_LIBRARY_NAME=nvidia
fi
export PYTHONPATH="$ROOT/src${PYTHONPATH:+:$PYTHONPATH}"
cd "$ROOT"
mode="${1:-help}"
if [[ $# -gt 0 ]]; then shift; fi
case "$mode" in
  train) script=train.py; task='ChikbikePublic-Isaac-Velocity-Flat-CHIKBIKE-v0'; defaults=(--headless --num_envs 1024 --max_iterations 1500);;
  play) script=play.py; task='ChikbikePublic-Isaac-Velocity-Flat-CHIKBIKE-Play-v0'; defaults=(--num_envs 1);;
  teleop) script=play_chikbike_teleop.py; task='ChikbikePublic-Isaac-Velocity-Flat-CHIKBIKE-Play-v0'; defaults=(--num_envs 1);;
  scene) script=play_chikbike_teleop.py; task='ChikbikePublic-Isaac-Velocity-Scene-CHIKBIKE-Play-v0'; defaults=(--num_envs 1);;
  *) echo 'Usage: ./run.sh {train|play|teleop|scene} [Isaac Lab arguments]'; exit 0;;
esac
if [[ -z "$task" || ! -f "$ROOT/scripts/rsl_rl/$script" ]]; then
  echo 'This mode is not included in the export.' >&2; exit 1
fi
if [[ "$mode" != train ]]; then
  explicit=0
  for arg in "$@"; do
    case "$arg" in --checkpoint|--checkpoint=*|--load_run|--load_run=*|--use_pretrained_checkpoint|--help|-h) explicit=1;; esac
  done
  if [[ "$explicit" == 0 ]]; then
    if [[ ! -f "$ROOT/checkpoints/model.pt" ]]; then
      echo 'No bundled policy. Supply --checkpoint /absolute/path/model_N.pt.' >&2; exit 1
    fi
    defaults+=(--checkpoint "$ROOT/checkpoints/model.pt")
  fi
fi
exec "$LAB/isaaclab.sh" -p "$ROOT/scripts/rsl_rl/$script" --task "$task" --device cuda:0 "${defaults[@]}" "$@"
