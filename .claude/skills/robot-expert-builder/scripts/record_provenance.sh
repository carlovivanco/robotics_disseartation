#!/bin/bash
# Writes provenance.txt for a run: code revision, local changes, versions, hardware, relevant env vars, seeds/args.
#   scripts/record_provenance.sh <run_dir> [extra "key=value" ...]     (run from inside the repo; call it at the START of a pipeline;
#   PROVENANCE_ENV_REGEX='^(MY_VAR|OTHER_)' also records your task's env vars)
# Why: results are only comparable if you can tell which code, library versions and settings produced them.
RUN=${1:?run dir}; shift
mkdir -p "$RUN"; OUT="$RUN/provenance.txt"
{
  echo "date: $(date -Is)"; echo "host: $(hostname)"
  echo "== git"; git rev-parse HEAD 2>&1; git status --short 2>&1 | head -40
  echo "== versions"; python --version 2>&1
  python - <<'PY' 2>/dev/null
for m in ("numpy", "torch", "mujoco", "robosuite", "h5py", "stable_baselines3"):
    try: print(m, __import__(m).__version__)
    except Exception as e: print(m, "not importable")
PY
  echo "== hardware"; nproc | sed 's/^/cores: /'; nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader 2>/dev/null
  echo "== env vars"; env | grep -E "${PROVENANCE_ENV_REGEX:-^(MUJOCO_|CUDA_|PYTHONPATH|ROS_|GZ_|ISAAC|TASK_)}" | sort   # PROVENANCE_ENV_REGEX adds your variant switches
  echo "== extra"; for kv in "$@"; do echo "$kv"; done
} > "$OUT" 2>&1
echo "wrote $OUT"
