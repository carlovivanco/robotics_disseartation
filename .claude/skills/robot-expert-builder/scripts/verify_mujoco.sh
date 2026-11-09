#!/bin/bash
# MuJoCo smoke test: a physics step really advances (a falling box lands), then an optional task-specific check.
#   scripts/verify_mujoco.sh [conda-env-name]        TASK_CHECK="<your task env smoke command>" to also check the task env
if [ -n "$1" ]; then source "$(conda info --base)/etc/profile.d/conda.sh" && conda activate "$1" || exit 2; fi
python - <<'PY' || { echo "FAIL: mujoco physics"; exit 1; }
import mujoco, numpy as np
m = mujoco.MjModel.from_xml_string('<mujoco><worldbody><geom type="plane" size="1 1 .1"/><body pos="0 0 .5"><freejoint/><geom type="box" size=".05 .05 .05"/></body></worldbody></mujoco>')
d = mujoco.MjData(m)
for _ in range(1000): mujoco.mj_step(m, d)
assert np.isfinite(d.qpos).all() and abs(d.qpos[2] - 0.05) < 0.01, d.qpos[:3]
print("PASS: mujoco", mujoco.__version__, "box landed at z =", round(float(d.qpos[2]), 3))
PY
[ -n "$TASK_CHECK" ] && { echo "task check: $TASK_CHECK"; eval "$TASK_CHECK" || { echo "FAIL: task check"; exit 1; }; }
