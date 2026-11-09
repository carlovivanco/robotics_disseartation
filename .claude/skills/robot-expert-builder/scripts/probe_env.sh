#!/bin/bash
# Prints what this machine can run: hardware and which simulators/stacks are installed. Read-only; run it at the start of the intake.
echo "== CPU/RAM/disk"; nproc | sed 's/^/cores: /'; free -g | awk '/Mem:/{print "RAM GB: "$2" (free "$7")"}'; df -h ~ | awk 'NR==2{print "disk free: "$4}'
echo "== GPU"; nvidia-smi --query-gpu=name,memory.total,memory.used,driver_version --format=csv,noheader 2>/dev/null || echo "no NVIDIA GPU / driver"
echo "== MuJoCo / robosuite"; python3 - <<'PY' 2>/dev/null || echo "(system python has no mujoco; try the project conda env)"
import mujoco; print("mujoco", mujoco.__version__)
PY
for base in ~/miniconda3 ~/anaconda3 ~/mambaforge; do for e in $(ls "$base/envs" 2>/dev/null); do "$base/envs/$e/bin/python" -c "import mujoco;print('conda env $e: mujoco',mujoco.__version__)" 2>/dev/null; done; done
echo "== ROS 2 / Gazebo"; ls /opt/ros 2>/dev/null | sed 's/^/ros distro: /'; (source /opt/ros/*/setup.bash 2>/dev/null; command -v gz >/dev/null && gz sim --versions 2>/dev/null | head -1 | sed 's/^/gz sim: /')
echo "== Isaac Sim / Isaac Lab"; for d in "${ISAAC:-$HOME/isaacsim}" "${LAB:-$HOME/IsaacLab}" ~/isaaclab ~/.local/share/ov/pkg; do [ -e "$d" ] && echo "found $d"; done; pip list 2>/dev/null | grep -i "isaacsim\|isaaclab" || echo "no isaacsim/isaaclab pip packages in this python"
echo "== Cosmos"; ls ~/cosmos* 2>/dev/null | head -3; [ -n "$HF_TOKEN" ] && echo "HF_TOKEN set" || echo "no HF_TOKEN in env"
