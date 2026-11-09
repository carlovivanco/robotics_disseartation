#!/bin/bash
# Isaac Sim / Isaac Lab smoke tests. 'sim' PASSED on the author's machine (RTX 4050, Isaac Sim 6.0.1); 'lab' needs the steps it prints.
#   scripts/verify_isaac.sh sim      starts Isaac Sim headless, steps 10 frames, closes
#   scripts/verify_isaac.sh lab      lists the Isaac Lab registered environments (import check)
ISAAC=${ISAAC:-$HOME/isaacsim}; LAB=${LAB:-$HOME/IsaacLab}
case "$1" in
  sim) [ -x "$ISAAC/python.sh" ] || { echo "FAIL: $ISAAC/python.sh missing"; exit 2; }
       timeout 900 "$ISAAC/python.sh" -c "
from isaacsim import SimulationApp
app = SimulationApp({'headless': True})
for _ in range(10): app.update()
print('PASS: isaac sim stepped 10 frames'); app.close()" ;;
  lab) [ -x "$LAB/isaaclab.sh" ] || { echo "FAIL: $LAB/isaaclab.sh missing"; exit 2; }
       [ -e "$LAB/_isaac_sim" ] || { echo "FIX: ln -s $ISAAC $LAB/_isaac_sim (binary install needs this link)"; exit 2; }
       "$LAB/_isaac_sim/python.sh" -c "import isaaclab" 2>/dev/null || { echo "FIX: packages not installed; run $LAB/isaaclab.sh -i (installs into Isaac Sim's python)"; exit 2; }
       timeout 900 "$LAB/isaaclab.sh" -p "$LAB/scripts/environments/list_envs.py" ;;
  *) echo "usage: $0 sim|lab"; exit 2 ;;
esac
