#!/bin/bash
# Gazebo smoke test: the world loads and the server advances N iterations headless (exit code 0 and clean stop).
#   scripts/verify_gazebo.sh [world.sdf] [iterations]
WORLD=${1:-}; N=${2:-200}
source /opt/ros/*/setup.bash 2>/dev/null; command -v gz >/dev/null || { echo "FAIL: gz not found"; exit 2; }
if [ -z "$WORLD" ]; then WORLD=$(mktemp --suffix=.sdf); cat > "$WORLD" <<'SDF'
<?xml version="1.0"?><sdf version="1.9"><world name="w"><plugin filename="gz-sim-physics-system" name="gz::sim::systems::Physics"/>
<model name="b"><pose>0 0 1 0 0 0</pose><link name="l"><collision name="c"><geometry><box><size>.1 .1 .1</size></box></geometry></collision></link></model></world></sdf>
SDF
fi
gz sdf -k "$WORLD" | grep -q Valid || { echo "FAIL: invalid SDF $WORLD"; exit 1; }
timeout 180 gz sim -s -r --headless-rendering --iterations "$N" "$WORLD" > /tmp/verify_gz.log 2>&1; rc=$?
[ $rc -eq 0 ] && echo "PASS: gz sim $(gz sim --versions 2>/dev/null | head -1), $N iterations, $WORLD" || { echo "FAIL: gz sim exit $rc (see /tmp/verify_gz.log)"; exit 1; }
