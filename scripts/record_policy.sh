#!/bin/bash
# Runs the policy (scripts/watch_vision.py: free-camera MuJoCo viewer + YOLO camera feed)  and records the screen (X11 + ffmpeg) until the run ends.
#   scripts/record_policy.sh [ckpt] [stage] [episodes] [out.mp4]
#   env: BOLT_XY_RANGE (default 0.10), REMOVE_SLIDE (default 0.030: pull the bolt out), LIFT_SLIDE (default 0.08: then lift it 8 cm; 0 for the dagger7 policy), REGION=WxH+X+Y to record only part of the screen (e.g. REGION=1920x1080+0+0), FPS (default 30)
set -e
CKPT=${1:-$HOME/runs/dagger8/final.pt}
STAGE=${2:-0}
EPS=${3:-3}
OUT=${4:-$HOME/runs/videos/policy_screen_$(date +%Y%m%d_%H%M%S).mp4}
FPS=${FPS:-30}
mkdir -p "$(dirname "$OUT")"
cd "$(dirname "$0")/.."
source ~/miniconda3/etc/profile.d/conda.sh && conda activate mujoco_franka

if [ -n "$REGION" ]; then
  SIZE=${REGION%%+*}; POS=${REGION#*+}; GRAB="$DISPLAY.0+${POS/+/,}"
else
  SIZE=$(xdpyinfo | awk '/dimensions:/{print $2}'); GRAB="$DISPLAY.0"
fi
ffmpeg -loglevel error -y -f x11grab -framerate "$FPS" -video_size "$SIZE" -i "$GRAB" -c:v libx264 -preset ultrafast -crf 23 -pix_fmt yuv420p "$OUT" &
FF=$!
trap 'kill -INT $FF 2>/dev/null; wait $FF 2>/dev/null; echo "saved $OUT"' EXIT
sleep 1
REMOVE_SLIDE=${REMOVE_SLIDE:-0.030} LIFT_SLIDE=${LIFT_SLIDE:-0.08} BOLT_XY_RANGE=${BOLT_XY_RANGE:-0.10} python scripts/watch_vision.py --ckpt "$CKPT" --stage "$STAGE" --episodes "$EPS"  # interactive viewer + YOLO feed window
