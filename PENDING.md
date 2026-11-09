# Pending work (2026-11-08)

State: the BC + DAgger policy (dagger9) completes approach, grasp, unscrew and lift in MuJoCo (demo video: `scripts/record_policy_video.py`, published in the portfolio repo).

## Not done
- **M4 bolt** (weakest size, 64 % / 82 % with exact pose, ~75 % with vision): `~/runs/dagger10/pipeline.sh` (M4-oversampled DAgger) was **stopped** during expert-demo generation (420/480 episodes). Rerun it and compare with dagger9.
- **Isaac Sim**: loop runs but the policy stalls. `TeamProject/sim_ros2/ik_node.py` silently holds when the IK error stays above 5 mm (6.9 mm at the stalled pose, even with 150 iterations); next: IK copy with relaxed acceptance / recovery, check orientation target and joint limits.
- **Gazebo**: end-to-end loop works, no success yet (same IK controller, thread physics not modelled).
- **Threads in Gazebo/Isaac**: model the screw (SDF `screw` joint with `thread_pitch`; PhysX mimic-joint gearing; NVIDIA Factory thread-mesh contact). Release/lift phase needs special handling. Not started.
- Vision: 76 % size identification (class vote + geometry), two stage-2 episodes with 77/101 gate rejections to investigate, more M4 vision episodes.
- Real robot: out of scope until authorised.
- Skill `robot-expert-builder`: near-match dataset as pretraining, Gazebo smoke test before the world, more eval repeats / second grader / baseline without CLAUDE.md, lessons learned (partial dumps, GPU sharing, systemd-inhibit).
