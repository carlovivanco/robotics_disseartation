# Worked example: bolt unscrewing

The concrete instance of the general workflow in SKILL.md, from the Franka/robosuite bolt-unscrewing thesis project. The scripts named here (`scripts/ratchet_expert.py`, `gen_expert_demos.py`, `dagger.py`, ...) belong to that project, not to this skill; read this file for the ideas and pitfalls, not as runnable code outside it.

The policy is learned by imitation of a **scripted expert** (`scripts/ratchet_expert.py`) with DAgger. The expert is memoryless (`action = f(state)`) and uses privileged state (handle site, bolt yaw), so it can label any state the learner visits. That is what makes DAgger possible here, so keep it memoryless when you change it.

Expert cycle: close on the handle -> turn the wrist (joint 7 up to `Q_HIGH`) -> open -> turn back until the pads align with the handle (every pi/2) -> close. Done when the bolt slide reaches the target; with a lift variant it keeps the gripper closed and pulls up.

## Task variants (env vars, read by `scripts/train_bc_rl.py`, the env and the expert)
- `REMOVE_SLIDE` (m, M5 reference): 0.012 = one turn, 0.030 = bolt out of the thread (2.5 turns).
- `LIFT_SLIDE` (m): > REMOVE_SLIDE drops the thread constraint at the end and lifts the bolt (0.08 = 8 cm).
- `BOLT_SIZES=4,5,6,8`: metric size drawn each reset. Mesh/hole/handle scale d/5, pitch follows ISO ratios (sim M5 = 12 mm/turn), removal and lift scale with d. Needs `hard_reset=True` (default). The expert reads `env.removal_slide/lift_slide/pitch`, never hard-code 0.012.
- `BOLT_XY_RANGE` (m): half-width of the random bolt position (0.10 used for the latest policies).
- `EXPERT_STEPS`: horizon of `ratchet_expert.py` runs. Full removal needs about 3000-4500 steps; 1500 reports false failures.

## Workflow
1. **Verify the expert first**, for the exact variant: `python scripts/ratchet_expert.py 8` (stages 0-3) and, for sizes, `python scripts/check_bolt_sizes.py --episodes 6 --steps 4500`. Do not train on an expert you have not seen succeed; an expert bug becomes a policy bug.
2. **Generate demos**: `scripts/gen_expert_demos.py --mode all --counts 80 80 80 40 40 --horizon 5000 --workers 14 --out ~/runs/data/<name>.hdf5` (modes: full, unscrew, resume, approach, recover; recover injects faults but keeps clean labels).
3. **Reuse old data only if it matches the variant**: `scripts/filter_old_demos.py --keep 2 --max-bolt-z <z> ...` drops "done" frames and, for lift, frames in the last mm of the thread (they teach the wrong thing when the thread is released).
4. **DAgger**: copy `examples/bolt-unscrewing/pipeline.sh.template` (the generic skeleton is `assets/pipeline.sh.template`) to `~/runs/daggerN/pipeline.sh`, fill the variant, run it detached. Key flags: `--probs` (stage mix), `--pose-noise 0.006` (robust to vision error), `--horizon 5000`, `--iters 8`. Watch `dagger.log` (pure-learner success per stage per iteration).
5. **Evaluate with the first-success criterion**: `scripts/eval_noisy_pose.py --first-success ...`. Without the flag it scores the state at the *end* of the horizon, and the learner has no "stop" signal: after succeeding it may let go of the lifted bolt, which reads as failure (v8 showed 58-67% that way vs 92-100% with first-success). Stop episodes at first success in viewers too.
6. **Vision in the loop** (only if the policy will use YOLO): `scripts/eval_vision_loop.py`; export `LIFT_SLIDE` so the estimate gate allows the lifted bolt.

## Pitfalls seen in this project
- DAgger workers re-import the env and scripts every iteration: **never edit `robosuite/` or `scripts/` while a pipeline runs**. Work in a copy (rsync to a scratch dir, `PYTHONPATH=<copy>`) and copy back when it finishes. Default behaviour (M5, no lift) must stay bit-identical.
- Stalled DAgger (iteration-1 success ~0%, loss rising) or policy frozen at some q7: old data from another variant conflicts, or the state is ambiguous. Filter old data; the alignment feature (policy input 129-D) fixed the q7 stall.
- Policy input is 128-D obs + 1 alignment feature = 129-D; `Actor(in_dim=len(ck["om"]))` when loading.
- fp16 GPU storage is needed beyond ~4M frames (OOM otherwise).
- Laptop suspend freezes training for hours: `systemd-inhibit --what=sleep ...`.
- `pkill -f` / `pgrep -f` can match your own shell (exit 144); kill by explicit PID.
- Report measured numbers only (success, n episodes, criterion used). Small n (3-12 episodes) means wide uncertainty.

## Outputs
Checkpoints `~/runs/daggerN/{dagger_i.pt,final.pt}` (in v8 the last iteration's checkpoint and final.pt were similar: 67% vs 58-67% with end-state scoring, n=12 each, within noise), data `~/runs/data/*.hdf5`, evals `~/runs/daggerN/eval*.txt`. `final.pt` loads in `scripts/view_policy.py`, `scripts/watch_vision.py`, `scripts/record_policy.sh` and `sim_transfer/policy_core.py`.
