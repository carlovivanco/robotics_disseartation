---
name: robot-expert-builder
description: End-to-end recipe to create an expert (teacher) policy for ANY robot manipulation task and learn from it with imitation (demos, DAgger, noise/recovery data). Works with MuJoCo/robosuite, Gazebo, Isaac Sim and Isaac Lab: it asks which simulator you want and probes the machine's compute first. Understands the task spec, checks whether the simulation environment exists and works or builds it from the spec, sources or generates the assets (NVIDIA SimReady/Isaac library, procedural CAD, Cosmos for visual data), then builds and verifies the expert, generates demonstrations, runs DAgger and evaluates. Use whenever the user describes a new task, asks for "un experto", "expert", "teacher", demos, DAgger, behavior cloning, a new simulation environment or new assets for a robot task, even if they do not name those methods.
---

# Robot expert builder (task-agnostic)

Goal: from a task description to a verified expert and a learner trained from it. The order matters because each stage rests on the previous one: a vague task gives an untestable expert, a broken env gives a misleading expert, an unverified expert becomes a policy bug.

## 0. Simulator and compute (do this before anything else)
Run `scripts/probe_env.sh` (read-only: cores, RAM, disk, GPU/VRAM, MuJoCo, ROS 2/Gazebo, Isaac Sim/Lab, Cosmos access). Then ask the user which simulator(s) they want (MuJoCo/robosuite, Gazebo, Isaac Sim, Isaac Lab; training in one and validating in another is common) unless the request or repo already settles it. Read `references/simulators.md`: the choice changes how the expert reads state, how DAgger parallelizes, the asset format and the controller you can reproduce. If the requested simulator does not fit the hardware, say so with the probe numbers and propose the alternative; the user decides. If even then the job will not fit, read `references/compute.md` (shrink, serialize, another machine, rented GPU; the user decides, nothing is rented or uploaded without an explicit yes). Verify a simulator before relying on it: `scripts/verify_mujoco.sh`, `scripts/verify_gazebo.sh`, `scripts/verify_isaac.sh sim|lab` (the MuJoCo and Gazebo ones have been run; the Isaac one is written but not run).

## 1. Understand the task (write it down)
Ask only what you cannot infer from the request and the repo, then write `tasks/<name>/task.md` (one page) and have the user confirm it:
- **Goal and measurable success criterion** (a function of sim state, plus any hold time). Failure/termination conditions and horizon.
- **Robot, controller, action space** (what one action unit means physically), control rate.
- **Objects and mechanisms** (sizes, joints, friction, constraints that the sim must approximate, and what is deliberately simplified).
- **Observations** the learner will have at deployment (proprioception, object pose from vision?) vs **privileged state** only the expert may use.
- **Variation**: initial poses, object sizes/types, start stages (free start, already grasped, half done), noise sources.
- **Target**: sim only, sim-to-sim (Gazebo/Isaac), or real; what vision is in the loop.

## 2. Is the environment ready?
Search the repo first (env classes, `robosuite/environments`, gym registrations, Isaac Lab tasks). If found, do not trust it: run reset/step/render, check that the success function can fire (drive the state there by hand or with an oracle) and does not fire at reset, that observations contain what the expert needs, and that per-reset randomization works.
If missing, build the smallest env from the spec (subclass of the existing framework, same conventions as the neighbouring envs), then run the same checks. Record in `task.md` what was simplified (e.g. thread pitch scaled, collision by primitives).

## 3. Assets
Follow the decision order in `references/assets-and-cosmos.md` (repo -> NVIDIA SimReady/Isaac library -> procedural/parametric -> public CAD -> Cosmos only for visual realism). Before using anything external, check access (installed stack, tokens, GPU memory, licence) and ask the user before downloads, accounts or large models. Cosmos generates video/images, not meshes or physics: use it for appearance augmentation and vision data. Validate each asset in sim (scale, mass, collision, no penetration at reset).

## 4. Build and verify the expert
Pick the cheapest teacher that can succeed:
1. **Scripted state machine on privileged state** (default): approach, grasp, act, retreat; fast to run and relabel.
2. **Motion planning/IK** when geometry is free-form.
3. **RL teacher then distill** only when 1-2 are impractical; it costs far more and the distilled expert is noisier.
Design rules so DAgger works: the expert is **memoryless** (`action = f(state)`, no hidden counters), so it can label any state the learner visits; actions in the learner's action space; behaviour depends only on state the env exposes. Parametrize by the task variation (size, pitch, targets) from the env, never hard-coded constants.
Verify before using it: run it over the full init distribution and every start stage, long enough horizon (look at steps-to-success, do not guess), report success/total, and inspect failures. Do not continue below a success rate the user accepts.

## 5. Data
Read `references/data.md`. Search for existing datasets before generating, and say so when none matches. Generate in the layout the learner loads (observations, clean expert actions); export to LeRobotDataset at the end if the data will be shared. Mix modes: nominal full runs, mid-task resumes, approach-only, and **recovery** data (inject faults, perturb executed actions, keep clean labels, DART style). The generator keeps only successful expert episodes (that is the filter); separately, a minimum-success gate (in the bolt example: `--min-success`) stops the run with an error if a mode's success fraction is too low, because a quietly filtered set is biased toward easy starts. Filter older data that conflicts with a changed variant.

**Pilot first:** run the whole pipeline tiny (`PILOT=1` in `assets/pipeline.sh.template`) and only launch the hours-long run when it finishes end to end with sane numbers.

## 6. Learner and DAgger
Behavior cloning on demos first, then DAgger iterations: roll out a mix of expert-controlled (beta schedule, e.g. 0.5 -> 0.1) and pure-learner episodes, label learner-visited states with the expert, aggregate, refit. Add robustness the deployment needs (observation/pose noise on rollouts and in fitting). Log the pure-learner success per start stage every iteration. If it stalls (success ~0, loss rising), suspect conflicting old data or ambiguous observations (an added feature such as an alignment error fixed one such case).

## 7. Evaluate honestly
Held-out initial conditions, every start stage, noise sweeps, and **first-success** scoring (episode ends at the first success): the learner has no stop signal, and scoring the final state penalizes policies that succeed and then undo it. Report n and the criterion used; small n means wide uncertainty. Then vision-in-the-loop or sim-to-sim only after the state-based policy is good.

## 8. Report
Record provenance at the start of every run (`scripts/record_provenance.sh <run_dir>`: commit, local changes, versions, hardware, env vars, seeds). Finish with `assets/report.md.template`: each check is PASS, PARTIAL, FAIL or OUT OF SCOPE, with numbers, n and the criterion, and the report states the evidence ceiling, the strongest claim the evidence supports and what it does not show. Written-but-never-run code is not a PASS. Real hardware is out of scope unless the user separately authorizes it.

## Working rules
- Never edit shared env/scripts while a training pipeline runs (workers re-import them): develop in a copy, copy back after.
- Before starting any heavy check (Isaac, big evals, extra rollouts), look at what is already running (`ps`, `nvidia-smi`): jobs share one GPU and CPU and slow or crash each other.
- Long jobs: detached, inhibit suspend, monitor, and report numbers as measured.
- Keep a pipeline script per run (`assets/pipeline.sh.template`; a filled-in instance is in `examples/bolt-unscrewing/`) so runs are reproducible.

## Worked example
`examples/bolt-unscrewing/README.md`: the ratchet expert, full-removal/lift variants, multi-size bolts, and pitfalls from the Franka bolt-unscrewing project (its scripts belong to that project).
