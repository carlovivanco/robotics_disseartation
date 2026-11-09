# Choosing and adapting to the simulator: MuJoCo/robosuite, Gazebo, Isaac Sim, Isaac Lab

General knowledge, not benchmarks. Anything about the machine you are on comes from `scripts/probe_env.sh`, so run it first.

| | MuJoCo (+ robosuite) | Gazebo (gz sim) + ROS 2 | Isaac Sim | Isaac Lab |
|---|---|---|---|---|
| Role | contact-rich manipulation research; fast CPU physics | ROS-level integration test, real-robot stack parity | RTX rendering, PhysX, USD scenes, ROS 2 bridge | GPU-vectorized RL/IL on top of Isaac Sim (thousands of envs) |
| Asset format | MJCF/URDF (STL/OBJ meshes, convex collision) | SDF/URDF | USD (URDF/MJCF importers) | USD via task configs |
| Parallel rollouts | process-level (SubprocVecEnv, N CPU workers) | usually 1 instance (heavy) | few instances; GPU-bound | one process, many envs on GPU |
| Needs GPU | no (EGL only to render) | no for physics; rendering sensors helps | yes (RTX) | yes (RTX, more VRAM for many envs) |
| Expert access to state | direct (sim.data) | via ROS topics / gz services, with latency | Python API (USD prims, articulation views) | tensors per env |

## What each choice changes in the workflow
- **Expert**: privileged state is trivial in MuJoCo/Isaac (read sim state); in Gazebo it arrives through topics, so the expert must tolerate latency and time stamps (use sim time) and is slower to label. Keep the expert memoryless in every case.
- **DAgger throughput**: MuJoCo scales with CPU cores (`--workers`). Isaac Lab does rollouts and often the learner on GPU in one process: the expert has to be vectorized (tensor ops, no per-env Python branches) or run on a subset. Gazebo is rarely used to *train*; use it to **validate** a policy trained elsewhere (sim-to-sim), as in `sim_transfer/`.
- **Assets**: convert once to the target format and re-verify scale/mass/collision there; the same physical task is a different dynamical system in each engine (friction models, contact softness, thread/constraint mechanisms). A mechanism built with a constraint (e.g. MuJoCo joint-equality thread) may have no direct equivalent: say so in `task.md`.
- **Controller parity**: the action space (e.g. OSC delta-pose in robosuite) may not exist elsewhere; port it explicitly (IK + position control in Gazebo/Isaac) and expect a gap to measure, not assume.
- **Evaluation**: always the same success predicate computed from state in each simulator; report per-simulator numbers.

## Compute triage (ask the probe, then decide)
- No NVIDIA GPU or <~6 GB VRAM: prefer MuJoCo (CPU) for training; Isaac Sim/Lab may still run small scenes but rendering and many-env runs are limited. Check the Isaac Sim version's stated requirements before committing; third-party notes put a realistic minimum around 8 GB VRAM, which is a claim to verify, not a fact. In the author's project an Isaac Sim world was already written with a note that path tracing is too heavy for 6 GB (renderer set to RaytracedLighting), so small scenes were considered feasible.
- Many cores, little VRAM (author's machine, as an example: 20 cores, 31 GB RAM, RTX 4050 6 GB): MuJoCo with ~14 workers worked for DAgger; training and a second heavy job slow each other, so serialize them.
- Cosmos: needs a large GPU; assume remote/hosted unless the probe shows otherwise, and ask for the Hugging Face token/licence acceptance.
- Disk: Isaac Sim alone was ~26 GB on the author's machine; check free space before downloading asset packs or Cosmos weights.

## Questions to ask in the intake (only the ones the repo does not answer)
1. Which simulator(s): train in one, validate in another? Real robot at the end?
2. Which robot description exists (URDF/MJCF/USD) and is its controller the one you will deploy?
3. Time budget and whether the machine may be fully used by training.
4. Willingness to download (asset packs, weights, ~GB) and to use accounts/tokens.
