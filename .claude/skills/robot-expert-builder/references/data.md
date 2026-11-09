# Data: sources, format, quality gates, pilot

## 1. Search before generating
Existing datasets first (LeRobot / Hugging Face Hub, Open X-Embodiment, simulator-specific sets). A dataset is usable directly only if it matches: task, robot and gripper, action space and rate, cameras, state features, licence. A near match (other robot or scene) is pretraining or co-training material, not a drop-in. Take dataset facts and licences from the current dataset card, never from memory. If nothing matches the exact scene and control contract, generate in the pinned environment (this is the usual case for custom tasks like the bolt) and say that a search found nothing.

## 2. Format
Keep the project's working format while iterating (the bolt example uses HDF5: `data/demo_i/observations [T,D]`, `actions [T,7]`). When sharing or training with LeRobot, export to **LeRobotDataset** at the end: it is the community standard for robot-learning data and Hub publication. `lerobot` was not installed on the author's machine (only h5py and huggingface_hub were); check yours, ask before installing it, and verify any converter by loading the result back and comparing frame counts and a few observations.

## 3. Define before collecting
Episode boundary (start stage, termination), observation and action definitions and rates, success label, train/val split rule (split by episode, never by frame), storage format. Record these in `task.md`.

## 4. Quality gates
- Keep only demonstrations that meet the success definition for an expert-imitation set; discard failed oracle episodes. DAgger and recovery data are the exception: they keep non-expert states on purpose, but their labels are always the expert's clean action.
- Stop loudly if the expert's success rate collapses: a generator that quietly keeps 20% of episodes produces a biased dataset (only the easy initial conditions survive). Filtering failed episodes is the default; the *gate* is separate: a minimum success fraction per mode, with an error exit below it (in the bolt example: `gen_expert_demos.py --min-success`), so a bad expert is noticed instead of silently thinned.
- Coverage beats count: constrain the workspace, then fill it densely (every start stage, every size, fault recoveries).

- A parallel generator can hang if one worker dies (out of memory, crash): the pool waits forever for a lost job while every process sleeps. Signs: no log line for several times the usual interval and near-zero CPU load with live processes. Write each demo to disk as it finishes (so a kill loses little), put a wall-clock timeout on the stage, and check the demo count per mode afterwards instead of trusting the planned total. (Seen once in the bolt project: 475 of 480 demos were saved, the last job lost.)

## 5. Pilot before scale
Before an hours-long job run the same pipeline tiny: a handful of demos per mode, 1 DAgger iteration with a few episodes, 1 evaluation. It must finish end to end, write every artifact, and the pilot's numbers must look sane (non-zero success in the easiest stage, loss decreasing). Only then launch the full run. In `assets/pipeline.sh.template` set `PILOT=1`.
