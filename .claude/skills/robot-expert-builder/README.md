# robot-expert-builder

A Claude Code skill: from a robot-manipulation task description to a verified **expert** (teacher) policy and a learner trained from it (demonstrations, DAgger, recovery data), across **MuJoCo/robosuite, Gazebo, Isaac Sim and Isaac Lab**. It asks which simulator you want and probes your compute first; checks whether the environment exists and works; sources or generates assets; builds and verifies the expert; trains; and reports with an explicit evidence ceiling.

## Install

A skill is a folder with a `SKILL.md` (frontmatter `name` + `description`); the agent reads the description and loads the rest when the task matches. The folder name must be `robot-expert-builder`. Replace `<owner>` with the GitHub account that hosts this repo.

### Claude Code
```bash
# for one project (shared with whoever clones the project)
git clone https://github.com/<owner>/robot-expert-builder.git <project>/.claude/skills/robot-expert-builder
# or for all your projects
git clone https://github.com/<owner>/robot-expert-builder.git ~/.claude/skills/robot-expert-builder
```
Restart Claude Code (or open a new session) and ask it to list its skills; `robot-expert-builder` should appear. It triggers on requests like "build me an expert for ...", "generate demos and run DAgger", "set up this task in Isaac Lab". There is no plugin manifest here, so the `/plugin install` route is not available; clone the folder as above.

### Codex (OpenAI Codex CLI)
```bash
# global
git clone https://github.com/<owner>/robot-expert-builder.git ~/.codex/skills/robot-expert-builder
# or per project (the cross-agent location)
git clone https://github.com/<owner>/robot-expert-builder.git <project>/.agents/skills/robot-expert-builder
```
Restart Codex afterwards. These paths come from third-party guides and the `openai/skills` installer description, which were not fully consistent with each other, and **this skill has not been tested in Codex**. Check the official page (https://developers.openai.com/codex/skills) for the current location, and use the `$skill-installer` command there if you prefer.

### Other agents
Tools that follow the Agent Skills convention (a `SKILL.md` inside a skill folder) can load it from their own skills directory. Same caveat: untested.

### Keep one copy, several agents
```bash
git clone https://github.com/<owner>/robot-expert-builder.git ~/skills/robot-expert-builder
ln -s ~/skills/robot-expert-builder ~/.claude/skills/robot-expert-builder
ln -s ~/skills/robot-expert-builder ~/.codex/skills/robot-expert-builder
```
Update with `git -C ~/skills/robot-expert-builder pull`; uninstall by deleting the folder or the symlink.

### Check the install
```bash
python3 <skill>/scripts/check_skill.py     # structure: frontmatter, references, script syntax
bash <skill>/scripts/probe_env.sh          # read-only: cores, RAM, disk, GPU, installed simulators
```

## Requirements
Python 3 and bash. Everything else depends on what you ask the skill to do: a simulator (MuJoCo/robosuite, Gazebo + ROS 2, Isaac Sim / Isaac Lab), a GPU for Isaac or learner training, `nvidia-smi` for the probe. The probe tells you what is missing. The skill never installs, downloads or rents anything without asking you first.

## How to use it
Just describe the task to the agent, in any language. Examples:
- "I want a Franka to stack 3 cubes in Isaac Lab and learn it by imitation. Build me the expert."
- "Tengo una política entrenada en MuJoCo; quiero validarla en Gazebo."
- "The expert only succeeds 40% of the time when generating demos. What do I do?"

What happens, in order (details in `SKILL.md`):
0. It runs the read-only probe and asks which simulator(s) you want.
1. It writes a one-page `tasks/<name>/task.md` (goal, success criterion, observations vs privileged state, variations) and asks you to confirm it.
2. It checks whether the environment exists and works, or builds the smallest one from the spec.
3. It sources assets (existing library, procedural CAD; Cosmos only for visual realism), asking before any download.
4. It builds the expert, memoryless and verified over the whole initial distribution, then generates demos, runs a small pilot, and only then the long DAgger run.
5. It evaluates with first-success scoring, records provenance, and writes a report with an explicit evidence ceiling.

## Layout
- `SKILL.md`: the workflow (stages 0-8) and working rules.
- `references/`: simulators and compute triage, assets (NVIDIA SimReady/Isaac, Cosmos), data and pilot, compute fallbacks.
- `assets/`: generic pipeline skeleton and report template.
- `scripts/`: `probe_env.sh`, `record_provenance.sh`, `verify_{mujoco,gazebo,isaac}.sh`, `check_skill.py`.
- `evals/`: plan-only behaviour tests with assertions.
- `examples/bolt-unscrewing/`: the project this skill came from (a Franka unscrewing bolts of several sizes). Its scripts are not part of the skill.

## Status (what has actually been checked)
| Item | Status |
|---|---|
| Structure (`scripts/check_skill.py`) | run, PASS |
| `scripts/verify_mujoco.sh`, `scripts/verify_gazebo.sh` | run on the author's machine (MuJoCo 3.3.7, Gazebo `gz sim` 8.11), PASS |
| `scripts/probe_env.sh` | run once, output as expected |
| `scripts/verify_isaac.sh sim` | run: PASS (Isaac Sim 6.0.1, RTX 4050) |
| `scripts/verify_isaac.sh lab` | written, NOT verified (Isaac Lab not installed on the author machine) |
| `scripts/record_provenance.sh`, `PILOT=1` in the bolt example pipeline | run on the bolt task: pipeline ran end to end (generate, DAgger, eval, provenance). Learner success 0 % with 8 demos and 1 iteration, as expected for a pilot; it proves the plumbing, not the result |
| Behaviour evals 1-8 | 1-3 run once with the skill; 4-8 run 2x with and 2x without it: 34.5/38 vs 21/38 assertion points, self-graded, small n (see `evals/README.md`) |
| LeRobotDataset export | guidance only, no converter |
| Cosmos / SimReady statements | from web searches on 2026-11-08, not from using them; re-check before relying on them |

Behaviour evals 4-8 include a no-skill baseline, but with n = 2, a self-grader and a baseline that still sees the project CLAUDE.md, treat the gap as indicative, not proven.

## License
Apache-2.0 (see `LICENSE`).

Copyright 2026 Carlo Felipe Vivanco Coronado
