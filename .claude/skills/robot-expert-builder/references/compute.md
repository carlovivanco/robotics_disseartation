# When local compute is not enough

Decide from the probe (`scripts/probe_env.sh`) and a pilot run's timing, not from guesses: time per episode x episodes needed x iterations vs the time the user accepts.

## Options, cheapest first
1. **Shrink the job**: fewer episodes/iterations, smaller horizon, half-precision data on GPU, fewer simulator instances. Often enough.
2. **Serialize**: training and a second heavy job slow each other on one machine (seen here with DAgger plus simulation checks); run them one after the other.
3. **Another machine the user owns** (lab workstation, server): same repo, same conda env; copy checkpoints and data.
4. **Rented GPU/CPU in the cloud** (RunPod, a cloud VM, a university cluster). Needed mostly for Isaac Lab with many environments, large Cosmos models, or many CPU cores for MuJoCo rollouts.

## Rules for options 3-4
- The user decides; never create accounts, spend money, or upload data/code without an explicit yes. Ask for: provider, budget cap, time limit, whether data may leave the machine.
- Start with the smallest instance that runs the pilot; check its GPU/driver against the simulator's stated requirements before the long run.
- Keep the same provenance (`scripts/record_provenance.sh`) on the remote run and copy the run directory back.
- Shut instances down when the job ends; say so in the report.
- Secrets (tokens, keys) never go into scripts, logs or the repo.
