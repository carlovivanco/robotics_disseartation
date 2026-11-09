"""Generate demonstrations with the scripted ratchet expert (scripts/ratchet_expert.py), in the same HDF5 layout as the human demos
(data/demo_i/observations [T,128], actions [T,7]); actions are always the expert's CLEAN label at the visited state.

Modes (each targets a weakness of the human demos, which are all single-grasp, ~1 rad of wrist travel, no recoveries):
  full      free start -> approach, grasp, ratchet to the end        (human demos: the BC never closes the gripper from a free start)
  unscrew   start grasped, bolt at the start of the thread           (the multi-grasp re-grasp cycles the human demos lack)
  resume    start grasped with the bolt half unscrewed               (finishing the last turns)
  approach  free start, stops once the handle has been held 20 steps (extra approach/close samples)
  recover   random start + injected faults (gripper opens, shoves, wrist twists, noise bursts); executed actions are perturbed,
            labels stay clean (DART-style), so the data shows how to come back from bad states
  all       the above in the proportions of --counts

  python scripts/gen_expert_demos.py --mode all --counts 150 150 80 150 200 --out ~/runs/data/demo_expert.hdf5
"""
import argparse
import multiprocessing as mp
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
MODES = ("full", "unscrew", "resume", "approach", "recover")
STAGE = dict(full=0, unscrew=1, resume=2, approach=0)


def _episode(args):
    mode, seed, noise, horizon = args
    import train_bc_rl as T
    from ratchet_expert import expert_action
    rng = np.random.default_rng(seed)
    stage = STAGE.get(mode, int(rng.choice([0, 1, 2], p=[0.3, 0.45, 0.25])))
    fe = T.FlatEnv([float(i == stage) for i in range(4)], horizon)
    np.random.seed(seed % (2**32))
    o, _ = fe.reset()
    O, A, held, faults = [], [], 0, []
    if mode == "recover":
        for _ in range(int(rng.integers(1, 4))):
            faults.append(dict(t=int(rng.integers(30, 900)), kind=str(rng.choice(["drop", "shove", "twist", "burst"])),
                               len=int(rng.integers(5, 20)), vec=rng.uniform(-1, 1, 7)))
    ok = False
    for t in range(horizon):
        a_exp = expert_action(fe, o)
        a = a_exp.copy()
        a[:6] += rng.normal(0, noise, 6)
        for f in faults:
            if f["t"] <= t < f["t"] + f["len"]:
                if f["kind"] == "drop":
                    a[6] = -1.0
                elif f["kind"] == "shove":
                    a[:3] = f["vec"][:3]
                elif f["kind"] == "twist":
                    a[5] = np.sign(f["vec"][5]) or 1.0
                else:
                    a[:6] += rng.normal(0, 0.5, 6)
        O.append(o.copy()); A.append(a_exp)
        o, _, _, trunc, _ = fe.step(np.clip(a, -1, 1).astype(np.float32))
        if mode == "approach":
            held = held + 1 if fe.env._check_grasp(gripper=fe.env.robots[0].gripper, object_geoms=fe.handle) else 0
            if held >= 20:
                ok = True
                break
        elif fe.env._check_success():
            ok = True
            break
        if trunc:
            break
    return mode, stage, ok, np.array(O, np.float32), np.array(A, np.float32), fe._joints()[1]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", default="all", choices=MODES + ("all",))
    p.add_argument("--n", type=int, default=100, help="episodes for a single mode")
    p.add_argument("--counts", type=int, nargs=5, default=[150, 150, 80, 150, 200], help="episodes per mode for --mode all: " + " ".join(MODES))
    p.add_argument("--noise", type=float, default=0.05, help="std of Gaussian noise added to the executed pose action")
    p.add_argument("--horizon", type=int, default=3000)
    p.add_argument("--workers", type=int, default=12)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--min-success", type=float, default=0.0, help="exit with an error if any mode keeps a smaller fraction of its episodes (the expert is broken or the horizon too short; a biased set is worse than none)")
    p.add_argument("--out", default=os.path.expanduser("~/runs/data/demo_expert.hdf5"))
    a = p.parse_args()
    jobs = []
    for m, n in (zip(MODES, a.counts) if a.mode == "all" else [(a.mode, a.n)]):
        jobs += [(m, a.seed * 100000 + len(jobs) + i + 1, a.noise, a.horizon) for i in range(n)]
    import h5py
    t0, kept, frames, tot = time.time(), {}, 0, {}
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with h5py.File(a.out, "w") as f, mp.get_context("spawn").Pool(a.workers) as pool:
        g = f.create_group("data")
        for k, (mode, stage, ok, O, A, prog) in enumerate(pool.imap_unordered(_episode, jobs)):
            tot[mode] = tot.get(mode, 0) + 1
            if not ok:
                print(f"  failed {mode} stage {stage}: {len(O)} steps, final progress {prog:.2f} rad", flush=True)
            if ok:
                d = g.create_group(f"demo_{len(g)}")
                d.create_dataset("observations", data=O, compression="gzip"); d.create_dataset("actions", data=A, compression="gzip")
                d.attrs.update(mode=mode, stage=stage)
                kept[mode] = kept.get(mode, 0) + 1; frames += len(O)
                f.flush()  # a killed run still leaves a readable file
            if (k + 1) % 20 == 0:
                print(f"{k+1}/{len(jobs)} episodes, kept {kept}, {frames} frames, {time.time()-t0:.0f}s", flush=True)
    print(f"done: kept {kept} of {tot}, {frames} frames -> {a.out}", flush=True)
    low = {m: f"{kept.get(m, 0)}/{n}" for m, n in tot.items() if kept.get(m, 0) < a.min_success * n}
    if low:
        sys.exit(f"ERROR: success fraction below {a.min_success} for {low}: the data is biased toward easy starts; fix the expert/horizon before using it")


if __name__ == "__main__":
    main()
