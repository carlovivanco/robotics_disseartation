"""How much error in the bolt position estimate (what YOLO + depth would give) can a policy take? Evaluates a checkpoint with a
per-episode constant offset N(0, sigma) added to the bolt position in the observation (indices 57:60), per stage and sigma (mm).

  python scripts/eval_noisy_pose.py --ckpt ~/runs/dagger2/final.pt --sigmas 0 2 5 10 --episodes 12
"""
import argparse
import multiprocessing as mp
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
_W = {}


def _job(j):
    ckpt, stage, sigma, seed, horizon, first = j
    import torch
    import train_bc_rl as T
    torch.set_num_threads(1)
    if "ck" not in _W:
        ck = torch.load(ckpt, map_location="cpu", weights_only=True)
        net = T.Actor(ck["am"], ck["as_"], in_dim=len(ck["om"])); net.load_state_dict(ck["actor"]); net.eval()
        _W.update(ck=ck, net=net, om=ck["om"].numpy(), os=ck["os"].numpy())
    fe = T.FlatEnv([float(i == stage) for i in range(4)], horizon)
    rng = np.random.default_rng(seed)
    off = np.zeros(128, np.float32); off[57:60] = rng.normal(0, sigma / 1000, 3)
    o, _ = fe.reset()
    d = float(getattr(fe.env, "bolt_d", 5))  # bolt size drawn at this reset (mm)
    t = 0
    while True:
        with torch.no_grad():
            a = _W["net"](torch.tensor(T.norm(o + off, _W["om"], _W["os"]))[None])[0].numpy()
        o, _, _, trunc, info = fe.step(a); t += 1
        if first and fe.env._check_success():  # stop at the first success (as DAgger counts it), not the state after the full horizon
            return stage, sigma, 1.0, fe.max_rot, t, d
        if trunc:
            return stage, sigma, info["ep"]["success"], info["ep"]["max_rot"], t, d


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True)
    p.add_argument("--sigmas", type=float, nargs="+", default=[0, 2, 5, 10])
    p.add_argument("--stages", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--episodes", type=int, default=12)
    p.add_argument("--horizon", type=int, default=2000)
    p.add_argument("--first-success", action="store_true")
    p.add_argument("--workers", type=int, default=14)
    p.add_argument("--seed0", type=int, default=0, help="offset added to the episode seeds (use a new one for fresh starts)")
    a = p.parse_args()
    jobs = [(os.path.expanduser(a.ckpt), s, sg, 100 * i + s + a.seed0, a.horizon, a.first_success) for s in a.stages for sg in a.sigmas for i in range(a.episodes)]
    with mp.get_context("spawn").Pool(a.workers) as pool:
        res = pool.map(_job, jobs, chunksize=1)
    print("stage  sigma_mm  success  mean_max_rot  steps(all eps)")
    for s in a.stages:
        for sg in a.sigmas:
            r = [x for x in res if x[0] == s and x[1] == sg]
            print(f"{s:5d} {sg:9.0f} {np.mean([x[2] for x in r]):8.2f} {np.mean([x[3] for x in r]):12.2f} {np.mean([x[4] for x in r]):10.0f}")
    print("per bolt size (stage sigma_mm size_mm n success)")
    for s in a.stages:
        for sg in a.sigmas:
            for d in sorted({x[5] for x in res}):
                r = [x for x in res if x[0] == s and x[1] == sg and x[5] == d]
                if r:
                    print(f"{s:5d} {sg:9.0f} {d:7.0f} {len(r):4d} {np.mean([x[2] for x in r]):8.2f}")
