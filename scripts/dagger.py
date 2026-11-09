"""DAgger on the BC policy with the scripted ratchet expert (scripts/ratchet_expert.py) as the queryable expert.

 0. BC on the union of the human demos and the expert demos (normalisation fixed here, saved with every checkpoint).
 1. Roll out the learner (each step the expert acts with probability beta, else the learner), label EVERY visited state with the
    expert's action, aggregate with all previous data, retrain the policy on the aggregate. Some episodes are pure learner (beta=0)
    and are the success numbers reported per iteration.
 2. The final checkpoint is in train_bc_rl's format: use it with `train_bc_rl.py train --init <ckpt>` to fine-tune with TD3+BC.

  python scripts/dagger.py --demos ~/runs/data/demo_clean.hdf5 ~/runs/data/demo_expert.hdf5 --out ~/runs/dagger1
"""
import argparse
import multiprocessing as mp
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
_W = {}


def _worker(job):
    """One episode. job: (actor state dict as numpy, beta, seed, horizon, noise)."""
    sd, beta, seed, horizon, noise, probs, pose_sigma = job
    import torch
    import train_bc_rl as T
    from ratchet_expert import expert_action
    torch.set_num_threads(1)
    if "fe" not in _W:
        _W["fe"] = T.FlatEnv(probs, horizon)
        _W["net"] = T.Actor(np.zeros(7), np.ones(7), in_dim=len(sd["_om"]))
    fe, net = _W["fe"], _W["net"]
    net.load_state_dict({k: torch.tensor(v) for k, v in sd.items() if not k.startswith("_")})
    om, os_ = sd["_om"], sd["_os"]
    rng = np.random.default_rng(seed)
    off = np.zeros(128, np.float32); off[57:60] = rng.normal(0, rng.uniform(0, pose_sigma), 3)  # what a vision estimate of the bolt would add
    o, info = fe.reset()
    stage, O, A, ok, best = info["stage"], [], [], False, 0.0
    for t in range(horizon):
        a_exp = expert_action(fe, o)
        if rng.random() < beta:
            a = a_exp
        else:
            with torch.no_grad():
                a = net(torch.tensor(T.norm(o + off, om, os_))[None])[0].numpy()
            a = np.clip(a + rng.normal(0, noise, 7) * np.array([1, 1, 1, 1, 1, 1, 0]), -1, 1)
        O.append(o + off); A.append(a_exp)  # learner sees the noisy pose, the label comes from the clean state
        o, _, _, trunc, _ = fe.step(a.astype(np.float32))
        best = max(best, fe._joints()[1])
        if fe.env._check_success():
            ok = True
            break
        if trunc:
            break
    return stage, beta, ok, best, np.array(O, np.float32), np.array(A, np.float32)


def load(paths):
    import h5py
    O, A = [], []
    for p in paths:
        with h5py.File(os.path.expanduser(p), "r") as f:
            for k in f["data"]:
                O.append(f["data"][k]["observations"][:]); A.append(f["data"][k]["actions"][:])
    return np.concatenate(O).astype(np.float32), np.concatenate(A).astype(np.float32)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--demos", nargs="+", required=True)
    p.add_argument("--out", default=os.path.expanduser("~/runs/dagger1"))
    p.add_argument("--iters", type=int, default=8)
    p.add_argument("--eps", type=int, default=90, help="episodes per iteration")
    p.add_argument("--pure-frac", type=float, default=0.34, help="share of episodes with beta=0 (pure learner)")
    p.add_argument("--beta", type=float, nargs="+", default=[0.5, 0.3, 0.2, 0.1], help="expert prob per iteration (last value repeats)")
    p.add_argument("--epochs0", type=int, default=40)
    p.add_argument("--epochs", type=int, default=8)
    p.add_argument("--horizon", type=int, default=2000)
    p.add_argument("--noise", type=float, default=0.05)
    p.add_argument("--workers", type=int, default=14)
    p.add_argument("--probs", type=float, nargs=4, default=[0.3, 0.45, 0.25, 0.0], help="stage mix of the on-policy episodes")
    p.add_argument("--pose-noise", type=float, default=0.0, help="max sigma (m) of the bolt-position error: per-episode offset on rollouts + per-sample augmentation in the fit")
    a = p.parse_args()
    import h5py
    import torch
    import train_bc_rl as T
    os.makedirs(a.out, exist_ok=True)
    O, A = load(a.demos)
    F = T.feat(O)  # + misalignment feature (129-D policy input)
    om, os_, am, as_ = F.mean(0), F.std(0) + 1e-8, A.mean(0), A.std(0) + 1e-8
    del F
    print(f"initial data: {len(O)} frames", flush=True)
    S = [torch.tensor(T.norm(O, om, os_), device=T.DEV, dtype=torch.float16)]  # fp16: 5M frames do not fit in 6 GB as fp32 (+ the cat copy)
    Y = [torch.tensor((A - am) / as_, dtype=torch.float32, device=T.DEV)]
    net = T.Actor(am, as_, in_dim=len(om)).to(T.DEV)

    aug = torch.zeros(len(om), device=T.DEV); aug[57:60] = torch.tensor(a.pose_noise / os_[57:60], dtype=torch.float32, device=T.DEV) / 2

    def fit(epochs, lr):
        s, y = torch.cat(S), torch.cat(Y)
        opt = torch.optim.Adam(net.net.parameters(), lr=lr, weight_decay=1e-5)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
        for ep in range(epochs):
            net.train(); perm = torch.randperm(len(s), device=T.DEV); tot = 0.0
            for i in range(0, len(perm), 512):
                j = perm[i:i + 512]
                sj = s[j].float()
                loss = torch.nn.functional.smooth_l1_loss(net.net(sj + aug * torch.randn_like(sj)), y[j])
                opt.zero_grad(); loss.backward(); opt.step(); tot += loss.item() * len(j)
            sched.step()
        net.eval()
        return tot / len(s)

    def save(name):
        torch.save(T.pack(net, am, as_, om, os_), os.path.join(a.out, name))

    print(f"BC on {len(O)} frames: loss {fit(a.epochs0, 3e-4):.4f}", flush=True)
    save("dagger_0.pt")
    ctx = mp.get_context("spawn")
    new_obs, new_act = [], []
    with ctx.Pool(a.workers) as pool:
        for it in range(1, a.iters + 1):
            t0 = time.time()
            sd = {k: v.detach().cpu().numpy() for k, v in net.state_dict().items()}
            sd["_om"], sd["_os"] = om, os_
            beta = a.beta[min(it - 1, len(a.beta) - 1)]
            n_pure = int(a.eps * a.pure_frac)
            jobs = [(sd, 0.0 if i < n_pure else beta, 1000 * it + i, a.horizon, a.noise, a.probs, a.pose_noise) for i in range(a.eps)]
            res = pool.map(_worker, jobs, chunksize=1)
            stats = {}
            for stage, b, ok, best, O2, A2 in res:
                new_obs.append(O2); new_act.append(A2)
                S.append(torch.tensor(T.norm(O2, om, os_), device=T.DEV, dtype=torch.float16)); Y.append(torch.tensor((A2 - am) / as_, dtype=torch.float32, device=T.DEV))
                if b == 0.0:
                    stats.setdefault(stage, []).append((ok, best))
            frames = sum(len(x[4]) for x in res)
            rep = " ".join(f"s{st}: succ {np.mean([x[0] for x in v]):.2f} prog {np.mean([x[1] for x in v]):.1f} (n={len(v)})" for st, v in sorted(stats.items()))
            loss = fit(a.epochs, 1e-4)
            print(f"iter {it} beta={beta} +{frames} frames (total {sum(len(s) for s in S)}) | pure learner: {rep} | loss {loss:.4f} | {time.time()-t0:.0f}s", flush=True)
            save(f"dagger_{it}.pt")
            with h5py.File(os.path.join(a.out, "dagger_data.hdf5"), "w") as f:
                g = f.create_group("data")
                for i, (o2, a2) in enumerate(zip(new_obs, new_act)):
                    d = g.create_group(f"demo_{i}"); d.create_dataset("observations", data=o2, compression="gzip"); d.create_dataset("actions", data=a2, compression="gzip")
    save("final.pt")
    print("done", flush=True)


if __name__ == "__main__":
    main()
