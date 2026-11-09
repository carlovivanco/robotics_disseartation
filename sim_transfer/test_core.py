"""Checks policy_core against the real MuJoCo env: obs layout and policy output must match.
  cd <repo> && REMOVE_SLIDE=0.030 python sim_transfer/test_core.py ~/runs/dagger7/final.pt"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts")); sys.path.insert(0, os.path.dirname(__file__))
import numpy as np, torch
import train_bc_rl as T
import policy_core as P

ck = os.path.expanduser(sys.argv[1])
pol = P.Policy(ck)
c = torch.load(ck, map_location="cpu", weights_only=True)
actor = T.Actor(c["am"], c["as_"], in_dim=len(c["om"])); actor.load_state_dict(c["actor"]); actor.eval()
worst_obs = worst_act = worst_rel = 0.0
rng = np.random.default_rng(1)
for ep in range(12):  # all four init stages (bolt turned by different amounts), gentle random motion
    fe = T.FlatEnv([0.25, 0.25, 0.25, 0.25], 300)
    o, _ = fe.reset()
    for t in range(30):
        o, *_ = fe.step(rng.uniform(-1, 1, 7).astype(np.float32) * 0.1)
        hinge = fe.env.sim.data.get_joint_qpos(fe.env.nuts[0].joints[1])
        ob = P.build_obs(o[0:7], o[21:28], o[35:38], o[38:42], o[46], -o[47], o[48], -o[49], o[57:60], hinge, qdd=o[28:35])
        d = np.abs(ob - o)
        rel = np.r_[50:57, 114:121]  # bolt-in-eef-frame terms: the env computes them with a sub-step lag (<= ~0.08 when the hand moves fast)
        for sl in (slice(53, 57), slice(117, 121)):  # near w = 0 the sign of this quaternion is decided by sub-step noise: compare up to sign
            d[sl] = min(np.abs(ob[sl] - o[sl]).max(), np.abs(ob[sl] + o[sl]).max())
        worst_rel = max(worst_rel, d[rel].max()); d[rel] = 0
        worst_obs = max(worst_obs, d.max())
        with torch.no_grad():
            ref = actor(torch.tensor(T.norm(o, c["om"].numpy(), c["os"].numpy()))[None])[0].numpy()
        worst_act = max(worst_act, np.abs(pol(o) - ref).max())
print(f"max |obs_built - obs_env| = {worst_obs:.2e} (relative terms: {worst_rel:.2e})   max |action_core - action_train| = {worst_act:.2e}")
assert worst_obs < 5e-3 and worst_rel < 0.1 and worst_act < 1e-4, "MISMATCH"
print("OK")
