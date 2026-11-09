"""TD3+BC fine-tuning: start from the behavior-cloning policy and improve it with RL in the simulator.

The actor is the BC network (loaded from bc_model_best_SD.pth) and keeps a BC loss on the human demos,
annealed down so RL can overtake the demos. The critic learns only from simulator transitions (the demos
store no rewards), so the demos act as a regulariser on the actor, not as critic data.

Env actions use the demos' controller scaling (0.1 m / 0.05 rad output_max, measured from demo motion), so BC actions need no conversion.

  python scripts/train_bc_rl.py train --steps 1000000 --out ~/runs/bcrl1
  python scripts/train_bc_rl.py eval --ckpt ~/runs/bcrl1/ckpt.pt
"""
import argparse
import os
import time

import gymnasium as gym
import h5py
import numpy as np
import torch
import torch.nn as nn
import robosuite.utils.binding_utils as binding_utils
from robosuite.controllers import load_composite_controller_config
from robosuite.environments.manipulation.bolt_screwdriving_dissassembly import BoltScrewdrivingDisassembly
from stable_baselines3.common.vec_env import SubprocVecEnv

# robosuite rewrites MUJOCO_GL to "wgl" when imported, which workers would inherit and mujoco would reject
os.environ["MUJOCO_GL"] = os.environ.get("MUJOCO_GL_WANTED", "egl")
binding_utils._MUJOCO_GL = os.environ["MUJOCO_GL"]

REMOVE_SLIDE = float(os.environ.get("REMOVE_SLIDE", "0.012"))  # 0.030: unscrew the bolt out of the hole (2.5 turns) instead of one turn
LIFT_SLIDE = float(os.environ.get("LIFT_SLIDE", "0"))  # 0.08: after the thread, lift the bolt 8 cm out of the hole (see the env's lift_slide)
BOLT_SIZES = tuple(float(x) for x in os.environ.get("BOLT_SIZES", "5").split(","))  # e.g. 4,5,6,8: metric sizes (mm) drawn per episode
BOLT_XY_RANGE = float(os.environ.get("BOLT_XY_RANGE", "0.06"))  # m, half-width of the random bolt location (0 = the old fixed spot)
DEMOS = os.path.expanduser("~/runs/data/demo_clean.hdf5")  # idle frames mostly removed (scripts/clean_demos in runs/demo_audit)
BC_WEIGHTS = os.path.expanduser("~/runs/data/bc_clean.pt")
OBS_DIM, ACT_DIM, H1, H2 = 128, 7, 256, 1024  # H1/H2: HIDDEN_DIM1/2 in Imitation.py
DEV = "cuda" if torch.cuda.is_available() else "cpu"


def controller_cfg():
    cfg = load_composite_controller_config(controller=None, robot="Panda")
    cfg["body_parts"]["right"].update({
        "type": "OSC_POSE", "input_max": [1.0] * 6, "input_min": [-1.0] * 6,
        "output_max": [0.1] * 3 + [0.05] * 3, "output_min": [-0.1] * 3 + [-0.05] * 3,  # measured from the demos: 0.025 m and 0.012 rad of motion per step per unit action
        "kp": 150, "damping_ratio": 1.0, "impedance_mode": "fixed", "input_ref_frame": "base",
    })
    return cfg


class FlatEnv(gym.Env):
    """Flattened 128-D observation (same layout as the demos) and per-episode stats for logging."""

    def __init__(self, probs, horizon=2000, render=False, offscreen=False):  # render: live mjviewer window, offscreen: for video frames
        # workers re-import robosuite, which overwrites the backend again
        binding_utils._MUJOCO_GL = os.environ["MUJOCO_GL"]
        np.random.seed(int.from_bytes(os.urandom(4), "little"))  # distinct stage sampling per worker
        self.env = BoltScrewdrivingDisassembly(
            robots="Panda", gripper_types="default", env_configuration="opposed", controller_configs=controller_cfg(),
            has_renderer=render, renderer="mjviewer", has_offscreen_renderer=offscreen, control_freq=20, horizon=horizon, use_object_obs=True,
            use_camera_obs=False, reward_shaping=True, single_object_mode=2, nut_type="m5",
            init_mode="mixed", init_probs=tuple(probs), bolt_xy_range=BOLT_XY_RANGE, removal_slide=REMOVE_SLIDE, lift_slide=LIFT_SLIDE, bolt_sizes=BOLT_SIZES)
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (OBS_DIM,), np.float32)
        self.action_space = gym.spaces.Box(-1.0, 1.0, (ACT_DIM,), np.float32)
        self.handle = [g for g in self.env.nuts[0].contact_geoms if "handle_geom" in g]

    @staticmethod
    def _flat(o):
        return np.concatenate([np.asarray(v, np.float32).ravel() for v in o.values()])

    def _joints(self):
        slide, rot = self.env.nuts[0].joints[:2]
        return float(self.env.sim.data.get_joint_qpos(slide)), -float(self.env.sim.data.get_joint_qpos(rot))  # rot reported as unscrewing progress (clockwise = positive)

    def reset(self, seed=None, options=None):
        o = self.env.reset()
        self.n, self.grasp, self.ret = 0, 0, 0.0
        self.max_slide, self.max_rot = self._joints()
        return self._flat(o), {"stage": self.env.init_stage}

    def step(self, a):
        o, r, done, info = self.env.step(a)
        slide, rot = self._joints()
        self.n += 1
        self.ret += r
        self.grasp += self.env._check_grasp(gripper=self.env.robots[0].gripper, object_geoms=self.handle)
        self.max_slide, self.max_rot = max(self.max_slide, slide), max(self.max_rot, rot)
        if done:  # horizon only: report as truncation so the learner keeps bootstrapping
            info["ep"] = dict(ret=self.ret, grasp=self.grasp / self.n, max_slide=self.max_slide, max_rot=self.max_rot,
                              success=float(self.env._check_success()), stage=self.env.init_stage)
        return self._flat(o), r, False, bool(done), info


class Actor(nn.Module):
    """BC network + de-normalisation; output is the env action in [-1, 1] (straight-through clamp)."""

    def __init__(self, am, as_, in_dim=OBS_DIM):  # in_dim = 129 for policies that also get the pad/handle misalignment (feat)
        super().__init__()
        self.net = nn.Sequential(nn.Linear(in_dim, H1), nn.LayerNorm(H1), nn.ReLU(), nn.Dropout(0.0),
                                 nn.Linear(H1, H2), nn.LayerNorm(H2), nn.ReLU(), nn.Dropout(0.0), nn.Linear(H2, ACT_DIM))
        self.register_buffer("am", torch.as_tensor(am, dtype=torch.float32))
        self.register_buffer("as_", torch.as_tensor(as_, dtype=torch.float32))

    def forward(self, x):
        raw = self.net(x) * self.as_ + self.am
        return raw + (raw.clamp(-1, 1) - raw).detach()


class Critic(nn.Module):
    def __init__(self):
        super().__init__()
        mk = lambda: nn.Sequential(nn.Linear(OBS_DIM + ACT_DIM, 512), nn.ReLU(), nn.Linear(512, 256), nn.ReLU(), nn.Linear(256, 1))
        self.q1, self.q2 = mk(), mk()

    def forward(self, s, a):
        x = torch.cat([s, a], 1)
        return self.q1(x), self.q2(x)


def load_demos(path=None):
    with h5py.File(path or DEMOS, "r") as f:
        ks = list(f["data"].keys())
        O = np.concatenate([f["data"][k]["observations"][:] for k in ks]).astype(np.float32)
        A = np.concatenate([f["data"][k]["actions"][:] for k in ks]).astype(np.float32)
    return O, A


def pack(actor, am, as_, om, os_, critic=None, critic_t=None, step=0):
    # tensors only, so checkpoints load with weights_only=True
    d = dict(actor=actor.state_dict(), am=torch.tensor(am), as_=torch.tensor(as_), om=torch.tensor(om), os=torch.tensor(os_), step=torch.tensor(step))
    if critic is not None:
        d.update(critic=critic.state_dict(), critic_t=critic_t.state_dict())
    return d


NOISY = list(range(28, 35)) + list(range(91, 98))  # joint_acc (+ its copy in proprio): numeric-derivative noise, ~4 rad/s^2 at reset vs ~0 in demos


def align_err(o):
    """Misalignment (rad, wrapped to +-pi/4) between the hand's finger axis and the square handle faces, from the observation alone
    (same quantity as ratchet_expert's e). The ratchet expert re-closes the gripper when |e| < 0.1: with only the raw quaternions the MLP
    could not hit that window and overshot the alignments (-> stalled with the wrist at q7 ~ -2 and a ~ 0)."""
    x, y, z, w = (o[..., 38 + i] for i in range(4))
    hand = np.arctan2(1 - 2 * (x * x + z * z), 2 * (x * y - z * w))
    x, y, z, w = (o[..., 60 + i] for i in range(4))
    bolt = np.arctan2(2 * (x * y + z * w), 1 - 2 * (y * y + z * z))
    return (hand - bolt + np.pi / 4) % (np.pi / 2) - np.pi / 4


def feat(o):
    return np.concatenate([o, align_err(o)[..., None]], -1).astype(np.float32)


def norm(o, om, os_):
    if len(om) == o.shape[-1] + 1:  # policy trained with the extra feature
        o = feat(o)
    z = np.clip((o - om) / np.maximum(os_, 1e-2), -5, 5).astype(np.float32)  # std floor: near-constant dims must not blow up
    z[..., NOISY] = 0.0
    return z


def train(a):
    os.makedirs(a.out, exist_ok=True)
    O, A = load_demos(a.demos)
    om, os_ = O.mean(0), O.std(0) + 1e-8  # exactly the BC training normalisation
    am, as_ = A.mean(0), A.std(0) + 1e-8
    init = None
    if a.init:  # DAgger/BC checkpoint in this script's format: its normalisation must be used with its weights
        init = torch.load(a.init, map_location=DEV, weights_only=True)
        om, os_, am, as_ = (init[k].cpu().numpy() for k in ("om", "os", "am", "as_"))
    Sd, Ad = torch.tensor(norm(O, om, os_), device=DEV), torch.tensor(A, device=DEV)
    del O
    actor = Actor(am, as_).to(DEV)
    if init is not None:
        actor.load_state_dict(init["actor"])
    else:
        res = actor.load_state_dict(torch.load(BC_WEIGHTS, map_location=DEV, weights_only=True), strict=False)
        assert not res.unexpected_keys and set(res.missing_keys) <= {"am", "as_"}, f"BC weights mismatch: {res}"
    actor_t, critic, critic_t = Actor(am, as_).to(DEV), Critic().to(DEV), Critic().to(DEV)
    actor_t.load_state_dict(actor.state_dict()); critic_t.load_state_dict(critic.state_dict())
    actor0 = Actor(am, as_).to(DEV).eval(); actor0.load_state_dict(actor.state_dict())  # frozen BC prior
    step0 = a.resume_step
    if a.resume:  # continue from a checkpoint: weights only (replay buffer and optimiser state are not saved), so the critic re-warms up
        ck = torch.load(a.resume, map_location=DEV, weights_only=True)
        assert torch.allclose(ck["om"].to(DEV), torch.tensor(om, device=DEV), atol=1e-4), "checkpoint was trained on different demos (pass the same --demos/--init)"
        actor.load_state_dict(ck["actor"]); actor_t.load_state_dict(ck["actor"])
        if "critic" in ck:
            critic.load_state_dict(ck["critic"]); critic_t.load_state_dict(ck["critic_t"])
        step0 = int(ck["step"]) if "critic" in ck else a.resume_step
        print(f"resumed {a.resume} at step {step0} (critic {'restored' if 'critic' in ck else 'fresh'})", flush=True)
    torch.save(pack(actor, am, as_, om, os_), os.path.join(a.out, "bc.pt"))  # BC-only baseline for `eval`
    a_opt = torch.optim.Adam(actor.parameters(), lr=a.actor_lr)
    c_opt = torch.optim.Adam(critic.parameters(), lr=a.critic_lr)

    venv = SubprocVecEnv([lambda: FlatEnv(a.init_probs, a.horizon) for _ in range(a.envs)])
    cap = a.buffer
    B = {k: torch.zeros((cap, d), device=DEV) for k, d in [("s", OBS_DIM), ("a", ACT_DIM), ("r", 1), ("s2", OBS_DIM), ("nd", 1)]}
    n_buf, ptr = 0, 0
    obs = norm(venv.reset(), om, os_)
    eps, t0, upd, last_log = [], time.time(), 0, 0
    stats = dict(q=0.0, bc=0.0)
    step = step0
    while step < a.steps:
        with torch.no_grad():
            act = actor(torch.tensor(obs, device=DEV)).cpu().numpy()
        act = np.clip(act + np.random.randn(*act.shape) * a.noise, -1, 1).astype(np.float32)
        nxt, rew, dones, infos = venv.step(act)
        nxt_n = norm(nxt, om, os_)
        s2 = nxt_n.copy()
        for i, d in enumerate(dones):
            if d:  # next state of the finished episode is the terminal observation, not the reset one
                s2[i] = norm(infos[i]["terminal_observation"], om, os_)
                eps.append(infos[i]["ep"])
        n = len(act)
        idx = (ptr + np.arange(n)) % cap
        B["s"][idx], B["a"][idx] = torch.tensor(obs, device=DEV), torch.tensor(act, device=DEV)
        B["r"][idx] = torch.tensor(rew * a.reward_scale, device=DEV, dtype=torch.float32)[:, None]
        B["s2"][idx], B["nd"][idx] = torch.tensor(s2, device=DEV), 1.0  # no true terminals, only time limits
        ptr, n_buf, step, obs = (ptr + n) % cap, min(n_buf + n, cap), step + n, nxt_n

        if n_buf < a.start:
            continue
        beta = max(a.bc_final, 1.0 - (1.0 - a.bc_final) * step / a.bc_anneal)
        for _ in range(int(a.utd * n)):
            upd += 1
            j = torch.randint(0, n_buf, (a.batch,), device=DEV)
            s, ac, r, s2b, nd = (B[k][j] for k in ("s", "a", "r", "s2", "nd"))
            with torch.no_grad():
                a2 = (actor_t(s2b) + (torch.randn_like(ac) * 0.1).clamp(-0.25, 0.25)).clamp(-1, 1)
                y = r + a.gamma * nd * torch.min(*critic_t(s2b, a2))
            q1, q2 = critic(s, ac)
            c_loss = nn.functional.mse_loss(q1, y) + nn.functional.mse_loss(q2, y)
            c_opt.zero_grad(); c_loss.backward(); c_opt.step()
            if upd % 2 == 0 and (step - step0) >= a.start + a.critic_warmup:  # actor frozen while the critic is still random
                pi = actor(s)
                q = critic(s, pi)[0]
                lam = a.alpha / q.abs().mean().detach().clamp(min=1.0)  # floor: with Q~0 the ratio amplified critic noise and saturated the actor
                dj = torch.randint(0, len(Sd), (a.batch,), device=DEV)
                bc = nn.functional.mse_loss(actor(Sd[dj]), Ad[dj])
                with torch.no_grad():
                    a0 = actor0(s)
                # demo BC only constrains demo states; the anchor keeps the actor near the BC prior on the states it actually visits
                loss = -lam * q.mean() + beta * bc + a.anchor * nn.functional.mse_loss(pi, a0)
                a_opt.zero_grad(); loss.backward(); a_opt.step()
                stats.update(q=float(q.mean()), bc=float(bc))
                with torch.no_grad():
                    for net, tgt in ((actor, actor_t), (critic, critic_t)):
                        for p, pt in zip(net.parameters(), tgt.parameters()):
                            pt.mul_(1 - a.tau).add_(p, alpha=a.tau)
        if step - last_log >= 20000:
            last_log = step
            e = eps[-32:]
            m = lambda k: np.mean([x[k] for x in e]) if e else float("nan")
            print(f"t={step} elapsed={time.time()-t0:.0f}s ep_rew={m('ret'):.1f} grasp={m('grasp'):.2f} success={m('success'):.2f} "
                  f"max_rot={m('max_rot'):.1f} q={stats['q']:.1f} bc={stats['bc']:.3f} beta={beta:.2f}", flush=True)
        if step % 100000 < n:
            torch.save(pack(actor, am, as_, om, os_, critic, critic_t, step), os.path.join(a.out, "ckpt.pt"))
    torch.save(pack(actor, am, as_, om, os_, critic, critic_t, step), os.path.join(a.out, "final.pt"))
    print("done", flush=True)


def evaluate(a):
    ck = torch.load(a.ckpt, map_location="cpu", weights_only=True)
    om, os_ = ck["om"].numpy(), ck["os"].numpy()
    actor = Actor(ck["am"], ck["as_"], in_dim=len(ck["om"])).to(DEV)
    actor.load_state_dict(ck["actor"])
    for stage in range(4):
        env = FlatEnv([float(i == stage) for i in range(4)], a.horizon)
        rows = []
        for _ in range(a.episodes):
            o, _ = env.reset()
            while True:
                with torch.no_grad():
                    act = actor(torch.tensor(norm(o, om, os_), device=DEV)[None])[0].cpu().numpy()
                o, r, _, trunc, info = env.step(act)
                if trunc:
                    ep = info["ep"]; rows.append([ep["ret"], ep["grasp"], ep["success"], ep["max_slide"], ep["max_rot"]])
                    break
        m = np.mean(rows, 0)
        print(f"stage {stage}: reward={m[0]:.0f} grasp_frac={m[1]:.2f} success_frac={m[2]:.2f} max_slide={m[3]:.4f} max_rot={m[4]:.2f}", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["train", "eval"])
    p.add_argument("--out", default=os.path.expanduser("~/runs/bcrl"))
    p.add_argument("--ckpt", default=None)
    p.add_argument("--steps", type=int, default=1_000_000)
    p.add_argument("--envs", type=int, default=16)
    p.add_argument("--horizon", type=int, default=2000)
    p.add_argument("--init-probs", type=float, nargs=4, default=[0.4, 0.3, 0.15, 0.15])
    p.add_argument("--noise", type=float, default=0.1)
    p.add_argument("--gamma", type=float, default=0.99)
    p.add_argument("--tau", type=float, default=0.005)
    p.add_argument("--actor-lr", type=float, default=1e-4)
    p.add_argument("--critic-lr", type=float, default=3e-4)
    p.add_argument("--batch", type=int, default=512)
    p.add_argument("--buffer", type=int, default=500_000)
    p.add_argument("--start", type=int, default=10_000)
    p.add_argument("--critic-warmup", type=int, default=20_000, help="env steps of critic-only updates after --start")
    p.add_argument("--utd", type=float, default=1.0, help="gradient updates per env transition")
    p.add_argument("--alpha", type=float, default=2.5, help="TD3+BC weight of the Q term")
    p.add_argument("--bc-final", type=float, default=0.2, help="final weight of the BC loss")
    p.add_argument("--bc-anneal", type=int, default=1_000_000, help="env steps to anneal the BC weight")
    p.add_argument("--reward-scale", type=float, default=0.1)
    p.add_argument("--anchor", type=float, default=1.0, help="weight of MSE to the frozen BC actor on replay states")
    p.add_argument("--episodes", type=int, default=5)
    p.add_argument("--demos", default=None, help="HDF5 with the demos for the BC loss (default: DEMOS)")
    p.add_argument("--init", default=None, help="BC/DAgger checkpoint (pack format) to start from instead of BC_WEIGHTS; also anchors the actor")
    p.add_argument("--resume", default=None, help="checkpoint to continue from; --steps is then the TOTAL step count")
    p.add_argument("--resume-step", type=int, default=0, help="step count to continue from when the checkpoint has none (actor-only ckpt)")
    args = p.parse_args()
    train(args) if args.mode == "train" else evaluate(args)
