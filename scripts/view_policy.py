"""Watch or record a trained policy (BC / DAgger / TD3+BC checkpoint in train_bc_rl's format).

  live window : python scripts/view_policy.py --ckpt ~/runs/dagger1/dagger_0.pt --stage 1
  mp4 (no GUI): python scripts/view_policy.py --ckpt ~/runs/dagger1/dagger_0.pt --stage 0 --video ~/runs/videos/dagger_s0.mp4
Stages: 0 free start, 1 grasped, 2 half unscrewed. --noise adds Gaussian exploration noise (0 = deterministic, as in eval).
"""
import argparse
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(__file__))
import train_bc_rl as T

p = argparse.ArgumentParser()
p.add_argument("--ckpt", required=True)
p.add_argument("--stage", type=int, default=1, choices=[0, 1, 2, 3])
p.add_argument("--episodes", type=int, default=3)
p.add_argument("--noise", type=float, default=0.0)
p.add_argument("--horizon", type=int, default=2000)
p.add_argument("--video", default=None, help="write an mp4 here instead of opening a window")
p.add_argument("--camera", default="agentview")
p.add_argument("--fps", type=int, default=20)
a = p.parse_args()

ck = torch.load(os.path.expanduser(a.ckpt), map_location="cpu", weights_only=True)
om, os_ = ck["om"].numpy(), ck["os"].numpy()
actor = T.Actor(ck["am"], ck["as_"], in_dim=len(ck["om"])).to(T.DEV)
actor.load_state_dict(ck["actor"]); actor.eval()
fe = T.FlatEnv([float(i == a.stage) for i in range(4)], a.horizon, render=a.video is None, offscreen=a.video is not None)
frames = []
for ep in range(a.episodes):
    o, _ = fe.reset()
    if a.video is None:
        fe.env.render()
    t0 = time.time()
    for t in range(a.horizon):
        with torch.no_grad():
            act = actor(torch.tensor(T.norm(o, om, os_), device=T.DEV)[None])[0].cpu().numpy()
        act = np.clip(act + np.random.randn(7) * a.noise, -1, 1).astype(np.float32)
        o, r, _, trunc, info = fe.step(act)
        if a.video is None:
            fe.env.render()
            time.sleep(max(0.0, 1 / a.fps - (time.time() - t0)))  # real-time pace
            t0 = time.time()
        elif t % 2 == 0:
            frames.append(fe.env.sim.render(camera_name=a.camera, height=480, width=640)[::-1])
        if fe.env._check_success() or trunc:
            break
    slide, prog = fe._joints()
    print(f"episode {ep}: {'SUCCESS' if fe.env._check_success() else 'fail'} in {t+1} steps, unscrew progress {prog:.2f} rad, slide {slide*1000:.1f} mm", flush=True)
if a.video:
    import imageio
    os.makedirs(os.path.dirname(os.path.expanduser(a.video)) or ".", exist_ok=True)
    imageio.mimsave(os.path.expanduser(a.video), frames, fps=a.fps // 2)
    print("saved", a.video)
