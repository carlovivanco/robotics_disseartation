"""Sanity check of the multi-size bolt env: per size, mesh/hole scale, pitch, and that the expert unscrews it.
  BOLT_SIZES=4,5,6,8 REMOVE_SLIDE=0.030 MUJOCO_GL_WANTED=egl python scripts/check_bolt_sizes.py [--steps 1500] [--render out.png]"""
import argparse, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
import train_bc_rl as T
from ratchet_expert import expert_action

ap = argparse.ArgumentParser(); ap.add_argument("--steps", type=int, default=1500); ap.add_argument("--episodes", type=int, default=8)
ap.add_argument("--render", default=None); a = ap.parse_args()
fe = T.FlatEnv([1.0, 0, 0, 0], a.steps + 10, offscreen=a.render is not None)
res = {}
for ep in range(a.episodes):
    o, _ = fe.reset(); env = fe.env
    m = env.sim.model._model
    d = env.bolt_d
    if a.render and ep < 4:
        import cv2; cv2.imwrite(a.render.replace(".png", f"_{int(d)}mm_{ep}.png"), cv2.cvtColor(np.ascontiguousarray(env.sim.render(camera_name="robot0_eye_in_hand", height=480, width=640)[::-1]), cv2.COLOR_RGB2BGR))
    ok = False
    for t in range(a.steps):
        o, r, term, trunc, info = fe.step(expert_action(fe, o))
        if env._check_success(): ok = True; break
    slide, prog = fe._joints()
    print(f"M{d:g}: scale {env.size_scale:.2f} pitch {env.pitch*1000:.2f} mm/turn removal {env.removal_slide*1000:.1f} mm -> {'SUCCESS' if ok else 'fail'} t={t} slide {slide*1000:.1f} mm turns {prog/(2*np.pi):.2f}", flush=True)
    res.setdefault(d, []).append(ok)
print({f"M{k:g}": f"{sum(v)}/{len(v)}" for k, v in sorted(res.items())})
