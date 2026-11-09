"""Record the trained BC/DAgger policy doing the whole task (approach, grasp, unscrew, lift) in MuJoCo; keeps the first
episode that succeeds.   BOLT_SIZES=5 python scripts/record_policy_video.py --ckpt ~/runs/dagger9/final.pt --out demo.mp4
"""
import argparse, os, sys
os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("BOLT_XY_RANGE", "0.10"); os.environ.setdefault("REMOVE_SLIDE", "0.030"); os.environ.setdefault("LIFT_SLIDE", "0.08")
sys.path.insert(0, os.path.dirname(__file__))
import imageio.v2 as imageio, numpy as np, torch
import train_bc_rl as T

p = argparse.ArgumentParser()
p.add_argument("--ckpt", required=True); p.add_argument("--out", required=True)
p.add_argument("--tries", type=int, default=8); p.add_argument("--horizon", type=int, default=5000)
p.add_argument("--camera", default="agentview"); p.add_argument("--every", type=int, default=2)
a = p.parse_args()
ck = torch.load(os.path.expanduser(a.ckpt), map_location="cpu", weights_only=True)
net = T.Actor(ck["am"], ck["as_"], in_dim=len(ck["om"])); net.load_state_dict(ck["actor"]); net.eval()
om, os_ = ck["om"].numpy(), ck["os"].numpy()
fe = T.FlatEnv([1.0, 0, 0, 0], a.horizon, offscreen=True)
for k in range(a.tries):
    o, _ = fe.reset(); frames = []; ok = False
    for t in range(a.horizon):
        with torch.no_grad():
            act = net(torch.tensor(T.norm(o, om, os_))[None])[0].numpy()
        o, _, _, trunc, _ = fe.step(act)
        if t % a.every == 0:
            frames.append(np.ascontiguousarray(fe.env.sim.render(camera_name=a.camera, height=720, width=1280)[::-1]))
        if fe.env._check_success():
            ok = True; frames += frames[-1:] * 20; break
        if trunc: break
    print(f"try {k}: success={ok} steps={t + 1} max_rot={fe.max_rot:.2f}", flush=True)
    if ok:
        imageio.mimsave(a.out, frames, fps=20 // a.every * 2, codec="libx264", quality=8)  # 2x real time
        print("saved", a.out, len(frames), "frames"); break
