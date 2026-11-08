"""Closed loop with vision: the policy's bolt position comes from YOLO-seg + depth on the agentview render, not from the simulator.
Every --every steps the frame is rendered, the best Bolt mask gives centroid + median depth -> world point, minus the bolt-top offset
(YOLO sees the top of the head, the observation is the body origin, +15.5 mm measured). No detection -> keeps the last estimate.
The bolt orientation in the observation (60:64) is still the simulator's (YOLO-seg gives no yaw).

  python scripts/eval_vision_loop.py --ckpt ~/runs/dagger3/final.pt --stages 0 --episodes 15
"""
import argparse
import io
import os
import struct
import subprocess
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
import torch
import train_bc_rl as T
import robosuite.utils.camera_utils as CU

CAM, H, W = "agentview", 480, 640
# gate for outlier estimates: the bolt sits on the table inside the randomisation box (x 0.079-0.188, y 0.04-0.158, z 0.85, measured over
# 60 resets, +/-5 cm margin) and moves at most ~12 mm (z) between two queries
_R = float(os.environ.get("BOLT_XY_RANGE", "0.06")) + 0.05  # follows the randomisation range (nominal bolt xy = 0.1335, 0.099)
LO, HI, JUMP = np.array([0.1335 - _R, 0.099 - _R, 0.83]), np.array([0.1335 + _R, 0.099 + _R, 0.88]), 0.03


def to_world(u, v, depth, K, w2p):
    K4 = np.eye(4); K4[:3, :3] = K
    E = np.linalg.inv(K4) @ w2p
    return (np.linalg.inv(E) @ np.append(np.linalg.inv(K) @ np.array([u, v, 1.0]) * depth, 1.0))[:3]


class Vision:
    def __init__(self, weights, conf):
        py = os.path.expanduser("~/envs/yolo/bin/python")
        self.p = subprocess.Popen([py, os.path.join(os.path.dirname(__file__), "yolo_server.py"), weights, str(conf)],
                                  stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)

    def mask(self, rgb):
        b = io.BytesIO(); np.save(b, rgb); b = b.getvalue()
        self.p.stdin.write(struct.pack("<Q", len(b)) + b); self.p.stdin.flush()
        n = struct.unpack("<Q", self.p.stdout.read(8))[0]
        return np.load(io.BytesIO(self.p.stdout.read(n)))

    def estimate(self, sim):
        rgb, depth = sim.render(camera_name=CAM, height=H, width=W, depth=True)
        rgb, depth = np.ascontiguousarray(rgb[::-1]), CU.get_real_depth_map(sim, np.clip(np.nan_to_num(depth[::-1], nan=1.0), 0.0, 1.0))  # the buffer occasionally leaves [0,1] and robosuite asserts
        m = self.mask(rgb).astype(bool)
        if m.sum() < 4:
            return None
        ys, xs = np.nonzero(m)
        K = CU.get_camera_intrinsic_matrix(sim, CAM, H, W); w2p = CU.get_camera_transform_matrix(sim, CAM, H, W)
        return to_world(xs.mean(), ys.mean(), float(np.median(np.squeeze(depth)[m])), K, w2p)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True)
    p.add_argument("--weights", default=os.path.expanduser("~/runs/yolo_sim/ft/weights/best.pt"))
    p.add_argument("--conf", type=float, default=0.25)
    p.add_argument("--stages", type=int, nargs="+", default=[0])
    p.add_argument("--episodes", type=int, default=15)
    p.add_argument("--every", type=int, default=10)
    p.add_argument("--horizon", type=int, default=2000)
    p.add_argument("--no-gate", dest="gate", action="store_false", help="accept every YOLO estimate")
    p.add_argument("--z-offset", type=float, default=0.0155)
    a = p.parse_args()
    ck = torch.load(os.path.expanduser(a.ckpt), map_location="cpu", weights_only=True)
    om, os_ = ck["om"].numpy(), ck["os"].numpy()
    net = T.Actor(ck["am"], ck["as_"]); net.load_state_dict(ck["actor"]); net.eval()
    vis = Vision(a.weights, a.conf)
    for stage in a.stages:
        fe = T.FlatEnv([float(i == stage) for i in range(4)], a.horizon, offscreen=True)
        res, errs, det, rejected = [], [], [], 0
        for ep in range(a.episodes):
            o, _ = fe.reset()
            est, t = None, 0
            while True:
                if t % a.every == 0:
                    sim = fe.env.sim  # hard_reset rebuilds the sim on every reset: never cache it
                    e = vis.estimate(sim)
                    det.append(e is not None)
                    if e is not None and a.gate:
                        c = e - np.array([0, 0, a.z_offset])
                        ok = np.all(c > LO) and np.all(c < HI) and (est is None or np.linalg.norm(c - est) < JUMP)
                        rejected += not ok
                        e = e if ok else None
                    if e is not None:
                        est = e - np.array([0, 0, a.z_offset])
                        errs.append(np.linalg.norm(est - o[57:60]) * 1000)
                oi = o.copy()
                if est is not None:
                    oi[57:60] = est
                with torch.no_grad():
                    act = net(torch.tensor(T.norm(oi, om, os_))[None])[0].numpy()
                o, _, _, trunc, info = fe.step(act); t += 1
                if trunc:
                    res.append((info["ep"]["success"], info["ep"]["max_rot"]))
                    break
            print(f"stage {stage} ep {ep}: success {res[-1][0]} rot {res[-1][1]:.2f} | det {np.mean(det):.2f} err med {np.median(errs) if errs else float('nan'):.1f} mm", flush=True)
        print(f"STAGE {stage}: success {np.mean([r[0] for r in res]):.2f} (n={len(res)}) mean_max_rot {np.mean([r[1] for r in res]):.2f} "
              f"detection {np.mean(det):.2f} rejected {rejected} est err median {np.median(errs):.1f} mm p90 {np.percentile(errs, 90):.1f} mm", flush=True)
    vis.p.stdin.close()


if __name__ == "__main__":
    main()
