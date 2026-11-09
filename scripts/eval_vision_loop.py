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
SIZES = [4, 5, 6, 8]  # class id -> metric size (mm) of the size-class model


GEO_EDGES = [3.23, 4.28, 5.64]  # refit on 76 episodes of YOLO-mask detections (per-size medians 2.65/3.57/4.63/6.47 mm; the YOLO mask under-reads vs the sim mask, 4.21/4.71/5.83/7.81, mostly occlusion by the gripper)


def size_from_metric(x):
    return SIZES[int(np.searchsorted(GEO_EDGES, x))]


def turns_for_size(d, removal=0.030, lift=0.08):
    """Turns the expert needs for size d: (release slide + lift) / pitch, pitch from the ISO coarse table (sim: 0.012 m/turn at 0.8 mm)."""
    pitch = 0.012 * float(np.interp(d, [4, 5, 6, 8], [0.7, 0.8, 1.0, 1.25])) / 0.8
    return (removal * d / 5 + lift * d / 5) / pitch
# gate for outlier estimates: the bolt sits on the table inside the randomisation box (x 0.079-0.188, y 0.04-0.158, z 0.85, measured over
# 60 resets, +/-5 cm margin) and moves at most ~12 mm (z) between two queries
_R = float(os.environ.get("BOLT_XY_RANGE", "0.06")) + 0.05  # follows the randomisation range (nominal bolt xy = 0.1335, 0.099)
LO, HI, JUMP = np.array([0.1335 - _R, 0.099 - _R, 0.83]), np.array([0.1335 + _R, 0.099 + _R, 0.88 + float(os.environ.get("LIFT_SLIDE", "0"))]), float(os.environ.get("JUMP", "0.03"))


def to_world(u, v, depth, K, w2p):
    K4 = np.eye(4); K4[:3, :3] = K
    E = np.linalg.inv(K4) @ w2p
    return (np.linalg.inv(E) @ np.append(np.linalg.inv(K) @ np.array([u, v, 1.0]) * depth, 1.0))[:3]


class Vision:
    def __init__(self, weights, conf):
        py = os.path.expanduser("~/envs/yolo/bin/python")
        self.p = subprocess.Popen([py, os.path.join(os.path.dirname(__file__), "yolo_server.py"), weights, str(conf)],
                                  stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=open(os.path.expanduser(f"~/runs/yolo_server_{os.getpid()}.err"), "w"))

    def _len(self):
        h = self.p.stdout.read(8)
        n = struct.unpack("<Q", h)[0] if len(h) == 8 else -1
        if not 0 < n < 50_000_000:  # desynchronised stream or a dead server: fail with the server's own error, not a MemoryError
            raise RuntimeError(f"YOLO server protocol error (len {n}); see ~/runs/yolo_server_<pid>.err")
        return n

    def mask(self, rgb):
        b = io.BytesIO(); np.save(b, rgb); b = b.getvalue()
        self.p.stdin.write(struct.pack("<Q", len(b)) + b); self.p.stdin.flush()
        n = self._len()
        m = np.load(io.BytesIO(self.p.stdout.read(n)))
        n = self._len()
        self.conf = float(np.load(io.BytesIO(self.p.stdout.read(n)))[0])  # confidence of that detection
        n = self._len()
        self.cls = int(np.load(io.BytesIO(self.p.stdout.read(n)))[0])  # class id of that detection (bolt size for the size-class model)
        return m

    def estimate(self, sim):
        rgb, depth = sim.render(camera_name=CAM, height=H, width=W, depth=True)
        rgb, depth = np.ascontiguousarray(rgb[::-1]), CU.get_real_depth_map(sim, np.clip(np.nan_to_num(depth[::-1], nan=1.0), 0.0, 1.0))  # the buffer occasionally leaves [0,1] and robosuite asserts
        m = self.mask(rgb).astype(bool)
        if m.sum() < 4:
            return None
        ys, xs = np.nonzero(m)
        self.last_cls = self.cls
        K = CU.get_camera_intrinsic_matrix(sim, CAM, H, W); w2p = CU.get_camera_transform_matrix(sim, CAM, H, W)
        z = float(np.median(np.squeeze(depth)[m]))
        self.metric = float(np.sqrt(m.sum()) * z / K[0, 0] * 1000)  # sqrt(mask area) x depth / focal = physical size in mm, independent of zoom
        return to_world(xs.mean(), ys.mean(), z, K, w2p)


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
    p.add_argument("--dump", default=None, help="json file: one row per detection (episode, true size, step, eef-bolt distance, metric, class, conf) to fit the size estimator offline")
    p.add_argument("--size-model", action="store_true", help="the YOLO weights are the 4-class size model: vote the bolt size per episode")
    p.add_argument("--first-success", action="store_true", help="end the episode at the first success (the learner has no stop signal)")
    a = p.parse_args()
    ck = torch.load(os.path.expanduser(a.ckpt), map_location="cpu", weights_only=True)
    om, os_ = ck["om"].numpy(), ck["os"].numpy()
    net = T.Actor(ck["am"], ck["as_"], in_dim=len(ck["om"])); net.load_state_dict(ck["actor"]); net.eval()
    vis = Vision(a.weights, a.conf)
    for stage in a.stages:
        fe = T.FlatEnv([float(i == stage) for i in range(4)], a.horizon, offscreen=True)
        res, errs, det, rejected, size_log, geo_log = [], [], [], 0, [], []
        dump = []
        for ep in range(a.episodes):
            o, _ = fe.reset()
            d = float(getattr(fe.env, "bolt_d", 5)); rej0 = rejected
            est, t, votes, gm = None, 0, [], []
            while True:
                if t % a.every == 0:
                    sim = fe.env.sim  # hard_reset rebuilds the sim on every reset: never cache it
                    e = vis.estimate(sim)
                    det.append(e is not None)
                    if e is not None and vis.last_cls >= 0 and a.size_model:
                        votes.append(vis.last_cls)
                    if e is not None and a.dump:
                        dump.append(dict(ep=ep, d=d, t=t, dist=float(np.linalg.norm(o[35:38] - o[57:60])), metric=vis.metric, cls=vis.last_cls, conf=vis.conf))
                    if e is not None:  # all detections: restricting to the first 8 was worse (leave-one-out 51% vs 63%)
                        gm.append(vis.metric)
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
                if a.first_success and fe.env._check_success():
                    res.append((1.0, fe.max_rot, d)); break
                if trunc:
                    res.append((info["ep"]["success"], info["ep"]["max_rot"], d))
                    break
            if a.dump:
                import json
                json.dump(dump, open(os.path.expanduser(a.dump), "w"))
            if gm:
                gp = size_from_metric(float(np.median(gm)))
                geo_log.append((d, gp))
                print(f"   geometry: true M{d:.0f} pred M{gp} (metric {np.median(gm):.2f} mm)", flush=True)
            if a.size_model and votes:
                pred = SIZES[int(np.bincount(votes, minlength=4).argmax())]
                size_log.append((d, pred))
                print(f"   size vote: true M{d:.0f} pred M{pred} (votes {len(votes)}) turns true {turns_for_size(d):.1f} pred {turns_for_size(pred):.1f}", flush=True)
            print(f"stage {stage} ep {ep}: M{d:.0f} success {res[-1][0]} rot {res[-1][1]:.2f} steps {t} gate-rejected {rejected - rej0} | det {np.mean(det):.2f} err med {np.median(errs) if errs else float('nan'):.1f} mm", flush=True)
        if a.dump:
            import json
            json.dump(dump, open(os.path.expanduser(a.dump), "w"))
        if geo_log:
            print(f"  geometry size accuracy {np.mean([t == p_ for t, p_ in geo_log]):.2f} (n={len(geo_log)}), mean |turns error| {np.mean([abs(turns_for_size(t) - turns_for_size(p_)) for t, p_ in geo_log]):.2f}", flush=True)
        if size_log:
            print(f"  size accuracy {np.mean([t == p_ for t, p_ in size_log]):.2f} (n={len(size_log)}), mean |turns error| {np.mean([abs(turns_for_size(t) - turns_for_size(p_)) for t, p_ in size_log]):.2f}", flush=True)
        for dd in sorted({r[2] for r in res}):
            print(f"  M{dd:.0f}: success {np.mean([r[0] for r in res if r[2] == dd]):.2f} (n={sum(r[2] == dd for r in res)})", flush=True)
        print(f"STAGE {stage}: success {np.mean([r[0] for r in res]):.2f} (n={len(res)}) mean_max_rot {np.mean([r[1] for r in res]):.2f} "
              f"detection {np.mean(det):.2f} rejected {rejected} est err median {np.median(errs):.1f} mm p90 {np.percentile(errs, 90):.1f} mm", flush=True)
    vis.p.stdin.close()


if __name__ == "__main__":
    main()
