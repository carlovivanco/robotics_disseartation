"""Sim dataset for fine-tuning the Vision_M YOLO-seg model: the bolt (class 0 'Bolt') labelled from the simulator's own segmentation render.

  MUJOCO_GL_WANTED=egl BOLT_XY_RANGE=0.08 python scripts/gen_yolo_sim.py --episodes 150 --out ~/runs/yolo_sim
Each episode follows the scripted expert (approach, grasp, first turns); every ~25 steps both cameras (agentview with random zoom,
wrist) are rendered. Output: <out>/{images,labels}/{train,val}/*, data.yaml (split by episode so val is unseen bolt positions).
"""
import argparse
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
import train_bc_rl as T
import robosuite.utils.transform_utils as TU
from ratchet_expert import expert_action

CAMS = ("agentview", "robot0_eye_in_hand")
MIN_PX = 12


def polygon(mask):
    cs, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    c = max(cs, key=cv2.contourArea)
    if len(c) > 3:
        c = cv2.approxPolyDP(c, 0.5, True)
    return c[:, 0, :] if len(c) >= 3 else None


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--episodes", type=int, default=150)
    p.add_argument("--out", default=os.path.expanduser("~/runs/yolo_sim"))
    p.add_argument("--every", type=int, default=25)
    p.add_argument("--steps", type=int, default=500)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--size-classes", action="store_true", help="label class = bolt size (M4,M5,M6,M8 -> 0..3) instead of a single Bolt class")
    p.add_argument("--tag", default="", help="file-name prefix, so several generators (one per BOLT_SIZES value) can share one --out")
    a = p.parse_args()
    out = os.path.expanduser(a.out)
    for s in ("train", "val"):
        for d in ("images", "labels"):
            os.makedirs(f"{out}/{d}/{s}", exist_ok=True)
    np.random.seed(a.seed); rng = np.random.default_rng(a.seed)
    H, W = 480, 640
    fe = T.FlatEnv([1.0, 0, 0, 0], a.steps + 10, offscreen=True)
    n = {"train": 0, "val": 0}
    for ep in range(a.episodes):
        split = "val" if ep % 7 == 6 else "train"
        o, _ = fe.reset()
        env, sim = fe.env, fe.env.sim
        cls = [4, 5, 6, 8].index(int(round(env.bolt_d))) if a.size_classes else 0
        m = sim.model
        bid = env.obj_body_id[env.nuts[0].name]
        gids = [g for g in range(m.ngeom) if m.geom_bodyid[g] == bid and m.geom_group[g] == 1]  # visual geoms
        cid = {c: m.camera_name2id(c) for c in CAMS}
        base = {c: (float(m.cam_fovy[cid[c]]), m.cam_pos[cid[c]].copy(), m.cam_quat[cid[c]].copy()) for c in CAMS}
        for t in range(a.steps):
            if t % a.every == 0:
                for cam in CAMS:
                    if cam == "agentview":  # random closer viewpoint aimed near the bolt (the real camera mount is unknown)
                        pos = base[cam][1] + rng.uniform(-0.05, 0.05, 3)
                        z = pos - (sim.data.body_xpos[bid] + rng.uniform(-0.03, 0.03, 3)); z /= np.linalg.norm(z)
                        x = np.cross([0, 0, 1], z); x /= np.linalg.norm(x)
                        m.cam_pos[cid[cam]] = pos
                        m.cam_quat[cid[cam]] = TU.convert_quat(TU.mat2quat(np.stack([x, np.cross(z, x), z], 1)), to="wxyz")
                        m.cam_fovy[cid[cam]] = rng.uniform(15, 45)
                    rgb = np.ascontiguousarray(sim.render(camera_name=cam, height=H, width=W)[::-1])
                    seg = sim.render(camera_name=cam, height=H, width=W, segmentation=True)[::-1]  # (H,W,2): objtype, objid
                    mask = (seg[..., 0] == 5) & np.isin(seg[..., 1], gids)  # 5 = mjOBJ_GEOM
                    if mask.sum() < MIN_PX:
                        continue
                    ys, xs = np.nonzero(mask)
                    if xs.min() < 2 or ys.min() < 2 or xs.max() > W - 3 or ys.max() > H - 3:
                        continue  # truncated by the image border
                    poly = polygon(mask)
                    if poly is None:
                        continue
                    name = f"{a.tag}{ep:03d}_{t:04d}_{cam[:5]}"
                    cv2.imwrite(f"{out}/images/{split}/{name}.jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 95])
                    pts = " ".join(f"{x / W:.5f} {y / H:.5f}" for x, y in poly)
                    open(f"{out}/labels/{split}/{name}.txt", "w").write(f"{cls} {pts}\n")
                    n[split] += 1
                for cam in CAMS:
                    m.cam_fovy[cid[cam]], m.cam_pos[cid[cam]], m.cam_quat[cid[cam]] = base[cam]
            o, *_ = fe.step(expert_action(fe, o))
        print(f"episode {ep} {split}: {n}", flush=True)
    if a.size_classes:
        open(f"{out}/data.yaml", "w").write(f"path: {out}\ntrain: images/train\nval: images/val\nnc: 4\nnames: ['M4', 'M5', 'M6', 'M8']\n")
    else:
        open(f"{out}/data.yaml", "w").write(f"path: {out}\ntrain: images/train\nval: images/val\nnc: 3\nnames: ['Bolt', 'Nut', 'washer']\n")


if __name__ == "__main__":
    main()
