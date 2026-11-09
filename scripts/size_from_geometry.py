"""Bolt size from geometry instead of appearance: mask extent (px) x median depth / focal length = physical extent (m), which does not
depend on camera zoom or distance. Uses the simulator's own segmentation mask (the YOLO mask would replace it). Prints the metric per true size.

  BOLT_SIZES=4,5,6,8 MUJOCO_GL_WANTED=egl python scripts/size_from_geometry.py --episodes 40
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
import train_bc_rl as T
import robosuite.utils.camera_utils as CU

CAM, H, W = "agentview", 480, 640
p = argparse.ArgumentParser()
p.add_argument("--episodes", type=int, default=40)
a = p.parse_args()
fe = T.FlatEnv([1.0, 0, 0, 0], 100, offscreen=True)
rows = []
for ep in range(a.episodes):
    fe.reset()
    env, sim = fe.env, fe.env.sim
    m = sim.model
    bid = env.obj_body_id[env.nuts[0].name]
    gids = [g for g in range(m.ngeom) if m.geom_bodyid[g] == bid and m.geom_group[g] == 1]
    rgb, depth = sim.render(camera_name=CAM, height=H, width=W, depth=True)
    seg = sim.render(camera_name=CAM, height=H, width=W, segmentation=True)[::-1]
    depth = np.squeeze(CU.get_real_depth_map(sim, np.clip(np.nan_to_num(depth[::-1], nan=1.0), 0.0, 1.0)))
    mask = (seg[..., 0] == 5) & np.isin(seg[..., 1], gids)
    if mask.sum() < 12:
        continue
    ys, xs = np.nonzero(mask)
    fx = CU.get_camera_intrinsic_matrix(sim, CAM, H, W)[0, 0]
    z = float(np.median(depth[mask]))
    ext = max(xs.max() - xs.min() + 1, ys.max() - ys.min() + 1) * z / fx  # metres, longest side
    area = np.sqrt(mask.sum()) * z / fx
    rows.append((float(env.bolt_d), ext * 1000, area * 1000))
rows = np.array(rows)
print("size_mm n  extent_mm(mean+-std)  sqrt_area_mm(mean+-std)")
for d in sorted(set(rows[:, 0])):
    r = rows[rows[:, 0] == d]
    print(f"{d:7.0f} {len(r):3d}  {r[:,1].mean():6.2f} +- {r[:,1].std():4.2f}   {r[:,2].mean():6.2f} +- {r[:,2].std():4.2f}")
