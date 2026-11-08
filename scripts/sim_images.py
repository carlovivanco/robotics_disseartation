"""Render RGB + depth images of the bolt scene with the bolt in different places, with ground-truth labels, to test the YOLO model
in Vision_M/ against the simulator (labels: handle/bolt world position, bolt yaw, their pixel projections, camera intrinsics).

  MUJOCO_GL_WANTED=egl python scripts/sim_images.py --episodes 40 --out ~/runs/sim_images
Per episode two views of the scene: 'start' (arm at home) and 'hover' (gripper 7 cm above the handle, as the expert approaches);
cameras: agentview, birdview, robot0_eye_in_hand. Output: <out>/<ep>_<view>_<cam>.png, depth .npy (metres, float16), labels.json.
"""
import argparse
import json
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
import train_bc_rl as T
import robosuite.utils.camera_utils as CU
import robosuite.utils.transform_utils as TU
from ratchet_expert import expert_action, HOVER

CAMS = ("agentview", "birdview", "robot0_eye_in_hand")


def capture(fe, ep, view, out, H, W, labels):
    env, sim = fe.env, fe.env.sim
    sid = sim.model.site_name2id(env.nuts[0].important_sites["handle"])
    handle = sim.data.site_xpos[sid].copy()
    bolt = sim.data.body_xpos[env.obj_body_id[env.nuts[0].name]].copy()
    yaw = float(np.arctan2(*TU.quat2mat(TU.convert_quat(sim.data.body_xquat[env.obj_body_id[env.nuts[0].name]], to="xyzw"))[:2, 0][::-1]))
    for cam in CAMS:
        rgb, depth = sim.render(camera_name=cam, height=H, width=W, depth=True)
        rgb, depth = rgb[::-1], CU.get_real_depth_map(sim, depth[::-1])
        K = CU.get_camera_intrinsic_matrix(sim, cam, H, W)
        w2c = CU.get_camera_transform_matrix(sim, cam, H, W)
        px = lambda p: [float(v) for v in CU.project_points_from_world_to_camera(p[None], w2c, H, W)[0][::-1]]  # (x, y) pixel
        name = f"{ep:03d}_{view}_{cam}"
        cv2.imwrite(os.path.join(out, name + ".png"), cv2.cvtColor(np.ascontiguousarray(rgb), cv2.COLOR_RGB2BGR))
        np.save(os.path.join(out, name + "_depth.npy"), np.squeeze(depth).astype(np.float16))
        labels.append(dict(name=name, ep=ep, view=view, cam=cam, handle=handle.tolist(), bolt=bolt.tolist(), yaw=yaw,
                           handle_px=px(handle), bolt_px=px(bolt), K=K.tolist(), world_to_pixel=w2c.tolist(),
                           bolt_offset=[float(v) for v in env.bolt_offset]))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--episodes", type=int, default=40)
    p.add_argument("--out", default=os.path.expanduser("~/runs/sim_images"))
    p.add_argument("--height", type=int, default=480)
    p.add_argument("--width", type=int, default=640)
    a = p.parse_args()
    out = os.path.expanduser(a.out)
    os.makedirs(out, exist_ok=True)
    labels = []
    fe = T.FlatEnv([1.0, 0, 0, 0], 600, offscreen=True)
    for ep in range(a.episodes):
        o, _ = fe.reset()
        capture(fe, ep, "start", out, a.height, a.width, labels)
        for _ in range(250):  # fly to the hover pose with the expert's approach
            o, *_ = fe.step(expert_action(fe, o))
            sid = fe.env.sim.model.site_name2id(fe.env.nuts[0].important_sites["handle"])
            err = fe.env.sim.data.site_xpos[sid] - o[35:38]
            if np.linalg.norm(err[:2]) < 0.012 and abs(err[2] + HOVER) < 0.02:
                break
        capture(fe, ep, "hover", out, a.height, a.width, labels)
        print(f"episode {ep}: bolt offset {np.round(fe.env.bolt_offset, 3)}", flush=True)
    json.dump(labels, open(os.path.join(out, "labels.json"), "w"))
    print(f"saved {len(labels)} images to {out}")


if __name__ == "__main__":
    main()
