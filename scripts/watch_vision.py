"""Watch the policy in an interactive MuJoCo viewer (orbit / zoom / pan with the mouse) next to the camera feed the vision pipeline sees:
the YOLO detection of the bolt, its 4x zoom, the wrist camera, and the estimate-vs-true position. By default the policy gets the YOLO position
(closed loop, as in eval_vision_loop); --oracle gives it the simulator's.

  REMOVE_SLIDE=0.030 LIFT_SLIDE=0.08 BOLT_XY_RANGE=0.10 python scripts/watch_vision.py --ckpt ~/runs/dagger8/final.pt --stage 0
Why not env.render(): robosuite destroys and re-creates its viewer on every reset (hard_reset) and pins it to a fixed camera, so it looked like
a looping video and could not be moved. Here a passive viewer is opened per episode with a free camera, and the camera pose is carried over.
Keys: close the viewer window to stop; in the feed window press q to quit.
"""
import argparse
import os
import sys
import time

import cv2
import mujoco
import mujoco.viewer
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(__file__))
import train_bc_rl as T
import robosuite.utils.camera_utils as CU
from eval_vision_loop import Vision, to_world, LO, HI, JUMP, CAM, H, W

p = argparse.ArgumentParser()
p.add_argument("--ckpt", required=True)
p.add_argument("--weights", default=os.path.expanduser("~/runs/yolo_sim/ft/weights/best.pt"))
p.add_argument("--stage", type=int, default=0, choices=[0, 1, 2, 3])
p.add_argument("--episodes", type=int, default=3)
p.add_argument("--horizon", type=int, default=5000)
p.add_argument("--every", type=int, default=3, help="steps between feed refreshes / YOLO calls")
p.add_argument("--fps", type=int, default=20, help="real-time pace (steps per second)")
p.add_argument("--z-offset", type=float, default=0.0155)
p.add_argument("--dump", default=None, help="save the feed panel to this png every 100 steps (testing without looking)")
p.add_argument("--oracle", action="store_true", help="policy gets the simulator's bolt position instead of YOLO's")
a = p.parse_args()

ck = torch.load(os.path.expanduser(a.ckpt), map_location="cpu", weights_only=True)
om, os_ = ck["om"].numpy(), ck["os"].numpy()
net = T.Actor(ck["am"], ck["as_"], in_dim=len(ck["om"])); net.load_state_dict(ck["actor"]); net.eval()
vis = Vision(a.weights, 0.25)
fe = T.FlatEnv([float(i == a.stage) for i in range(4)], a.horizon, offscreen=True)


def put(img, text, y, color=(255, 255, 255)):
    cv2.putText(img, text, (8, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(img, text, (8, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)


def detect(sim):
    rgb, depth = sim.render(camera_name=CAM, height=H, width=W, depth=True)
    rgb, depth = np.ascontiguousarray(rgb[::-1]), CU.get_real_depth_map(sim, np.clip(np.nan_to_num(depth[::-1], nan=1.0), 0.0, 1.0))
    m = vis.mask(rgb).astype(bool)
    if m.sum() < 4:
        return rgb, m, None, 0.0, None
    ys, xs = np.nonzero(m)
    K = CU.get_camera_intrinsic_matrix(sim, CAM, H, W); w2p = CU.get_camera_transform_matrix(sim, CAM, H, W)
    return rgb, m, (xs.mean(), ys.mean()), vis.conf, to_world(xs.mean(), ys.mean(), float(np.median(np.squeeze(depth)[m])), K, w2p)


def panel(sim, rgb, m, cxy, conf, status, est_ok, true_px):
    """Returns (feed, detail). feed is drawn like TeamProject's 'Camera Feed' (vision_sim/vision_server/main.py): blue box, green centre dot,
    'class (conf)' above, 'WxH' below; detail: 4x zoom, wrist camera and the numbers."""
    left = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR).copy()
    if m.any() and cxy is not None:
        ys, xs = np.nonzero(m)
        x1, y1, x2, y2 = int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())
        cv2.rectangle(left, (x1, y1), (x2, y2), (255, 0, 0), 2)
        cv2.circle(left, (int(cxy[0]), int(cxy[1])), 2, (0, 255, 0), -1)
        cv2.putText(left, f"Bolt ({conf:.2f})", (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 2)
        cv2.putText(left, f"{x2 - x1 + 1}x{y2 - y1 + 1}", (x1, y2 + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 2)
        if not est_ok:
            cv2.putText(left, "rejected by the gate", (x1, y1 - 30), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)
    cx, cy = (int(cxy[0]), int(cxy[1])) if cxy is not None else (int(true_px[0]), int(true_px[1]))
    x0, y0 = int(np.clip(cx - 40, 0, W - 80)), int(np.clip(cy - 30, 0, H - 60))
    zoom = cv2.resize(left[y0:y0 + 60, x0:x0 + 80], (320, 240), interpolation=cv2.INTER_NEAREST)
    wrist = cv2.cvtColor(np.ascontiguousarray(sim.render(camera_name="robot0_eye_in_hand", height=240, width=320)[::-1]), cv2.COLOR_RGB2BGR)
    put(zoom, "4x zoom" if cxy is not None else "no detection: true position", 20)
    put(wrist, "wrist camera", 20)
    info = np.zeros((130, 320, 3), np.uint8)
    for k, s_ in enumerate(status):
        put(info, s_, 20 + 22 * k)
    return left, np.vstack([zoom, wrist, info])


cam_state = None
for ep in range(a.episodes):
    o, _ = fe.reset()
    sim = fe.env.sim  # new model on every reset
    v = mujoco.viewer.launch_passive(sim.model._model, sim.data._data, show_left_ui=False, show_right_ui=False)
    v.cam.lookat[:] = o[57:60]
    v.cam.distance, v.cam.azimuth, v.cam.elevation = (0.8, 140, -25) if cam_state is None else cam_state[:3]
    if cam_state is not None:
        v.cam.lookat[:] = cam_state[3]
    est, ok, last_err, t, t0, quit_ = None, False, float("nan"), 0, time.time(), False
    rgb = m = cxy = None
    while True:
        if t % a.every == 0:
            rgb, m, cxy, conf, e = detect(sim)
            ok = False
            if e is not None:
                c = e - np.array([0, 0, a.z_offset])
                ok = bool(np.all(c > LO) and np.all(c < HI) and (est is None or np.linalg.norm(c - est) < JUMP))
                if ok:
                    est = c
                    last_err = np.linalg.norm(c - o[57:60]) * 1000
            slide, prog = fe._joints()
            w2p = CU.get_camera_transform_matrix(sim, CAM, H, W)
            true_px = CU.project_points_from_world_to_camera(o[57:60][None].astype(np.float64), w2p, H, W)[0][::-1]
            status = [f"episode {ep + 1}/{a.episodes}  step {t}",
                      f"unscrew {prog:.1f}/16.1 rad  slide {slide * 1000:.1f} mm",
                      "policy input: " + ("SIMULATOR pos" if a.oracle else "YOLO pos") + ("" if est is None else f" {np.round(est, 3)}"),
                      f"detection: {'OK' if ok else ('rejected' if cxy is not None else 'none')}  err {last_err:.1f} mm"]
            feed, detail = panel(sim, rgb, m, cxy, conf, status, ok, true_px)
            cv2.imshow("Camera Feed", feed)
            cv2.imshow("Detail", detail)
            if a.dump and t % 100 == 0:
                cv2.imwrite(a.dump, feed); cv2.imwrite(a.dump.replace('.png', '_detail.png'), detail)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                quit_ = True
        oi = o.copy()
        if est is not None and not a.oracle:
            oi[57:60] = est
        with torch.no_grad():
            act = net(torch.tensor(T.norm(oi, om, os_))[None])[0].numpy()
        o, _, _, trunc, _ = fe.step(act); t += 1
        v.sync()
        time.sleep(max(0.0, 1 / a.fps - (time.time() - t0))); t0 = time.time()
        if quit_ or not v.is_running() or fe.env._check_success() or trunc:
            break
    slide, prog = fe._joints()
    print(f"episode {ep}: {'SUCCESS' if fe.env._check_success() else 'stopped'} in {t} steps, unscrew {prog:.2f} rad, slide {slide * 1000:.1f} mm", flush=True)
    if not v.is_running() or quit_:
        break
    for _ in range(40):  # hold the final scene for ~2 s so the removed bolt can be looked at
        v.sync(); time.sleep(0.05)
    cam_state = (v.cam.distance, v.cam.azimuth, v.cam.elevation, v.cam.lookat.copy())
    v.close()
cv2.destroyAllWindows()
vis.p.stdin.close()
