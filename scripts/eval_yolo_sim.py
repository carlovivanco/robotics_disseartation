"""Run the Vision_M YOLO segmentation model on the simulator images from scripts/sim_images.py and compare with ground truth.
Run with the ultralytics venv:  ~/envs/yolo/bin/python scripts/eval_yolo_sim.py --images ~/runs/sim_images
Per image: detected? (class), confidence, mask centroid vs projected bolt/handle pixel, and the 3D point from centroid + depth vs truth."""
import argparse
import json
import os
from collections import defaultdict

import cv2
import numpy as np
from ultralytics import YOLO

p = argparse.ArgumentParser()
p.add_argument("--images", default=os.path.expanduser("~/runs/sim_images"))
p.add_argument("--weights", default=os.path.join(os.path.dirname(__file__), "..", "Vision_M/runs_seg/train/rainbowflow-seg13/weights/best.pt"))
p.add_argument("--conf", type=float, default=0.05, help="low on purpose: we want to see what it finds at all")
a = p.parse_args()
img_dir = os.path.expanduser(a.images)
labels = json.load(open(os.path.join(img_dir, "labels.json")))
model = YOLO(a.weights)
print("classes:", model.names)
os.makedirs(os.path.join(img_dir, "yolo"), exist_ok=True)


def to_world(u, v, depth, K, w2p):
    K = np.array(K); K4 = np.eye(4); K4[:3, :3] = K
    E = np.linalg.inv(K4) @ np.array(w2p)  # world -> camera
    cam = np.linalg.inv(K) @ np.array([u, v, 1.0]) * depth
    return (np.linalg.inv(E) @ np.append(cam, 1.0))[:3]


rows = defaultdict(list)
for L in labels:
    img = cv2.imread(os.path.join(img_dir, L["name"] + ".png"))
    depth = np.load(os.path.join(img_dir, L["name"] + "_depth.npy")).astype(np.float32)
    r = model(img, conf=a.conf, verbose=False)[0]
    key = (L["view"], L["cam"])
    rec = dict(found=False, any=len(r.boxes) if r.boxes is not None else 0)
    if r.masks is not None and len(r.boxes):
        cls = r.boxes.cls.cpu().numpy().astype(int); conf = r.boxes.conf.cpu().numpy()
        rec["classes"] = [model.names[c] for c in cls]
        order = np.argsort(-conf)
        for i in order:  # best detection of any class: the scene has a single bolt, whatever label it gets
            m = cv2.resize(r.masks.data[i].cpu().numpy(), (img.shape[1], img.shape[0])) > 0.5
            if m.sum() == 0:
                continue
            ys, xs = np.nonzero(m); cx, cy = xs.mean(), ys.mean()
            d = float(np.median(depth[m])) if np.isfinite(depth[m]).any() else float("nan")
            est = to_world(cx, cy, d, L["K"], L["world_to_pixel"])
            rec.update(found=True, cls=model.names[cls[i]], conf=float(conf[i]), px_err=float(np.hypot(cx - L["bolt_px"][0], cy - L["bolt_px"][1])),
                       err3d=float(np.linalg.norm(est - np.array(L["bolt"])) * 1000), area=int(m.sum()))
            break
    rows[key].append(rec)
    if len(rows[key]) <= 3:
        cv2.imwrite(os.path.join(img_dir, "yolo", L["name"] + ".png"), r.plot())
print(f"\n{'view / camera':34s} {'n':>3s} {'detected':>9s} {'as Bolt':>8s} {'px err (med)':>13s} {'3D err mm (med)':>16s} {'correct*':>9s} {'<10mm':>6s}")
for (view, cam), rs in sorted(rows.items()):
    det = [x for x in rs if x["found"]]; bolt = [x for x in det if x["cls"] == "Bolt"]
    pe = np.median([x["px_err"] for x in det]) if det else float("nan"); e3 = np.median([x["err3d"] for x in det]) if det else float("nan")
    ok = [x for x in det if x["px_err"] < 20]  # *a detection whose mask centroid is within 20 px of the real bolt, whatever class it got
    ok10 = [x for x in ok if x["err3d"] < 10]
    print(f"{view+' / '+cam:34s} {len(rs):3d} {len(det)/len(rs):9.2f} {len(bolt)/len(rs):8.2f} {pe:13.1f} {e3:16.1f} {len(ok)/len(rs):9.2f} {len(ok10)/len(rs):6.2f}")
