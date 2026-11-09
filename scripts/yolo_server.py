"""YOLO-seg helper run with the ultralytics venv (~/envs/yolo/bin/python): reads npy RGB frames from stdin (8-byte length + npy bytes),
answers with the mask (uint8 HxW) of the best 'Bolt' detection (zeros if none) followed by its confidence (float32 array of 1). Keeps the policy process free of ultralytics."""
import io
import os
import struct
import sys

# protocol channel = a private copy of fd 1; anything ultralytics/torch print to stdout (settings notices, warnings) goes to stderr instead of corrupting the framing
_PROTO = os.fdopen(os.dup(1), "wb")
os.dup2(2, 1)
import subprocess

try:  # shortcut: when the shared 6 GB GPU has < 1 GiB free, hide it so torch never creates a CUDA context (that itself OOMs); CPU is slower but the run survives
    _free = int(subprocess.check_output(["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"], text=True).split()[0])
except Exception:
    _free = 0
DEV = 0 if _free > 1024 else "cpu"
if DEV == "cpu":
    os.environ["CUDA_VISIBLE_DEVICES"] = ""

import cv2
import numpy as np
from ultralytics import YOLO

model = YOLO(sys.argv[1])
conf = float(sys.argv[2]) if len(sys.argv) > 2 else 0.25
inp, out = sys.stdin.buffer, _PROTO


def read():
    h = inp.read(8)
    if len(h) < 8:
        return None
    return np.load(io.BytesIO(inp.read(struct.unpack("<Q", h)[0])))


while True:
    img = read()
    if img is None:
        break
    r = model(img[..., ::-1], conf=conf, verbose=False, device=DEV)[0]  # frames come in RGB, ultralytics expects BGR arrays
    mask = np.zeros(img.shape[:2], np.uint8); conf_best = 0.0; cls_best = -1
    if r.masks is not None and len(r.boxes):
        cls = r.boxes.cls.cpu().numpy().astype(int); cf = r.boxes.conf.cpu().numpy()
        bolt_ids = {i for i, n in model.names.items() if n == "Bolt" or (n[:1] == "M" and n[1:].isdigit())}  # single-class or size-class (M4..M8) models
        idx = [i for i in np.argsort(-cf) if cls[i] in bolt_ids]
        if idx:
            cls_best = int(cls[idx[0]])
            mask = (cv2.resize(r.masks.data[idx[0]].cpu().numpy(), (img.shape[1], img.shape[0])) > 0.5).astype(np.uint8); conf_best = float(cf[idx[0]])
    for arr in (mask, np.array([conf_best], np.float32), np.array([cls_best], np.int32)):
        b = io.BytesIO(); np.save(b, arr); b = b.getvalue()
        out.write(struct.pack("<Q", len(b)) + b)
    out.flush()
