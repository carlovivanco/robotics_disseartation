"""YOLO-seg helper run with the ultralytics venv (~/envs/yolo/bin/python): reads npy RGB frames from stdin (8-byte length + npy bytes),
answers with the mask (uint8 HxW) of the best 'Bolt' detection (zeros if none). Keeps the policy process free of ultralytics."""
import io
import struct
import sys

import cv2
import numpy as np
from ultralytics import YOLO

model = YOLO(sys.argv[1])
conf = float(sys.argv[2]) if len(sys.argv) > 2 else 0.25
inp, out = sys.stdin.buffer, sys.stdout.buffer


def read():
    h = inp.read(8)
    if len(h) < 8:
        return None
    return np.load(io.BytesIO(inp.read(struct.unpack("<Q", h)[0])))


while True:
    img = read()
    if img is None:
        break
    r = model(img[..., ::-1], conf=conf, verbose=False)[0]  # frames come in RGB, ultralytics expects BGR arrays
    mask = np.zeros(img.shape[:2], np.uint8)
    if r.masks is not None and len(r.boxes):
        cls = r.boxes.cls.cpu().numpy().astype(int); cf = r.boxes.conf.cpu().numpy()
        idx = [i for i in np.argsort(-cf) if cls[i] == 0]
        if idx:
            mask = (cv2.resize(r.masks.data[idx[0]].cpu().numpy(), (img.shape[1], img.shape[0])) > 0.5).astype(np.uint8)
    b = io.BytesIO(); np.save(b, mask); b = b.getvalue()
    out.write(struct.pack("<Q", len(b)) + b); out.flush()
