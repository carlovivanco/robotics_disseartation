"""Reuse one-turn expert/DAgger data for the full-removal task: the one-turn expert's 'done' label is exactly a=[0,0,0,0,0,0,1] (stay put),
which the removal expert never gives before the bolt is out, so those frames are dropped; everything else (the same memoryless ratchet
expert) is still the right label. Every --keep-th frame is kept (consecutive frames are near duplicates; GPU memory).

  python scripts/filter_old_demos.py --out ~/runs/data/old_filtered.hdf5 --keep 3 a.hdf5 b.hdf5 ...
"""
import argparse
import os

import h5py
import numpy as np

p = argparse.ArgumentParser()
p.add_argument("files", nargs="+")
p.add_argument("--out", required=True)
p.add_argument("--keep", type=int, default=3)
p.add_argument("--max-bolt-z", type=float, default=None, help="drop frames whose observed bolt z is above this: they sit in the last mm of the thread, where the lift variant of the expert now labels 'pull up'")
a = p.parse_args()
n_in = n_out = n_done = 0
with h5py.File(os.path.expanduser(a.out), "w") as out:
    g = out.create_group("data"); k = 0
    for fn in a.files:
        with h5py.File(os.path.expanduser(fn), "r") as f:
            for key in f["data"]:
                O, A = f["data"][key]["observations"][:], f["data"][key]["actions"][:]
                done = np.all(A[:, :6] == 0, axis=1) & (A[:, 6] == 1)
                m = ~done
                if a.max_bolt_z is not None:
                    m &= O[:, 59] <= a.max_bolt_z
                m &= (np.arange(len(A)) % a.keep == 0)
                n_in += len(A); n_done += int(done.sum()); n_out += int(m.sum())
                if m.sum():
                    d = g.create_group(f"demo_{k}"); k += 1
                    d.create_dataset("observations", data=O[m], compression="gzip"); d.create_dataset("actions", data=A[m], compression="gzip")
print(f"in {n_in} frames, 'done' frames dropped {n_done}, written {n_out}")
