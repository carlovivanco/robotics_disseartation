"""Concatenate demo HDF5 files (same layout) into one: python scripts/merge_demos.py OUT IN1 IN2 ..."""
import os, sys, h5py
out, ins = os.path.expanduser(sys.argv[1]), [os.path.expanduser(p) for p in sys.argv[2:]]
with h5py.File(out, "w") as fo:
    g = fo.create_group("data")
    for p in ins:
        with h5py.File(p, "r") as f:
            for k in f["data"]:
                d = g.create_group(f"demo_{len(g)}")
                for n in ("observations", "actions"):
                    d.create_dataset(n, data=f["data"][k][n][:], compression="gzip")
with h5py.File(out, "r") as f: print("merged", len(f["data"]), "demos ->", out)
