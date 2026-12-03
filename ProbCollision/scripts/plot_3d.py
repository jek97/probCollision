#!/usr/bin/env python3
"""Plot the output of `lqgmp3d test --out DIR` (replaces the Callisto window, paper Fig. 4a).

Usage: python3 scripts/plot_3d.py DIR [--skip 4] [--save fig.png]
"""
import argparse
import csv
import os
import sys

import matplotlib

# Ubuntu's python3-matplotlib installs a .pth file that pins `mpl_toolkits` to the system copy,
# which breaks a newer pip-installed matplotlib ("cannot import name 'docstring'").
# Point mpl_toolkits at the copy that belongs to the matplotlib actually imported.
_mt = os.path.join(os.path.dirname(os.path.dirname(matplotlib.__file__)), "mpl_toolkits")
_mod = sys.modules.get("mpl_toolkits")
if _mod is not None and os.path.isdir(_mt) and list(getattr(_mod, "__path__", []))[:1] != [_mt]:
    _mod.__path__ = [_mt]

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from mpl_toolkits.mplot3d.art3d import Poly3DCollection  # noqa: E402


def read_csv(path):
    with open(path) as f:
        return list(csv.DictReader(f))


def ellipsoid(ax, row, nsigma=3.0, wire=False, **kw):
    m = np.array([float(row[c]) for c in ("mx", "my", "mz")])
    S = np.array([[float(row["sxx"]), float(row["sxy"]), float(row["sxz"])],
                  [float(row["sxy"]), float(row["syy"]), float(row["syz"])],
                  [float(row["sxz"]), float(row["syz"]), float(row["szz"])]])
    vals, vecs = np.linalg.eigh(S)
    A = vecs @ np.diag(nsigma * np.sqrt(np.clip(vals, 0, None)))
    u, v = np.meshgrid(np.linspace(0, 2 * np.pi, 16), np.linspace(0, np.pi, 9))
    sphere = np.stack([np.cos(u) * np.sin(v), np.sin(u) * np.sin(v), np.cos(v)])
    pts = np.tensordot(A, sphere, axes=1) + m[:, None, None]
    if wire:
        ax.plot_wireframe(pts[0], pts[1], pts[2], **kw)
    else:
        ax.plot_surface(pts[0], pts[1], pts[2], **kw)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dir")
    ap.add_argument("--skip", type=int, default=4, help="draw every n-th stage")
    ap.add_argument("--save", help="write the figure to this file instead of showing it")
    args = ap.parse_args()
    d = args.dir

    fig = plt.figure(figsize=(9, 8))
    ax = fig.add_subplot(projection="3d")

    obstacles = {}
    for r in read_csv(os.path.join(d, "obstacles.csv")):
        obstacles.setdefault(r["id"], []).append((float(r["x"]), float(r["y"]), float(r["z"])))
    ax.add_collection3d(Poly3DCollection(list(obstacles.values()), facecolor="#f5a41a", alpha=0.25,
                                         edgecolor="#b07010", lw=0.3))

    uncond = read_csv(os.path.join(d, "uncond.csv"))
    cond = read_csv(os.path.join(d, "cond.csv"))
    n = len(cond)
    stages = list(range(0, n, args.skip)) + [n - 1]
    for k in stages:
        ellipsoid(ax, uncond[k], color="0.3", alpha=0.12, lw=0)
        ellipsoid(ax, cond[k], wire=True, color="k", lw=0.4)

    samples = os.path.join(d, "mc_samples.csv")
    if os.path.exists(samples):
        rows = read_csv(samples)
        ok = [r for r in rows if r["collided"] == "0" and int(r["k"]) in stages]
        ax.scatter([float(r["x"]) for r in ok], [float(r["y"]) for r in ok], [float(r["z"]) for r in ok],
                   s=1, color="r", label="Monte Carlo (collision free)")

    path = read_csv(os.path.join(d, "path.csv"))
    ax.plot([float(r["x"]) for r in path], [float(r["y"]) for r in path], [float(r["z"]) for r in path],
            color="b", lw=1.5, label="nominal plan")
    ax.plot([float(r["mx"]) for r in cond], [float(r["my"]) for r in cond], [float(r["mz"]) for r in cond],
            color="m", lw=1.5, label="conditional mean")

    ax.set_xlim(0, 10); ax.set_ylim(0, 10); ax.set_zlim(-1, 10)
    ax.set_xlabel("x"); ax.set_ylabel("y"); ax.set_zlabel("z")
    ax.view_init(elev=20, azim=-60)
    ax.legend(loc="upper left", fontsize=8)
    fig.tight_layout()
    if args.save:
        fig.savefig(args.save, dpi=150)
        print("Saved", args.save)
    else:
        plt.show()


if __name__ == "__main__":
    main()
