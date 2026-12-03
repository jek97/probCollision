#!/usr/bin/env python3
"""Plot the output of `lqgmp2d test --out DIR` (replaces the Callisto window, paper Fig. 3a).

Usage: python3 scripts/plot_2d.py DIR [--skip 5] [--save fig.png]
"""
import argparse
import csv
import os

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Ellipse, Polygon


def read_csv(path):
    with open(path) as f:
        return list(csv.DictReader(f))


def ellipse(row, nsigma=3.0, **kw):
    S = np.array([[float(row["sxx"]), float(row["sxy"])], [float(row["sxy"]), float(row["syy"])]])
    vals, vecs = np.linalg.eigh(S)
    vals = np.clip(vals, 0, None)
    angle = np.degrees(np.arctan2(vecs[1, 1], vecs[0, 1]))
    return Ellipse((float(row["mx"]), float(row["my"])), 2 * nsigma * np.sqrt(vals[1]),
                   2 * nsigma * np.sqrt(vals[0]), angle=angle, **kw)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dir")
    ap.add_argument("--skip", type=int, default=5, help="draw every n-th stage")
    ap.add_argument("--save", help="write the figure to this file instead of showing it")
    args = ap.parse_args()
    d = args.dir

    fig, ax = plt.subplots(figsize=(8, 8))

    obstacles = {}
    for r in read_csv(os.path.join(d, "obstacles.csv")):
        obstacles.setdefault(r["id"], []).append((float(r["x"]), float(r["y"])))
    for pts in obstacles.values():
        ax.add_patch(Polygon(pts, closed=True, color="#f5a41a"))

    goal = read_csv(os.path.join(d, "nominal.csv"))[0]
    ax.add_patch(plt.Circle((float(goal["goal_x"]), float(goal["goal_y"])), float(goal["goal_r"]),
                            fill=False, lw=2, color="#0050b0"))

    uncond = read_csv(os.path.join(d, "uncond.csv"))
    cond = read_csv(os.path.join(d, "cond.csv"))
    n = len(cond)
    stages = list(range(0, n, args.skip)) + [n - 1]
    for k in stages:
        ax.add_patch(ellipse(uncond[k], color="0.2", alpha=0.25, lw=0))
    for k in stages:
        ax.add_patch(ellipse(cond[k], fill=False, color="k", lw=1.2))

    samples = os.path.join(d, "mc_samples.csv")
    if os.path.exists(samples):
        rows = read_csv(samples)
        ok = [r for r in rows if r["collided"] == "0" and (int(r["k"]) in stages)]
        bad = [r for r in rows if r["collided"] == "1"]
        ax.plot([float(r["x"]) for r in ok], [float(r["y"]) for r in ok], ".", color="r", ms=2,
                label="Monte Carlo (collision free)")
        ax.plot([float(r["x"]) for r in bad], [float(r["y"]) for r in bad], "x", color="darkred", ms=4,
                label="Monte Carlo (collision)")

    path = read_csv(os.path.join(d, "path.csv"))
    ax.plot([float(r["x"]) for r in path], [float(r["y"]) for r in path], "-", color="k", lw=1.5,
            label="nominal plan")
    ax.plot([float(r["mx"]) for r in cond], [float(r["my"]) for r in cond], "-", color="m", lw=1.5,
            label="conditional mean")
    ax.plot([], [], color="0.2", alpha=0.4, lw=6, label="unconditional (3 sd)")
    ax.plot([], [], color="k", lw=1.2, label="conditional (3 sd)")

    ax.set_xlim(-10.5, 10.5)
    ax.set_ylim(-10.5, 10.5)
    ax.set_aspect("equal")
    ax.legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    if args.save:
        fig.savefig(args.save, dpi=150)
        print("Saved", args.save)
    else:
        plt.show()


if __name__ == "__main__":
    main()
