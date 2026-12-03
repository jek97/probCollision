#!/usr/bin/env python3
"""Monte Carlo convergence plot from the output of `lqgmp2d mc` / `lqgmp3d mc`
(Python version of LQGMP/mcplot.m, paper Figs. 3c and 4c).

Usage: python3 scripts/plot_mc.py mc-car.txt --truth 0.6725 --ours 0.6887 [--save fig.png]
Each row of the input holds the repeated estimates for one sample size.
"""
import argparse

import matplotlib.pyplot as plt
import numpy as np

SAMPLES = [50, 100, 200, 300, 400, 500, 600, 700, 800, 900, 1000, 1250, 1500, 1750, 2000, 2250, 2500, 2750, 3000]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("file")
    ap.add_argument("--truth", type=float, help="ground-truth probability (horizontal line)")
    ap.add_argument("--ours", type=float, help="estimate of the truncation method (horizontal line)")
    ap.add_argument("--save")
    args = ap.parse_args()

    rows = [np.array(list(map(float, l.split()))) for l in open(args.file) if l.strip()]
    x = SAMPLES[:len(rows)]
    mean = np.array([r.mean() for r in rows])
    half = np.array([(r.max() - r.min()) / 2 for r in rows])

    fig, ax = plt.subplots(figsize=(8, 4))
    if args.truth is not None:
        ax.axhline(args.truth, color="b", lw=3, label="Ground truth")
    if args.ours is not None:
        ax.axhline(args.ours, color=(0, 0.7, 0), lw=3, label="Truncation (our method)")
    ax.errorbar(x, mean, yerr=half, fmt="or", lw=2, ms=6, label="Monte Carlo (min-max range)")
    ax.set_xlabel("Number of Monte Carlo samples")
    ax.set_ylabel("Collision probability")
    ax.set_xlim(0, 3025)
    ax.legend()
    fig.tight_layout()
    if args.save:
        fig.savefig(args.save, dpi=150)
        print("Saved", args.save)
    else:
        plt.show()


if __name__ == "__main__":
    main()
