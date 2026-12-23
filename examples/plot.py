"""Plot the supplied La2IrPt demonstration CSV. Requires matplotlib."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from mosaic import IFCs


def plot(destination):
    base = Path(__file__).resolve().parent
    fc = IFCs.load(base / "la.ifc.npz")
    data = np.loadtxt(base / "la-path.csv", delimiter=",", skiprows=1)
    q, nu = data[:, :3], data[:, 3:]
    dk = np.diff(q, axis=0) @ np.linalg.inv(fc.crystal.cell).T
    dist = np.r_[0.0, 2 * np.pi * np.cumsum(np.linalg.norm(dk, axis=1))]
    middle = len(q) // 2
    ink, muted, blue, red = "#142e44", "#50667b", "#167784", "#b43628"
    fig, axes = plt.subplots(1, 2, figsize=(11.4, 5.2))
    fig.subplots_adjust(left=0.075, bottom=0.22, top=0.75, right=0.955, wspace=0.23)
    fig.text(0.075, 0.908, "La₂IrPt   /   Harmonic phonons", fontsize=20, weight="bold", color=ink)
    fig.text(
        0.075,
        0.844,
        "TACE-OAM-L   ·   4 sites   ·   73 lattice translations   ·   81 sampled wave vectors",
        fontsize=11,
        color=muted,
    )
    for ax, title in zip(axes, ("All 12 branches", "Low frequencies"), strict=True):
        ax.set_title(title, loc="left", pad=10, color=ink, weight="bold", size=12)
        ax.axhline(0, color=muted, lw=0.8)
        ax.axvline(dist[middle], color="#adbcc8", lw=0.9, linestyle="--")
        ax.grid(axis="y", color="#dce5ed", lw=0.7)
        ax.set_axisbelow(True)
        ax.plot(dist, nu[:, 1:], color=blue, lw=1.45)
        ax.plot(dist, nu[:, 0], color=red, lw=2.1)
        ax.set_xlim(0, dist[-1])
        ax.set_xticks(dist[[0, middle, -1]], ["Γ", "(0, 3/8, 5/16)", "(0, 0, 1/2)"])
        ax.tick_params(length=0, pad=7, colors=muted, labelsize=9)
        ax.spines[:].set_visible(False)
        ax.set_ylabel("Signed frequency (THz)", color=ink)
    axes[0].set_ylim(-0.35, 6.75)
    axes[1].set_ylim(-0.132, 0.203)
    axes[1].scatter(dist[middle], nu[middle, 0], color=red, edgecolor="white", s=48, zorder=3)
    axes[1].annotate(
        f"−{abs(nu[middle, 0]):.4f} THz",
        (dist[middle], nu[middle, 0]),
        xytext=(-48, 34),
        textcoords="offset points",
        color=red,
        fontsize=10,
        arrowprops={"arrowstyle": "-", "color": red},
    )
    fig.text(
        0.075,
        0.065,
        "Path coordinates are fractional. Negative values denote imaginary frequencies. The path samples a subset of the Brillouin zone.",
        color=muted,
        fontsize=9.1,
    )
    fig.savefig(destination, dpi=140)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-o", "--output", type=Path, default=Path("la-path.png"))
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"refusing to overwrite {args.output}")
    plot(args.output)
