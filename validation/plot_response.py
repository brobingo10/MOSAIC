"""Reproduce the Cu chain comparison in the report from the saved native controls."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from mosaic import IFCs

RESULTS = Path(__file__).resolve().parent / "results"


def plot(destination):
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(11.8, 4.65), layout="constrained")
    for name, label, color, marker in (
        ("mace", "MACE-OMAT", "#096D73", "o"),
        ("tace", "TACE-OAM-L", "#AB452A", "s"),
        ("nequip", "NequIP-OAM-L", "#5847A2", "^"),
        ("sevennet", "SevenNet-0", "#2469A0", "D"),
    ):
        fc = IFCs.load(RESULTS / f"{name}-chain.ifc.npz")
        with np.load(RESULTS / f"{name}-chain.native.npz", allow_pickle=False) as f:
            rows = f["rows"].reshape(3, -1, 3)
            count = len(rows[0])
        r = fc.R[:, 0]
        keep = r >= 0
        magnitude = np.max(np.abs(fc.B[keep]), axis=(1, 2))
        ax.semilogy(
            r[keep],
            magnitude,
            marker,
            markersize=5.5,
            color=color,
            markerfacecolor="none",
            label=label,
        )
        q = np.linspace(0, 0.5, 301)
        wave = np.zeros((len(q), 3))
        wave[:, 0] = q
        h = fc.hessian(wave)
        bx.plot(q, h[:, 0, 0].real, color=color, linewidth=2.1, label=label)
        # Direct finite-cell values require neither the candidate map nor MOSAIC phases.
        t = np.arange(count)
        native_q = np.arange(count // 2 + 1) / count
        direct = np.exp(2j * np.pi * np.outer(native_q, t)) @ rows[0, :, 0]
        bx.scatter(
            native_q,
            direct.real,
            edgecolors=color,
            facecolor="white",
            marker=marker,
            s=30,
            zorder=5,
            linewidth=1.3,
        )
    ax.set(
        title="A   Individual image blocks",
        xlabel="Cell separation along the chain",
        ylabel="Largest absolute component (eV/Å²)",
        xticks=range(0, 25, 4),
    )
    bx.set(
        title="B   Response along Cartesian x",
        xlabel="Fractional wave vector along the chain",
        ylabel="Re Hₓₓ(q)  (eV/Å²)",
        xlim=(-0.01, 0.51),
    )
    for panel in (ax, bx):
        panel.spines[["right", "top"]].set_visible(False)
        panel.grid(axis="y", color="#DDE3E9", linewidth=0.75)
        panel.set_axisbelow(True)
        panel.set_title(panel.get_title(), pad=12, fontweight="bold")
        panel.tick_params(colors="#384354")
    ax.legend(frameon=False, loc="lower left")
    bx.axhline(0, color="#535B6B", linewidth=0.85, zorder=0)
    fig.savefig(destination, dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-o", "--output", type=Path, default=Path("chain.png"))
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"refusing to overwrite {args.output}")
    plot(args.output)
