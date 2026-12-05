"""Figure for V1-V3: results/fig_quantum_validation.png (7.2 in wide, page width).

    python scripts/make_validation_figure.py
"""

from __future__ import annotations

import pickle
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

RES = Path(__file__).resolve().parent.parent / "results"
BLUE, ORANGE = "#1F5FA8", "#C8641E"


def main():
    v1 = pickle.load(open(RES / "v1_bell.pkl", "rb"))
    v2 = pickle.load(open(RES / "v2_decoherence.pkl", "rb"))
    v3 = pickle.load(open(RES / "v3_motion_bell.pkl", "rb"))
    plt.rcParams.update({"font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9, "xtick.labelsize": 7,
                         "ytick.labelsize": 7, "legend.fontsize": 7, "legend.frameon": False,
                         "axes.spines.top": False, "axes.spines.right": False, "axes.titlelocation": "left",
                         "savefig.dpi": 400, "savefig.bbox": "tight", "pdf.fonttype": 42})
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.6))

    ax = axes[0]
    rs = sorted(v1)
    for i, r in enumerate(rs):
        ar, pr = v1[r]["agent_rest"], v1[r]["pairs"]
        ax.scatter(np.full(len(ar), r) - 0.12 + np.linspace(-0.05, 0.05, len(ar)), ar, s=9, color=BLUE, lw=0,
                   zorder=3, label="agent | rest" if i == 0 else None)
        ax.scatter(np.full(len(pr), r) + 0.12 + np.linspace(-0.07, 0.07, len(pr)), pr, s=9, color=ORANGE, lw=0,
                   alpha=0.8, zorder=3, label="pairs" if i == 0 else None)
    ax.axhline(2.0, color="0.3", lw=0.8, ls="--")
    ax.axhline(2.9149, color="0.3", lw=0.6, ls=":")
    ax.text(8.45, 2.04, "classical bound", ha="right", va="bottom", fontsize=7, color="0.3")
    ax.set(xticks=rs, xlabel="swarm size R", ylabel=r"CGLMP value $I_3$", ylim=(0.5, 3.15), xlim=(1.6, 8.5),
           title="Agents violate Bell vs the rest")
    ax.legend(loc="lower left", handletextpad=0.1, borderaxespad=0.2)

    ax = axes[1]
    t2s = [10.0, 1.0, 0.1, 0.01, 0.001]
    cmap = plt.get_cmap("viridis")
    for r in range(2, 7):
        ys = [v2[(r, t)]["rows"][-1]["A"] for t in t2s]
        ax.plot(t2s, np.array(ys) + (r - 4) * 0.012, "o-", ms=3, lw=1, color=cmap(0.85 * (r - 2) / 4), label=f"R={r}")
    run_s = 25538.0 / 299792.458
    ax.axvline(run_s, color="0.3", lw=0.8, ls="--")
    ax.text(run_s * 0.85, 0.55, "one run\n(85 ms)", fontsize=7, color="0.3", va="center", ha="right")
    ax.set_xscale("log")
    ax.set_xticks([1e-3, 1e-2, 1e-1, 1, 10])
    ax.set_xticklabels(["1 ms", "10 ms", "0.1 s", "1 s", "10 s"])
    ax.minorticks_off()
    ax.set(xlabel=r"coherence time $T_2$", ylabel="agents certified", ylim=(-0.08, 1.08),
           title=r"Needs $T_2 \geq$ 1 s")
    ax.legend(loc="lower right", bbox_to_anchor=(1.0, 0.04), handlelength=1.0, borderaxespad=0.2)

    ax = axes[2]
    sep = np.array([r["sep"] for r in v3["rows"]])
    ax.plot(sep, [r["I_full"] for r in v3["rows"]], "-", lw=1.5, color=BLUE, label="quantum motion")
    ax.plot(sep, [r["I_mf"] for r in v3["rows"]], "-", lw=1.5, color=ORANGE, label="mean-field motion")
    ax.axhline(2.0, color="0.3", lw=0.8, ls="--")
    ax.axhline(v3["I_int"], color="0.3", lw=0.6, ls=":")
    ax.text(11.5, v3["I_int"] + 0.05, "shared state", ha="right", va="bottom", fontsize=7, color="0.3")
    ax.set(xlabel="branch separation / width", ylabel=r"$I_3$ from positions", ylim=(0.0, 3.0), xlim=(0, 11.6),
           title="Only quantum motion violates")
    ax.legend(loc="lower right", bbox_to_anchor=(1.0, 0.14), borderaxespad=0.2)
    for ax, letter in zip(axes, "abc"):
        ax.text(-0.2, 1.06, letter, transform=ax.transAxes, fontsize=10, fontweight="bold", va="bottom")
    fig.tight_layout(w_pad=1.6)
    fig.savefig(RES / "fig_quantum_validation.png")


if __name__ == "__main__":
    main()
