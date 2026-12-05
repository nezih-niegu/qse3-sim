"""Figure, table and macros for the Hilbert-Schmidt section, from hs_results.pkl.

    python scripts/make_h1_figures.py [paper_dir]   # default: results/
"""

from __future__ import annotations

import colorsys
import pickle
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).parent
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE.parent / "results"
plt.style.use("ggplot")
plt.rcParams.update({"font.size": 8.5, "axes.titlesize": 9, "legend.fontsize": 7,
                     "xtick.labelsize": 7.5, "ytick.labelsize": 7.5})
INK = "#3B3B3B"


def hue_pal(n: int) -> list[str]:
    """ggplot2's default hue palette (approximation in HLS)."""
    hues = np.linspace(15, 375, n + 1)[:-1] / 360
    return ["#%02x%02x%02x" % tuple(int(255 * c) for c in colorsys.hls_to_rgb(h % 1, 0.62, 0.55))
            for h in hues]


def main():
    with open(HERE.parent / "results" / "hs_results.pkl", "rb") as fh:
        d = pickle.load(fh)
    rs = sorted(d["traj"])
    fig, axes = plt.subplots(1, 3, figsize=(7.4, 2.75))

    # (a) scalar vs directional efficiency, R = 6
    ax = axes[0]
    tr = d["traj"][6]
    t = tr["t"] / 1e3
    cols = hue_pal(6)
    for k in range(6):
        ax.plot(t, tr["eps"][:, k], color=cols[k], lw=0.9)
        ax.plot(t, tr["eta"][:, k], color=cols[k], lw=0.9, ls=(0, (3, 2)))
    ax.plot([], [], color=INK, lw=0.9, label=r"$\epsilon_r$ (scalar)")
    ax.plot([], [], color=INK, lw=0.9, ls=(0, (3, 2)), label=r"$\eta_r$ (direction)")
    ax.set_ylim(-0.03, 1.05)
    ax.set_xlabel(r"$t$ [$10^3$ km]")
    ax.set_title(r"(a) efficiency, $R=6$", fontsize=8.5)
    ax.legend(loc="upper right", frameon=False)

    # (b) certified fraction per size (time mean after the first sample)
    ax = axes[1]
    keys = [("A", "agent | rest (purity)"), ("B", r"pairs: $\|\mathcal{T}_{rs}\|_1$"),
            ("C", r"pairs: $\mathrm{tr}\,\mathcal{T}_{rs}$ (swap)"), ("ppt", "pairs: PPT (reference)")]
    pal = hue_pal(4)
    w = 0.2
    for i, (k, lab) in enumerate(keys):
        y = [np.nanmean(d["traj"][r][k][1:]) for r in rs]
        ax.bar(np.array(rs) + (i - 1.5) * w, y, width=w, color=pal[i], label=lab)
    ax.set_xticks(rs)
    ax.set_ylim(0, 1.05)
    ax.set_xlabel("swarm size R")
    ax.set_ylabel("fraction certified")
    ax.set_title("(b) entanglement certified", fontsize=8.5)

    # (c) noise robustness of the purity certificate
    ax = axes[2]
    nr = sorted(d["noise"])
    cmap = plt.get_cmap("viridis")
    for r in nr:
        rows = d["noise"][r]["rows"]
        ax.plot([x["q"] for x in rows], [x["A"] for x in rows], "o-", ms=2.4, lw=0.9,
                color=cmap(0.9 * (r - 2) / 5), label=f"R={r}")
    ax.set_xlim(-0.02, 0.62)
    ax.set_ylim(-0.03, 1.05)
    ax.set_xlabel("local dephasing $q$")
    ax.set_ylabel("agents certified")
    ax.set_title("(c) certificate under noise", fontsize=8.5)
    ax.legend(loc="upper right", frameon=False, ncol=2, fontsize=6.5)

    h, lab = axes[1].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=4, frameon=False, fontsize=6.8,
               bbox_to_anchor=(0.5, -0.01))
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    (OUT / "figures").mkdir(exist_ok=True)
    fig.savefig(OUT / "figures" / "fig_hs.pdf")
    fig.savefig(OUT / "figures" / "fig_hs.png", dpi=160)
    plt.close(fig)

    # ---------------------------------------------------------------- macros
    ids = d["identities"]
    m = {}

    def sci(v):
        mm, e = f"{v:.0e}".split("e")
        return rf"{mm}\times10^{{{int(e)}}}"

    m["NHsIdErr"] = sci(max(ids["identity_err"], ids["group_err"], 1e-16))
    m["NHsFierzErr"] = sci(max(ids["fierz_err"], 1e-16))
    m["NHsBasisDev"] = sci(max(d["traj"][r]["basis_dev"].max() for r in rs))
    ratios = []
    for r in rs:
        e, h = d["traj"][r]["eps"], d["traj"][r]["eta"]
        msk = e > 0.05
        ratios.append(h[msk] / e[msk])
    allr = np.concatenate(ratios)
    m["NHsEtaRatioMax"] = f"{allr.max():.2f}"
    m["NHsEtaRatioMed"] = f"{np.median(allr):.2f}"
    m["NHsEtaRatioFrac"] = f"{100 * np.mean(allr > 1.1):.0f}"
    m["NHsEpsSixFinal"] = f"{np.mean(d['traj'][6]['eps'][-1]):.3f}"
    m["NHsEtaSixFinal"] = f"{np.mean(d['traj'][6]['eta'][-1]):.3f}"
    a_min = min(np.min(d["traj"][r]["A"][1:]) for r in rs)
    m["NHsAMin"] = f"{100 * a_min:.0f}"

    def tm(r, k):
        return np.nanmean(d["traj"][r][k][1:])

    m["NHsBTwo"], m["NHsBEight"] = f"{100 * tm(2, 'B'):.0f}", f"{100 * tm(8, 'B'):.0f}"
    m["NHsCMax"] = f"{100 * max(tm(r, 'C') for r in rs):.0f}"
    m["NHsPptEight"] = f"{100 * tm(8, 'ppt'):.0f}"
    m["NHsPptMin"] = f"{100 * min(tm(r, 'ppt') for r in rs):.0f}"
    # noise thresholds: largest q with every agent certified
    qall = {}
    for r in sorted(d["noise"]):
        ok = [x["q"] for x in d["noise"][r]["rows"] if x["A"] >= 1 - 1e-9]
        qall[r] = max(ok)
    m["NHsNoiseQTwo"] = f"{qall[2]:.2f}"
    m["NHsNoiseQSeven"] = f"{qall[max(qall)]:.2f}"
    m["NHsNoiseRMax"] = str(max(qall))
    ctrl = d["control"]
    m["NHsControlMax"] = f"{100 * max(max(c['A'], c['B'], c['C'], c['ppt']) for c in ctrl.values()):.0f}"
    m["NHsHorizon"] = f"{d['horizon']:,.0f}".replace(",", "{,}")
    lines = [rf"\newcommand{{\{k}}}{{{v}}}" for k, v in sorted(m.items())]
    (OUT / "numbers_hs.tex").write_text("\n".join(lines) + "\n")

    # table: per size, time-mean certified fractions and final efficiencies
    rows = []
    for r in rs:
        tr = d["traj"][r]
        qa = f"{qall[r]:.2f}" if r in qall else "--"
        rows.append(f"{r} & ${np.mean(tr['eps'][-1]):.2f}$ & ${np.mean(tr['eta'][-1]):.2f}$ & "
                    f"${100 * tm(r, 'A'):.0f}$ & ${100 * tm(r, 'B'):.0f}$ & ${100 * tm(r, 'C'):.0f}$ & "
                    f"${100 * tm(r, 'ppt'):.0f}$ & {qa if qa == '--' else '$' + qa + '$'}\\\\")
    table = "\n".join([
        r"\begin{tabular}{@{}rccccccc@{}}", r"\toprule",
        r"$R$ & $\bar\epsilon$ & $\bar\eta$ & (A) agent$|$rest & (B) $\|\mathcal{T}_{rs}\|_1$ & "
        r"(C) $\mathrm{tr}\,\mathcal{T}_{rs}$ & PPT & $q^*$\\",
        r"& final & final & [\%] & [\% pairs] & [\% pairs] & [\% pairs] & \\",
        r"\midrule", *rows, r"\bottomrule", r"\end{tabular}"]) + "\n"
    (OUT / "table_hs.tex").write_text(table)
    print("\n".join(lines))
    print(table)


if __name__ == "__main__":
    main()
