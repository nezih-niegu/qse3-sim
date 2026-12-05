"""V2: entanglement certificates under continuous local dephasing, R = 2..6.

    python scripts/v2_decoherence.py      # about 15 min; writes results/v2_decoherence.pkl, .csv

Master equation d rho/dt = -i[H, rho] + local flavour-basis dephasing at rate
gamma = 1 / (c T2) per agent (off-diagonals of each agent decay as exp(-gamma t)),
integrated by Strang splitting: exact unitary half steps, exact dephasing step.
Six Lorenz units = 25,538 km of coordinate time = 85 ms.
"""

from __future__ import annotations

import itertools
import pickle
import sys
import time
from pathlib import Path

import numpy as np
from scipy.linalg import expm

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from qvalid import bell  # noqa: E402
from qvalid import hs_entanglement as hs  # noqa: E402

C_KM_S = 299792.458
HORIZON = 25538.0
T2S = [np.inf, 10.0, 1.0, 0.1, 0.01, 0.001]
NSTEP, NSAMP = 250, 26
G = hs.gell_mann(3)


def dephase_mask(r: int, gamma: float, dt: float) -> np.ndarray:
    m1 = np.full((3, 3), np.exp(-gamma * dt))
    np.fill_diagonal(m1, 1.0)
    t = np.ones([3] * (2 * r))
    for k in range(r):
        shp = [1] * (2 * r)
        shp[k], shp[k + r] = 3, 3
        t = t * m1.reshape(shp)
    return t.reshape(3**r, 3**r)


def metrics(rho: np.ndarray, r: int) -> dict:
    pg = float(np.real(np.vdot(rho, rho)))
    eps, a = [], []
    for k in range(r):
        rk = hs.marginal_dm(rho, r, (k,))
        eps.append(hs.eps_from_x(hs.bloch(rk, G), 3))
        a.append(np.trace(rk @ rk).real < pg - 1e-12)   # certificate (A), valid for mixed states
    pc = [hs.pair_checks(hs.marginal_dm(rho, r, (i, j)), G) for i, j in itertools.combinations(range(r), 2)]
    return {"eps": float(np.mean(eps)), "purity": pg, "A": float(np.mean(a)),
            "B": float(np.mean([c["B"] for c in pc])), "C": float(np.mean([c["C"] for c in pc])),
            "ppt": float(np.mean([c["neg"] > 1e-10 for c in pc]))}


def main(r_max: int = 6) -> None:
    out_dir = ROOT / "results"
    out_dir.mkdir(exist_ok=True)
    warm = [bell.bell_max(bell.max_entangled(), restarts=8, seed=1)[1]]
    out, lines = {}, []
    t0 = time.time()
    for r in range(2, r_max + 1):
        h = hs.joint_hamiltonian(r).toarray()
        dt = HORIZON / NSTEP
        uh = expm(-1j * h * dt / 2)
        psi0 = hs.initial_state(r)
        every = NSTEP // (NSAMP - 1)
        for t2 in T2S:
            gamma = 0.0 if np.isinf(t2) else 1.0 / (C_KM_S * t2)
            mask = dephase_mask(r, gamma, dt)
            rho = np.outer(psi0, psi0.conj())
            rows = [dict(t=0.0, **metrics(rho, r))]
            for n in range(1, NSTEP + 1):
                rho = uh @ rho @ uh.conj().T
                rho = rho * mask
                rho = uh @ rho @ uh.conj().T
                if n % every == 0:
                    rows.append(dict(t=n * dt, **metrics(rho, r)))
            fin = {}
            if r == 2:
                fin["cglmp"] = bell.bell_max(rho, restarts=4, seed=1, warm=warm)[0]
            out[(r, t2)] = {"rows": rows, "gamma": gamma, **fin}
            last = rows[-1]
            lines.append(f"{r},{t2},{gamma},{last['eps']:.4f},{last['purity']:.4f},{last['A']},{last['B']},"
                         f"{last['C']},{last['ppt']},{fin.get('cglmp', '')}\n")
            print(f"R={r} T2={t2} s: eps={last['eps']:.3f} A={last['A']:.2f} PPT={last['ppt']:.2f} "
                  f"({time.time() - t0:.0f}s)", flush=True)
    with open(out_dir / "v2_decoherence.pkl", "wb") as fh:
        pickle.dump(out, fh)
    with open(out_dir / "v2_decoherence.csv", "w") as fh:
        fh.write("R,T2_s,gamma_per_km,final_eps,global_purity,A_agents_certified,B_pairs,C_pairs,PPT_pairs,"
                 "CGLMP_pair\n" + "".join(lines))


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 6)
