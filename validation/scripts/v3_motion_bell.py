"""V3: a Bell test read out from the agents' motion, fully quantum vs mean field.

    python scripts/v3_motion_bell.py      # seconds; writes results/v3_motion_bell.pkl, .csv

Two agents, one dimension each, units hbar = m = 1, initial packet width 1.
1. Shared internal state: the two-agent swarm state after six Lorenz units.
2. Setting: a local rotation of each agent's internal state (the CGLMP-optimal bases).
3. Readout: a force pulse F*O, O = diag(+1, 0, -1) in the flavour basis, for time TAU;
   the position bin (x > d/2, |x| <= d/2, x < -d/2, d = F TAU^2 / 2) is the outcome.
Full quantum: each flavour branch's wave packet is evolved by split-operator FFT and
outcomes follow the Born rule. Mean field: each agent moves with its own mean force
<O>, deterministically. No internal Hamiltonian acts during the short pulse.
"""

from __future__ import annotations

import pickle
import sys
from pathlib import Path

import numpy as np
from scipy.sparse.linalg import expm_multiply

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from qvalid import bell  # noqa: E402
from qvalid import hs_entanglement as hs  # noqa: E402

HORIZON = 25538.0
O = np.array([1.0, 0.0, -1.0])
TAU, SIG0 = 2.0, 1.0
L, N = 60.0, 4096
X = np.linspace(-L, L, N, endpoint=False)
DX = X[1] - X[0]
K = 2 * np.pi * np.fft.fftfreq(N, d=DX)


def branch_density(f: float, ok: float, nsteps: int = 400) -> np.ndarray:
    phi = ((2 * np.pi * SIG0**2) ** -0.25 * np.exp(-X**2 / (4 * SIG0**2))).astype(complex)
    dt = TAU / nsteps
    half_v = np.exp(1j * f * ok * X * dt / 2)
    kin = np.exp(-1j * K**2 / 2 * dt)
    for _ in range(nsteps):
        phi = half_v * np.fft.ifft(kin * np.fft.fft(half_v * phi))
    return np.abs(phi) ** 2


def bins(dens: np.ndarray, d: float) -> np.ndarray:
    b0 = dens[X > d / 2].sum() * DX
    b2 = dens[X < -d / 2].sum() * DX
    return np.array([b0, 1 - b0 - b2, b2])


def outcome(xpos: float, d: float) -> int:
    return 0 if xpos > d / 2 else (2 if xpos < -d / 2 else 1)


def main() -> None:
    out = ROOT / "results"
    out.mkdir(exist_ok=True)
    psi = expm_multiply(-1j * hs.joint_hamiltonian(2) * HORIZON, hs.initial_state(2))
    rho = np.outer(psi, psi.conj())
    warm = [bell.bell_max(bell.max_entangled(), restarts=8, seed=1)[1]]
    i_int, xs = bell.bell_max(rho, restarts=6, seed=3, warm=warm)
    u = [bell.unit(xs[9 * k:9 * k + 9]) for k in range(4)]
    sig_tau = SIG0 * np.sqrt(1 + (TAU / (2 * SIG0**2)) ** 2)
    rows = []
    for f in np.linspace(0.0, 8.0, 33):
        d = f * TAU**2 / 2
        w = np.array([bins(branch_density(f, ok), max(d, 1e-9)) for ok in O])   # w[branch, outcome]
        p_full, p_mf = {}, {}
        for a in range(2):
            for b in range(2):
                v = np.kron(u[a].conj().T, u[2 + b].conj().T)
                pk = np.abs((v @ psi).reshape(3, 3)) ** 2
                p_full[a, b] = w.T @ pk @ w
                xa = f * (O @ pk.sum(1)) * TAU**2 / 2
                xb = f * (O @ pk.sum(0)) * TAU**2 / 2
                m = np.zeros((3, 3))
                m[outcome(xa, d), outcome(xb, d)] = 1.0
                p_mf[a, b] = m
        rows.append({"F": f, "sep": d / sig_tau, "I_full": bell.cglmp_from_probs(p_full),
                     "I_mf": bell.cglmp_from_probs(p_mf)})
    sep = np.array([r["sep"] for r in rows])
    i_full = np.array([r["I_full"] for r in rows])
    print(f"shared-state CGLMP {i_int:.4f}; full quantum max {i_full.max():.4f}, above 2 from "
          f"separation/width {sep[np.argmax(i_full > 2)]:.2f}; mean field max {max(r['I_mf'] for r in rows):.4f}")
    with open(out / "v3_motion_bell.pkl", "wb") as fh:
        pickle.dump({"rows": rows, "I_int": i_int, "sig_tau": sig_tau}, fh)
    with open(out / "v3_motion_bell.csv", "w") as fh:
        fh.write("separation_over_width,CGLMP_full_quantum,CGLMP_mean_field\n"
                 + "".join(f"{r['sep']:.4f},{r['I_full']:.4f},{r['I_mf']:.4f}\n" for r in rows))


if __name__ == "__main__":
    main()
