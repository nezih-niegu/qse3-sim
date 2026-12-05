"""Integrator check: RK4 (as in the swarm code) vs exact propagation vs unitary Strang splitting.

    python scripts/integrator_compare.py   # a few minutes; writes results/integrator_comparison.csv

Internal dynamics, agents at their slots, six Lorenz units. RK4 renormalises after
every step, as the swarm integrator does. Strang splitting applies each agent's
flavour evolution exactly and each pair's exchange exactly, using
exp(-i th SWAP) = cos th - i sin th SWAP (SWAP^2 = 1), so it is exactly unitary.
"""

from __future__ import annotations

import itertools
import sys
from pathlib import Path

import numpy as np
from scipy.linalg import expm
from scipy.sparse.linalg import expm_multiply

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from qvalid import hs_entanglement as hs  # noqa: E402

HORIZON = 25538.0
G = hs.gell_mann(3)


def rk4(h, psi, dt, steps):
    drift = 0.0
    for _ in range(steps):
        def f(y):
            return -1j * (h @ y)
        k1 = f(psi)
        k2 = f(psi + dt / 2 * k1)
        k3 = f(psi + dt / 2 * k2)
        k4 = f(psi + dt * k3)
        psi = psi + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        n = np.linalg.norm(psi)
        drift = max(drift, abs(n - 1))
        psi = psi / n
    return psi, drift


def strang(r, psi, dt, steps, mu_ent=1e-4, ell=150.0):
    ul = expm(-1j * hs.flavor_hamiltonian() * dt / 2)
    pos = hs.fibonacci_sphere(r)
    pairs = list(itertools.combinations(range(r), 2))
    th = {p: 0.5 * mu_ent * np.exp(-np.linalg.norm(pos[p[0]] - pos[p[1]]) / ell) for p in pairs}

    def local(t):
        for k in range(r):
            t = np.moveaxis(np.tensordot(ul, t, axes=(1, k)), 0, k)
        return t

    def pair(t, p, h):
        a = th[p] * h
        return np.cos(a) * t - 1j * np.sin(a) * np.swapaxes(t, *p)

    t = psi.reshape((3,) * r)
    for _ in range(steps):
        t = local(t)
        for p in pairs:
            t = pair(t, p, dt / 2)
        for p in reversed(pairs):
            t = pair(t, p, dt / 2)
        t = local(t)
    return t.reshape(-1)


def eps_all(psi, r):
    return np.array([hs.eps_from_x(hs.bloch(hs.marginal(psi, r, (k,)), G), 3) for k in range(r)])


def main():
    out = ROOT / "results"
    out.mkdir(exist_ok=True)
    lines = []
    for r in (6, 9):
        h = hs.joint_hamiltonian(r)
        psi0 = hs.initial_state(r)
        exact = expm_multiply(-1j * h * HORIZON, psi0)
        e_ex = eps_all(exact, r)
        for dt in (17.5, 8.5, 4.25):
            steps = int(round(HORIZON / dt))
            dt_ = HORIZON / steps
            p_rk, drift = rk4(h, psi0.copy(), dt_, steps)
            p_sp = strang(r, psi0.copy(), dt_, steps)

            def err(p):
                return np.linalg.norm(p - exact * np.vdot(exact, p) / abs(np.vdot(exact, p)))

            row = (r, dt_, err(p_rk), np.abs(eps_all(p_rk, r) - e_ex).max(), drift, err(p_sp),
                   np.abs(eps_all(p_sp, r) - e_ex).max(), abs(np.linalg.norm(p_sp) - 1))
            lines.append(",".join(f"{v}" for v in row) + "\n")
            print(f"R={r} dt={dt_:.2f}: RK4 eps err {row[3]:.1e}, Strang eps err {row[6]:.1e}", flush=True)
    with open(out / "integrator_comparison.csv", "w") as fh:
        fh.write("R,dt_km,rk4_state_err,rk4_eps_err,rk4_norm_drift_per_step,strang_state_err,strang_eps_err,"
                 "strang_norm_dev\n" + "".join(lines))


if __name__ == "__main__":
    main()
