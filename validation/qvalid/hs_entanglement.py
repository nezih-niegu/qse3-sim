"""Hilbert-Schmidt picture of the swarm's internal state: numerical checks.

    python scripts/h1_hilbert_schmidt.py  # H1; writes results/hs_results.pkl

Standalone: the internal (quantum) dynamics of R agents frozen at their
formation slots, with the flavor Hamiltonian of the paper and the exchange
interaction sum_a T_a x T_a weighted by J_rs = mu_ent exp(-d_rs / ell).
Motion and the gauge term are left out; they change which state is reached,
not the algebra being tested.

Checks
  1. efficiency-purity identity in three different orthonormal generator bases
     (Gell-Mann, a random rotation of it, Weyl-Heisenberg) and for N = 2..5 and
     for groups of agents (a pair as one 9-level system);
  2. directional efficiency eta_r(x) = |x_r| / lambda_max(x_hat . G) >= eps_r;
  3. entanglement certificates along the trajectory, R = 2..8:
       (A) purity / Renyi-2: tr rho_r^2 < tr rho^2   (any global state)
       (B) correlation-tensor trace norm ||t_rs||_1 > (N-1)/N
       (C) swap witness tr t_rs < -1/N
       (ref) negativity of the partial transpose (PPT test) for pairs;
  4. noise: local flavor dephasing q on every agent, final state, R = 2..7;
  5. control: the product of the same marginals has identical eps_r but must
     trigger no certificate.
"""

from __future__ import annotations

import itertools
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import expm_multiply

HERE = Path(__file__).parent
RNG = np.random.default_rng(7)


# ---------------------------------------------------------------- generators
def gell_mann(n: int) -> np.ndarray:
    """HS-orthonormal traceless Hermitian basis, tr(G_j G_k) = delta_jk (G = sqrt2 T)."""
    out = []
    for j in range(n):
        for k in range(j + 1, n):
            m = np.zeros((n, n), complex)
            m[j, k] = m[k, j] = 1
            out.append(m / np.sqrt(2))
            m = np.zeros((n, n), complex)
            m[j, k], m[k, j] = -1j, 1j
            out.append(m / np.sqrt(2))
    for l in range(1, n):
        d = np.zeros(n)
        d[:l] = 1
        d[l] = -l
        out.append(np.diag(d).astype(complex) / np.sqrt(l * (l + 1)))
    return np.array(out)


def weyl_basis(n: int) -> np.ndarray:
    """Hermitian, HS-orthonormal basis built from clock-and-shift operators."""
    w = np.exp(2j * np.pi / n)
    x = np.roll(np.eye(n), 1, axis=0)
    z = np.diag(w ** np.arange(n))
    cand = []
    for a, b in itertools.product(range(n), repeat=2):
        if (a, b) == (0, 0):
            continue
        u = np.linalg.matrix_power(x, a) @ np.linalg.matrix_power(z, b)
        cand += [(u + u.conj().T) / 2, (u - u.conj().T) / 2j]
    basis = []
    for c in cand:  # Gram-Schmidt in the HS inner product
        v = c - np.trace(c) / n * np.eye(n)
        for b in basis:
            v = v - np.trace(b @ v) * b
        nrm = np.sqrt(np.trace(v @ v).real)
        if nrm > 1e-9:
            basis.append(v / nrm)
        if len(basis) == n * n - 1:
            break
    return np.array(basis)


def rotated(g: np.ndarray) -> np.ndarray:
    q, _ = np.linalg.qr(RNG.normal(size=(len(g), len(g))))
    return np.einsum("jk,kab->jab", q, g)


def bloch(rho: np.ndarray, g: np.ndarray) -> np.ndarray:
    return np.einsum("jab,ba->j", g, rho).real


def eps_from_x(x: np.ndarray, n: int) -> float:
    return float(np.linalg.norm(x) / np.sqrt((n - 1) / n))


def directional_eff(x: np.ndarray, g: np.ndarray) -> float:
    nrm = np.linalg.norm(x)
    if nrm < 1e-14:
        return 0.0
    h = np.linalg.eigvalsh(np.einsum("j,jab->ab", x / nrm, g))[-1]
    return float(nrm / h)


# ------------------------------------------------------------------ physics
def flavor_hamiltonian(e_gev: float = 4.0, rho_gcc: float = 3.0, ye: float = 0.5) -> np.ndarray:
    """H_fl in km^-1 (NuFIT-like parameters; the check needs only its structure)."""
    ev_to_kmi = 5.0677e9
    t12, t23, t13, dcp = np.radians([33.4, 49.0, 8.6, 195.0])
    s12, c12, s23, c23, s13, c13 = (np.sin(t12), np.cos(t12), np.sin(t23), np.cos(t23),
                                    np.sin(t13), np.cos(t13))
    ed = np.exp(-1j * dcp)
    u = (np.array([[1, 0, 0], [0, c23, s23], [0, -s23, c23]])
         @ np.array([[c13, 0, s13 * ed], [0, 1, 0], [-s13 / ed, 0, c13]])
         @ np.array([[c12, s12, 0], [-s12, c12, 0], [0, 0, 1]]))
    dm = np.diag([0.0, 7.4e-5, 2.5e-3]) / (2 * e_gev * 1e9) * ev_to_kmi
    v = 7.63e-14 * rho_gcc * ye * ev_to_kmi
    return u @ dm @ u.conj().T + v * np.diag([1.0, 0, 0])


def fibonacci_sphere(r: int, radius: float = 40.0) -> np.ndarray:
    if r == 1:
        return np.zeros((1, 3))
    i = np.arange(r) + 0.5
    phi = np.arccos(1 - 2 * i / r)
    th = np.pi * (1 + 5**0.5) * i
    return radius * np.stack([np.cos(th) * np.sin(phi), np.sin(th) * np.sin(phi), np.cos(phi)], 1)


def swap_op(r: int, a: int, b: int, n: int = 3) -> sp.csr_matrix:
    dim = n**r
    idx = np.arange(dim).reshape((n,) * r)
    perm = np.swapaxes(idx, a, b).reshape(-1)
    return sp.csr_matrix((np.ones(dim), (perm, np.arange(dim))), shape=(dim, dim))


def joint_hamiltonian(r: int, mu_ent: float = 1e-4, ell: float = 150.0) -> sp.csr_matrix:
    n = 3
    h1 = sp.csr_matrix(flavor_hamiltonian())
    eye = sp.identity(n, format="csr")
    h = sp.csr_matrix((n**r, n**r), dtype=complex)
    for k in range(r):
        ops = [eye] * r
        ops[k] = h1
        term = ops[0]
        for o in ops[1:]:
            term = sp.kron(term, o, format="csr")
        h = h + term
    pos = fibonacci_sphere(r)
    for a, b in itertools.combinations(range(r), 2):
        j = mu_ent * np.exp(-np.linalg.norm(pos[a] - pos[b]) / ell)
        # sum_a T_a x T_a = SWAP/2 - 1/(2N); the identity part is a global phase
        h = h + 0.5 * j * swap_op(r, a, b, n)
    return h.tocsr()


def initial_state(r: int) -> np.ndarray:
    psi = np.zeros(3**r, complex)
    psi[int("".join(str(k % 3) for k in range(r)), 3)] = 1.0  # e, mu, tau, e, ...
    return psi


# ---------------------------------------------------------- reduced states
def marginal(psi: np.ndarray, r: int, keep: tuple[int, ...]) -> np.ndarray:
    t = psi.reshape((3,) * r)
    rest = [k for k in range(r) if k not in keep]
    m = np.tensordot(t, t.conj(), axes=(rest, rest))
    d = 3 ** len(keep)
    return m.reshape(d, d)


def marginal_dm(rho: np.ndarray, r: int, keep: tuple[int, ...]) -> np.ndarray:
    t = rho.reshape((3,) * (2 * r))
    rest = [k for k in range(r) if k not in keep]
    for k in sorted(rest, reverse=True):
        t = np.trace(t, axis1=k, axis2=k + t.ndim // 2)
    d = 3 ** len(keep)
    return t.reshape(d, d)


def corr_tensor(rho2: np.ndarray, g: np.ndarray) -> np.ndarray:
    gg = np.einsum("jab,kcd->jkacbd", g, g).reshape(len(g), len(g), 9, 9)
    return np.einsum("jkxy,yx->jk", gg, rho2).real


def negativity(rho2: np.ndarray) -> float:
    pt = rho2.reshape(3, 3, 3, 3).transpose(0, 3, 2, 1).reshape(9, 9)
    ev = np.linalg.eigvalsh(pt)
    return float(-ev[ev < 0].sum())


def pair_checks(rho2: np.ndarray, g: np.ndarray, n: int = 3) -> dict:
    t = corr_tensor(rho2, g)
    tn = float(np.linalg.svd(t, compute_uv=False).sum())
    return {"trace_norm": tn, "tr_t": float(np.trace(t)), "neg": negativity(rho2),
            "B": tn > (n - 1) / n + 1e-10, "C": np.trace(t) < -1 / n - 1e-10}


# ------------------------------------------------------------------ studies
def identity_checks() -> dict:
    """eps^2 = (N tr rho^2 - 1)/(N - 1) in any basis, any N, and for groups."""
    worst = 0.0
    for n in (2, 3, 4, 5):
        bases = [gell_mann(n), rotated(gell_mann(n)), weyl_basis(n)]
        for b in bases:
            assert np.allclose(np.einsum("jab,kba->jk", b, b), np.eye(n * n - 1), atol=1e-12)
        for _ in range(50):  # random entangled pure states of an n x n pair
            psi = RNG.normal(size=n * n) + 1j * RNG.normal(size=n * n)
            psi /= np.linalg.norm(psi)
            m = psi.reshape(n, n)
            rho = m @ m.conj().T
            target = (n * np.trace(rho @ rho).real - 1) / (n - 1)
            for b in bases:
                worst = max(worst, abs(eps_from_x(bloch(rho, b), n) ** 2 - target))
    # a group of two agents as one 9-level system inside a 4-agent pure state
    g9 = gell_mann(9)
    psi = RNG.normal(size=81) + 1j * RNG.normal(size=81)
    psi /= np.linalg.norm(psi)
    rho = marginal(psi, 4, (0, 1))
    group_err = abs(eps_from_x(bloch(rho, g9), 9) ** 2 - (9 * np.trace(rho @ rho).real - 1) / 8)
    # Fierz in any HS-orthonormal basis: sum_k G_k x G_k = SWAP - 1/N
    fierz = 0.0
    for n in (2, 3, 4):
        for b in (gell_mann(n), rotated(gell_mann(n)), weyl_basis(n)):
            s = sum(np.kron(x, x) for x in b)
            sw = np.zeros((n * n, n * n))
            for i, j in itertools.product(range(n), repeat=2):
                sw[i * n + j, j * n + i] = 1
            fierz = max(fierz, np.abs(s - (sw - np.eye(n * n) / n)).max())
    return {"identity_err": worst, "group_err": float(group_err), "fierz_err": float(fierz)}


def trajectory(r: int, horizon: float, samples: int) -> dict:
    g = gell_mann(3)
    gr, gw = rotated(g), weyl_basis(3)
    h = joint_hamiltonian(r)
    ts = np.linspace(0, horizon, samples)
    states = expm_multiply(-1j * h, initial_state(r), start=0, stop=horizon, num=samples,
                           endpoint=True)
    out = {k: [] for k in ("eps", "eta", "basis_dev", "A", "B", "C", "ppt", "tn", "trt")}
    pairs = list(itertools.combinations(range(r), 2))
    for psi in states:
        eps, eta, dev, cert_a = [], [], 0.0, []
        for k in range(r):
            rho = marginal(psi, r, (k,))
            x = bloch(rho, g)
            e = eps_from_x(x, 3)
            eps.append(e)
            eta.append(directional_eff(x, g))
            dev = max(dev, abs(e - eps_from_x(bloch(rho, gr), 3)),
                      abs(e - eps_from_x(bloch(rho, gw), 3)))
            cert_a.append(np.trace(rho @ rho).real < 1 - 1e-10)  # global state is pure
        bs, cs, ps, tn, tt = [], [], [], [], []
        for a, b in pairs:
            pc = pair_checks(marginal(psi, r, (a, b)), g)
            bs.append(pc["B"])
            cs.append(pc["C"])
            ps.append(pc["neg"] > 1e-10)
            tn.append(pc["trace_norm"])
            tt.append(pc["tr_t"])
        out["eps"].append(eps)
        out["eta"].append(eta)
        out["basis_dev"].append(dev)
        out["A"].append(np.mean(cert_a))
        out["B"].append(np.mean(bs) if pairs else np.nan)
        out["C"].append(np.mean(cs) if pairs else np.nan)
        out["ppt"].append(np.mean(ps) if pairs else np.nan)
        out["tn"].append(tn)
        out["trt"].append(tt)
    res = {k: np.array(v) for k, v in out.items() if k not in ("tn", "trt")}
    res["tn"] = out["tn"]
    res["trt"] = out["trt"]
    res["t"] = ts
    res["final_state"] = states[-1]
    return res


def noise_study(r: int, psi: np.ndarray, qs: np.ndarray) -> dict:
    """Local flavor dephasing of strength q on every agent, applied to the final state."""
    g = gell_mann(3)
    rho0 = np.outer(psi, psi.conj())
    m1 = np.ones((3, 3))
    rows = []
    for q in qs:
        m = m1 - q * (1 - np.eye(3))  # per agent: off-diagonals (flavor basis) x (1 - q)
        t = rho0.reshape((3,) * (2 * r)).copy()
        for k in range(r):
            shape = [1] * (2 * r)
            shape[k], shape[k + r] = 3, 3
            t = t * m.reshape(shape)
        rho = t.reshape(3**r, 3**r)
        p_glob = float(np.real(np.vdot(rho.reshape(-1), rho.reshape(-1))))
        eps, cert_a = [], []
        for k in range(r):
            rk = marginal_dm(rho, r, (k,))
            pk = np.trace(rk @ rk).real
            eps.append(eps_from_x(bloch(rk, g), 3))
            cert_a.append(pk < p_glob - 1e-12)
        pc = [pair_checks(marginal_dm(rho, r, (a, b)), g)
              for a, b in itertools.combinations(range(r), 2)]
        rows.append({"q": float(q), "eps_mean": float(np.mean(eps)), "purity": p_glob,
                     "A": float(np.mean(cert_a)),
                     "B": float(np.mean([c["B"] for c in pc])) if pc else np.nan,
                     "C": float(np.mean([c["C"] for c in pc])) if pc else np.nan,
                     "ppt": float(np.mean([c["neg"] > 1e-10 for c in pc])) if pc else np.nan})
    return {"r": r, "rows": rows}


def control_study(r: int, psi: np.ndarray) -> dict:
    """Product of the same one-agent marginals: identical eps_r, separable by construction."""
    g = gell_mann(3)
    margs = [marginal(psi, r, (k,)) for k in range(r)]
    eps = [eps_from_x(bloch(m, g), 3) for m in margs]
    p_glob = float(np.prod([np.trace(m @ m).real for m in margs]))
    cert_a = [np.trace(m @ m).real < p_glob - 1e-12 for m in margs]
    pcs = []
    for a, b in itertools.combinations(range(r), 2):
        pcs.append(pair_checks(np.kron(margs[a], margs[b]), g))
    return {"r": r, "eps": eps, "A": float(np.mean(cert_a)),
            "B": float(np.mean([c["B"] for c in pcs])), "C": float(np.mean([c["C"] for c in pcs])),
            "ppt": float(np.mean([c["neg"] > 1e-10 for c in pcs]))}


if __name__ == "__main__":
    horizon = float(sys.argv[1]) if len(sys.argv) > 1 else 25538.0  # six Lorenz units, km (NDuration)
    t0 = time.time()
    res = {"identities": identity_checks(), "horizon": horizon, "traj": {}, "noise": {},
           "control": {}}
    print(res["identities"], flush=True)
    for r in range(2, 9):
        tr = trajectory(r, horizon, 121 if r < 8 else 61)
        res["traj"][r] = {k: v for k, v in tr.items() if k != "final_state"}
        res["control"][r] = control_study(r, tr["final_state"])
        if r <= 7:
            res["noise"][r] = noise_study(r, tr["final_state"], np.linspace(0, 1, 21))
        print(f"R={r} done {time.time() - t0:.0f}s  eps_final={np.mean(tr['eps'][-1]):.3f} "
              f"A={tr['A'][-1]:.2f} B={tr['B'][-1]:.2f} C={tr['C'][-1]:.2f} "
              f"ppt={tr['ppt'][-1]:.2f}", flush=True)
    (HERE.parent / "results").mkdir(exist_ok=True)
    with open(HERE.parent / "results" / "hs_results.pkl", "wb") as fh:
        pickle.dump(res, fh)
    print(f"total {time.time() - t0:.0f}s")
