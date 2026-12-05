"""Q1: classical baseline on the full swarm.  python scripts/q1_classical_baseline.py [r_max] [out_dir] [r_min]   (resumable)

Three swarms share everything (guidance, controller, fields, initial conditions)
except the internal state:

  entangled   one joint SU(3)^R state with the pair exchange (the paper's model);
  classical   no entanglement; each robot's pure state is mixed with local
              depolarising noise, rho -> q rho + (1-q) 1/N, with q_r(t) set at
              every instant to the entangled run's efficiency eta_r(t), so both
              swarms deliver the same fraction of every command;
  pure        no entanglement and no noise (eta = 1).

The classical swarm is a local-hidden-variable model: its joint state is a
product of mixed states, i.e. a mixture of product states. If it reproduces the
entangled swarm's formation keeping, then the control-level effect (loss of
actuation efficiency) does not by itself show anything quantum; only the
certificates and the Bell test do. Writes q1_classical_baseline.{csv,pkl}.
"""

from __future__ import annotations

import pickle
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT.parent / "src"))
from qse3_sim.physics import GAUGE_FIELDS, MATTER_PROFILES, FlavorHamiltonian  # noqa: E402
from qse3_sim.swarm import (  # noqa: E402
    EntangledSwarm,
    FormationController,
    GuidanceNetwork,
    LorenzReference,
    SwarmParams,
    formation_offsets,
)

STEPS = 3000


class ClassicalMatched(EntangledSwarm):
    """Unentangled swarm whose robots are depolarised to a prescribed efficiency."""

    def __init__(self, *args, t_ref: np.ndarray, eta_ref: np.ndarray, **kw):
        super().__init__(*args, **kw)
        self.t_ref, self.eta_ref, self._now = t_ref, eta_ref, 0.0

    def derivatives(self, s, t, throttle):
        self._now = t
        return super().derivatives(s, t, throttle)

    def q(self) -> np.ndarray:
        return np.array([np.interp(self._now, self.t_ref, self.eta_ref[:, r])
                         for r in range(self.r)]).clip(0.0, 1.0)

    def local_observables(self, psi):
        rhos, _, _, _ = super().local_observables(psi)
        q = self.q()
        rhos = q[:, None, None] * rhos + (1 - q)[:, None, None] * np.eye(self.n)[None] / self.n
        charge = np.real(np.einsum("rij,aji->ra", rhos, self.t_gen))
        weight = np.real(rhos[:, 0, 0])
        eta = np.linalg.norm(charge, axis=1) / self.i_pure
        return rhos, charge, weight, eta


def build(r, entangle, cls=EntangledSwarm, **kw):
    ref = LorenzReference(length_scale=8.0, v_max=0.55, lorenz_times=6.0)
    ctl = FormationController(omega=0.02, zeta=1.0, k_form=2e-4, k_cons=2e-3, a_max=0.03,
                              aware=True, eta_floor=0.35, eta_target=0.6)
    return cls(FlavorHamiltonian(4.0, n=3), MATTER_PROFILES["uniform"](),
               GAUGE_FIELDS["helical"](n=3), SwarmParams(entangle=entangle), ctl, ref,
               formation_offsets(r, 40.0), GuidanceNetwork(kappa_c=1e-3, kappa_p=3e-3), **kw)


def metrics(tr, settle):
    de = tr.distance_error[settle:]
    te = np.linalg.norm(tr.tracking_error[settle:], axis=2)
    return {"dist_err_mean_pct": 100 * float(de.mean()), "dist_err_max_pct": 100 * float(de.max()),
            "track_err_max_km": float(te.max()), "eta_mean": float(tr.eta.mean()),
            "eta_min": float(tr.eta.min())}


def run_size(r):
    out = {}
    ent = build(r, True)
    tr_e = ent.run(ent.initial_state(scatter_km=10.0), ent.ref.duration_km, STEPS, twins=False)
    settle = len(tr_e.t) // 3
    cl = build(r, False, ClassicalMatched, t_ref=tr_e.t, eta_ref=tr_e.eta)
    tr_c = cl.run(cl.initial_state(scatter_km=10.0), cl.ref.duration_km, STEPS, twins=False)
    pu = build(r, False)
    tr_p = pu.run(pu.initial_state(scatter_km=10.0), pu.ref.duration_km, STEPS, twins=False)
    for name, tr in (("entangled", tr_e), ("classical", tr_c), ("pure", tr_p)):
        out[name] = metrics(tr, settle)
    n = min(len(tr_e.t), len(tr_c.t), len(tr_p.t))
    out["classical"]["eta_match_max"] = float(np.abs(tr_c.eta[:n] - tr_e.eta[:n]).max())
    for name, tr in (("classical", tr_c), ("pure", tr_p)):
        out[name]["pos_gap_max_km"] = float(np.linalg.norm(tr.pos[:n] - tr_e.pos[:n], axis=2).max())
    # certificate A at the final time: Tr rho_r^2 < Tr rho^2 (joint purity)
    pur_e = tr_e.purity[-1]
    pur_c = tr_c.purity[-1] if tr_c.purity.size else None
    q_end = tr_e.eta[-1] if pur_c is None else None
    # classical joint state = product of the local mixed states: joint purity = prod Tr rho_r^2
    loc_c = pur_c if pur_c is not None else (q_end**2 + (1 - q_end**2) / 3)
    out["entangled"]["A_certified"] = float(np.mean(pur_e < 1.0 - 1e-9))
    out["classical"]["A_certified"] = float(np.mean(loc_c < np.prod(loc_c)))
    out["classical"]["joint_purity_end"] = float(np.prod(loc_c))
    out["traj"] = {"t": tr_e.t, "eta_e": tr_e.eta, "eta_c": tr_c.eta, "de_e": tr_e.distance_error,
                   "de_c": tr_c.distance_error, "de_p": tr_p.distance_error}
    return out


def main():
    r_max = int(sys.argv[1]) if len(sys.argv) > 1 else 6
    out_dir = Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    pkl = out_dir / "q1_classical_baseline.pkl"
    res = pickle.load(open(pkl, "rb")) if pkl.exists() else {}  # resumable
    r_min = int(sys.argv[3]) if len(sys.argv) > 3 else 3
    for r in range(r_min, r_max + 1):
        t0 = time.time()
        if r not in res:
            res[r] = run_size(r)
            pickle.dump(res, open(pkl, "wb"))
        e, c = res[r]["entangled"], res[r]["classical"]
        print(f"R={r}: dist err mean {e['dist_err_mean_pct']:.3f}% (ent) vs "
              f"{c['dist_err_mean_pct']:.3f}% (classical), eta gap {c['eta_match_max']:.1e}, "
              f"pos gap {c['pos_gap_max_km']:.3f} km, A {e['A_certified']:.2f} vs "
              f"{c['A_certified']:.2f} ({time.time() - t0:.0f}s)", flush=True)
    lines = []
    for r in sorted(res):
        for arm in ("entangled", "classical", "pure"):
            m = res[r][arm]
            lines.append(f"{r},{arm},{m['dist_err_mean_pct']:.4f},{m['dist_err_max_pct']:.4f},"
                         f"{m['track_err_max_km']:.4f},{m['eta_mean']:.4f},{m['eta_min']:.4f},"
                         f"{m.get('pos_gap_max_km', 0.0):.4f},{m.get('A_certified', float('nan'))}\n")
    with open(out_dir / "q1_classical_baseline.csv", "w") as fh:
        fh.write("R,arm,dist_err_mean_pct,dist_err_max_pct,track_err_max_km,eta_mean,eta_min,"
                 "pos_gap_to_entangled_max_km,A_certified_final\n" + "".join(lines))


if __name__ == "__main__":
    main()
