"""V1: CGLMP Bell tests on the swarm's internal state, R = 2..8.

    python scripts/v1_bell.py            # about 30 min on one core; writes results/v1_bell.pkl, .csv

For each swarm size the internal state is propagated exactly for six Lorenz units
(25,538 km) with the agents at their formation slots. Two tests:
  pairs        every two-agent reduced state (mixed for R >= 3)
  agent|rest   each agent against all others, via the Schmidt form of the pure state
Each value is the largest I_3 found over local projective measurements.
"""

from __future__ import annotations

import itertools
import pickle
import sys
import time
from pathlib import Path

import numpy as np
from scipy.sparse.linalg import expm_multiply

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from qvalid import bell  # noqa: E402
from qvalid import hs_entanglement as hs  # noqa: E402

HORIZON = 25538.0


def main(r_max: int = 8) -> None:
    out = ROOT / "results"
    out.mkdir(exist_ok=True)
    warm = [bell.bell_max(bell.max_entangled(), restarts=8, seed=1)[1]]
    res, rows = {}, []
    t0 = time.time()
    for r in range(2, r_max + 1):
        psi = expm_multiply(-1j * hs.joint_hamiltonian(r) * HORIZON, hs.initial_state(r))
        pv = [bell.bell_max(hs.marginal(psi, r, (a, b)), restarts=3, seed=10 * a + b, warm=warm)[0]
              for a, b in itertools.combinations(range(r), 2)]
        ar = [bell.bell_max(bell.schmidt_pair(psi, r, k)[0], restarts=3, seed=k, warm=warm)[0] for k in range(r)]
        res[r] = {"pairs": np.array(pv), "agent_rest": np.array(ar)}
        rows += [(r, "agent vs rest", v) for v in ar] + [(r, "pair", v) for v in pv]
        print(f"R={r}: pairs max {max(pv):.4f}, agent|rest {min(ar):.4f}-{max(ar):.4f} ({time.time() - t0:.0f}s)",
              flush=True)
    with open(out / "v1_bell.pkl", "wb") as fh:
        pickle.dump(res, fh)
    with open(out / "v1_bell.csv", "w") as fh:
        fh.write("R,test,CGLMP_I3\n" + "".join(f"{r},{t},{v:.4f}\n" for r, t, v in rows))


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 8)
