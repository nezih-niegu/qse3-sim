# qse3-quantum-validation

Checks that the entangled internal state of the neutrino-agent swarm is genuinely quantum, and what that does and does not imply for the swarm's motion. It accompanies the paper *Chaos-Synchronized Formation Control of Agents Sharing an Entangled Internal State* (Sections 2.5, 10, 11 and Appendix A).

H1 and V1–V2 work on the swarm's **internal** quantum state, with the agents held at their formation slots; the motion test (V3) uses its own minimal one-dimensional model. Q1 runs the full swarm simulator of this repository (`../src/qse3_sim`).

## Install and test

```bash
pip install numpy scipy matplotlib pandas pytest
python -m pytest -q tests        # reference values: CGLMP 2.8729 / 2.9149, Hilbert-Schmidt identities, unitarity
```

## Experiments

| Script | What it does | Time |
|---|---|---|
| `python scripts/h1_hilbert_schmidt.py` then `python scripts/make_h1_figures.py` | **H1**: basis-free efficiency, directional efficiency, entanglement certificates (A, B, C), noise, control (paper Sec. 10) | seconds |
| `python scripts/v1_bell.py` | **V1**: CGLMP Bell tests, every pair and each agent vs the rest, R = 2–8 | ~30 min |
| `python scripts/v2_decoherence.py` | **V2**: certificates and Bell value under continuous local dephasing, T2 = 10 s … 1 ms, R = 2–6 | ~15 min |
| `python scripts/q1_classical_baseline.py` | **Q1**: classical baseline on the full swarm: entangled vs unentangled-with-matched-local-noise vs pure, R = 3–6 (resumable) | ~10 min |
| `python scripts/v3_motion_bell.py` | **V3**: Bell test read out from positions, fully quantum vs mean-field motion | seconds |
| `python scripts/integrator_compare.py` | RK4 (as in the swarm code) vs exact vs unitary Strang splitting | minutes |
| `python scripts/make_validation_figure.py` | figure for V1–V3 | seconds |

Outputs go to `results/`.

## Main findings

- A swarm with no entanglement, its agents depolarised at every instant to the entangled swarm's efficiency, holds the formation as well (mean distance error within 0.013 percentage points, R = 3–6). Certificate A separates them: all agents certified entangled vs none. Formation performance alone cannot tell entanglement from noise.
- Every agent violates the CGLMP Bell inequality against the rest of the swarm, at every size (2.62–2.91; classical bound 2). From three agents on, no pair does: the entanglement is shared among many agents.
- Register coherence times of about 1 s or more keep every agent certified entangled over one run (85 ms of coordinate time); at 100 ms certification fails; at 10 ms and below the efficiency loss is noise, not entanglement.
- Mean-field motion, the paper's model, can never violate a Bell inequality (a local-realist model by construction). Fully quantum motion does, once wave-packet branches separate by more than about 3.5 packet widths.
- RK4 errors in the efficiency are at most 8e-5, far below every reported effect. Unitary Strang splitting is 100–1000 times more accurate at the same cost and needs no renormalisation.

## Relation to the swarm simulator

`q1_classical_baseline.py` imports the simulator from `../src`. The simulator's internal-state step can be switched from RK4 to the exactly unitary Strang splitting checked here:

```bash
uv run qse3-sim swarm --quantum-integrator strang
```

or `SwarmParams(quantum_integrator="strang")` in Python. Motion is still advanced by RK4; the internal state uses the Hamiltonian at the step midpoint.
