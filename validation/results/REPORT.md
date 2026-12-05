# Is it quantum? Bell tests, decoherence and beyond-mean-field motion

Standalone checks on the swarm's internal quantum state (agents held at their formation slots, flavour Hamiltonian plus the exchange interaction, six Lorenz units = 25,538 km of coordinate time = 85 ms). The classical-baseline experiment on the full moving swarm is not included: it needs the swarm simulator, which is not in this workspace.

![Quantum-validation experiments](fig_quantum_validation.png)

(a) Largest CGLMP Bell value for each agent against the rest of the swarm and for every pair, R = 2-8. (b) Fraction of agents certified entangled by the purity test (A) at the end of a run with local flavour dephasing, against the register coherence time T2; lines offset slightly for visibility, and the step lies somewhere between the 0.1 s and 1 s grid points. (c) Bell value read out from the agents' positions after a flavour-dependent force pulse: fully quantum motion against mean-field motion (the mean-field line lies on the classical bound).

## Bell tests on the internal state (Q2)

- The CGLMP implementation reproduces the known values: 2.8729 for the maximally entangled pair, 2.9149 for the optimal state, 2.0 for a product state.
- Every agent violates the inequality against the rest of the swarm at every size: 2.6208 to 2.9144 (classical bound 2, quantum maximum 2.9149).
- Two agents: the pair violates it (2.6208). From three agents on no pair does: largest pair value 2.0000; 31-start checks of six pairs (R = 3, 4, 6) confirm it.
- The violation against the rest needs a joint measurement on all the other agents; pairwise Bell tests cannot certify the many-agent entanglement.

## Decoherence during the run (Q3)

Local flavour dephasing at rate 1/(c T2), R = 2-6. Final-state values:

| T2 | agents certified (A), R = 2-6 | pair CGLMP, R = 2 | final mean efficiency, R = 2 |
|---|---|---|---|
| none | 100%, 100%, 100%, 100%, 100% | 2.621 | 0.501 |
| 10 s | 100%, 100%, 100%, 100%, 100% | 2.600 | 0.499 |
| 1 s | 100%, 100%, 100%, 100%, 100% | 2.424 | 0.484 |
| 100 ms | 0%, 0%, 0%, 0%, 0% | 1.421 | 0.408 |
| 10 ms | 0%, 0%, 0%, 0%, 0% | 0.151 | 0.175 |
| 1 ms | 0%, 0%, 0%, 0%, 0% | 0.196 | 0.232 |

- With T2 of 1 s or more every agent stays certified entangled; at 100 ms (about one run) the agent-versus-rest certificate fails at every size and the two-agent Bell violation is lost (1.421).
- At 10 ms and 1 ms nothing is entangled (all certificates and the partial-transpose test fail), yet the efficiency still falls: there the loss is noise, not entanglement.

## Bell test read out from the motion (Q4)

- Two agents in one dimension (hbar = m = 1, packet width 1): a local rotation of each agent's internal state is the measurement setting, a flavour-dependent force pulse moves each flavour branch differently, and the position bin is the outcome.
- Fully quantum motion: the Bell value from positions rises above 2 once branches separate by about 3.54 packet widths and reaches 2.6208, the value carried by the shared state (2.6208).
- Mean-field motion: never above 2.0000. Each agent's path depends only on its own reduced state and setting, which is a local-realist model by construction.
- Both give the same mean position (-3.88410 for the case checked); only quantum motion gives correlated positions (correlation +0.629).

## What this means and what is not shown

- The internal state is genuinely non-classical: Bell violation against the rest at every size, robust while T2 is at least about 1 s.
- The swarm's motion as modelled in the paper (mean field) cannot show any Bell violation; a quantum signature in the motion needs branching dynamics, in which branches separate by several packet widths.
- Not done here: the classical baseline on the full swarm (needs the simulator), measurement back-action of the controller, and a physical platform.


## Q1: classical baseline on the full swarm

Three swarms with identical guidance, controller (aware), fields and initial conditions, one run each (`q1_classical_baseline.csv`):
entangled (the paper's model); classical (no entanglement, each agent depolarised as rho -> q rho + (1-q) 1/N with q_r(t) equal to the entangled run's efficiency at every instant); pure (no entanglement, no noise).

| R | <D> entangled (%) | <D> classical (%) | <D> pure (%) | max position gap classical vs entangled (km) | certificate A: entangled / classical |
|---|---|---|---|---|---|
| 3 | 0.177 | 0.180 | 0.307 | 0.30 | 1 / 0 |
| 4 | 0.157 | 0.158 | 0.299 | 0.42 | 1 / 0 |
| 5 | 0.151 | 0.164 | 0.324 | 0.19 | 1 / 0 |
| 6 | 0.172 | 0.176 | 0.374 | 0.16 | 1 / 0 |

The formation-level effect is reproduced by local classical noise; only the internal-state tests distinguish the two.
