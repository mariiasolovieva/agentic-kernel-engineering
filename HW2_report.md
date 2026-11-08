# HW2 Report — Code Prototype: SOAP encoding, GPR, and Bayesian optimization

**Project:** Application of Bayesian optimization with Gaussian process
regression to find the global minimum in the space of possible
matrix–intercalant configurations on a model graphite–lithium structure.

**Repository:** https://github.com/mariiasolovieva/agentic-kernel-engineering

---

## 1. What was done

In this stage we (me and the agent :) ) turned the work plan from HW1 into working code. The goal is
to **find the lowest-energy arrangement of lithium (Li) atoms inside a
graphite host** without running expensive quantum-mechanics calculations for
every candidate. Instead, we build a cheap statistical model (a Gaussian
process) that learns the energy from a small set of examples, and use it to
propose new, promising configurations.

### 1.1 Encoding a structure as a fixed-length vector (SOAP)

A configuration is a graphite cell with 8 Li atoms placed inside. To feed it
to a statistical model, we need a fixed-length numeric description. We use
**SOAP** (Smooth Overlap of Atomic Positions): for every Li atom we compute a
vector describing its local environment (which atoms surround it and how),
then **average** these vectors over all Li atoms. The result is one
fixed-length vector per structure, regardless of how many atoms it has.

- `src/soap_features.py` — reads each structure (POSCAR file), computes the
  average SOAP vector, and merges it with the known energy into a training
  table (`results/training_set.csv`).

### 1.2 Gaussian process regression (GPR)

A Gaussian process is a statistical model that predicts the energy of a new
configuration and also reports **how uncertain** that prediction is. This
uncertainty is what lets us decide where to look next.

- `src/kernels.py` — several candidate "similarity functions" (kernels) that
  define how two configurations are compared: RBF, Matérn, linear, rational
  quadratic, and combinations of them.
- `src/gpr.py` — trains the model, tunes its internal parameters by
  maximizing the probability of the observed data, and reports prediction
  mean and variance.
- `src/kernel_experiments.py` — compares the kernels by cross-validation
  (how well each predicts held-out structures) and produces comparison tables
  and plots.

### 1.3 Bayesian optimization (BO)

Bayesian optimization is a strategy to find the minimum of an expensive
function with as few evaluations as possible. It alternates between:

1. fitting the GPR model on what we know,
2. choosing the next configuration to try by balancing "explore" (uncertain
   regions) and "exploit" (regions that look good),
3. evaluating that configuration, adding it to the data, and repeating.

- `src/bo.py` — the BO loop with three acquisition strategies (EI, PI, UCB)
  that decide which point to try next.
- `src/bo_experiments.py` — runs the loop and saves the queried points, a
  convergence plot, and the best configuration found.

### 1.4 Toy active-learning example

- `src/active_learning.py` — a small demonstration: start with 5 known
  structures, add one per step, and watch the model improve. It compares
  7 kernels × 3 acquisition strategies and produces tables and plots in
  `results/active_learning/`.

### 1.5 "Battle" (production) active-learning loop

The toy example only looks up energies from the provided dataset. The
production version must **generate genuinely new configurations** and evaluate
them with a real quantum-mechanics code (VASP). We adapted the researcher's
older pipeline to the new SOAP-based encoding:

- `src/config_generator.py` — generates candidate Li configurations (random
  positions in the cell, filtered so atoms are not too close to the host or
  to each other) and encodes each with the same SOAP vector.
- `src/active_learning_battle.py` — the full loop: train GPR on SOAP vectors,
  generate candidates, score them with the acquisition function, pick the
  best, write a POSCAR file for VASP, read back the energy, add it to the
  training set, and repeat.
- `src/active_learning_battle.run` — a cluster (SLURM) script that loads VASP
  and runs the loop.

The key adaptation: the old pipeline worked directly on atom coordinates; the
new one works on SOAP vectors, so we had to add the step of turning a
"promising SOAP vector" back into an actual atomic configuration for VASP.

---

## 2. How it was verified

- **SOAP encoding.** Unit tests check that the vector length is the same for
  every structure, that reordering atoms does not change the vector, and that
  a structure is most similar to itself.
- **Kernels.** Tests check the kernel matrix is symmetric and positive
  definite (mathematically valid).
- **GPR.** Cross-validation measures how well each kernel predicts held-out
  structures; the model's uncertainty shrinks near known points.
- **BO.** On a synthetic test function with a known minimum, the loop finds it
  within a fixed budget.
- **Active learning.** Tests check the training set grows by one per step, no
  point is queried twice, and the best-found energy never gets worse.
- **Battle loop.** Verified without VASP (using a dummy calculator): candidate
  generation produces valid configurations, SOAP encoding matches the training
  set, the loop writes a correct POSCAR, computes the energy, and grows the
  training set.
- **Reproducibility.** `python src/run_all.py` regenerates all tables and
  plots from the real data in one command. All 28 tests pass.

---

## 3. What did not work / what was fixed

- **Multi-atom candidate generation.** Sampling 8 Li atoms independently and
  rejecting a configuration when any two are too close almost never produced a
  valid configuration. Fixed by building configurations greedily, one atom at
  a time (as in the researcher's older code).
- **The toy loop cannot propose new structures.** The first active-learning
  version only looked up energies from the provided dataset. The "battle"
  version was added to actually generate and evaluate new configurations.
- **The old pipeline encoded coordinates, not SOAP.** The researcher's
  original code worked on raw Li coordinates. Adapting it required adding the
  SOAP-encoding step so the model and the configuration generator speak the
  same language.

---

## 4. Impact of agent assistance

- **Time saved:** the agent drafted the full prototype (SOAP features, GPR,
  kernels, BO, active learning) from the work plan, and adapted the older
  pipeline to the new encoding.
- **What worked well:**
  - turning the literature-based plan into working, tested code;
  - keeping the code modular (features / model / optimization / experiments);
  - verifying each piece with tests and cross-validation.
- **What was harder than expected:**
  - the gap between "a promising SOAP vector" and "an actual configuration to
    evaluate" required careful design;
  - multi-atom candidate generation needed a different algorithm than the
    single-atom case;
  - the battle loop needs real VASP on a cluster, so it can only be verified
    locally with a dummy calculator.

---

## 5. Artifacts delivered

| Artifact | Path |
|---|---|
| SOAP feature extraction | `src/soap_features.py` |
| Kernels | `src/kernels.py` |
| Gaussian process regression | `src/gpr.py` |
| Kernel comparison | `src/kernel_experiments.py` |
| Bayesian optimization loop | `src/bo.py`, `src/bo_experiments.py` |
| Toy active learning | `src/active_learning.py` |
| Candidate generator | `src/config_generator.py` |
| Battle active-learning loop | `src/active_learning_battle.py` |
| Cluster script | `src/active_learning_battle.run` |
| Reproducibility orchestrator | `src/run_all.py` |
| Tests | `tests/` (28 tests) |
| Results (tables, plots) | `results/` |
| Work plan | `memory/work_plan.md` |

---

## 6. Git

- Repository: https://github.com/mariiasolovieva/agentic-kernel-engineering