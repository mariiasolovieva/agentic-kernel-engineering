# METHOD — Verifier for the SOAP → GPR → BO pipeline

**Methodology written:** 2025-10-18 in `work_plan.md` (HW1), before the first line of code.
**This file:** restructured from `work_plan.md` on 2025-11-06 for HW2 submission.

## 1. Purpose

Verify that the SOAP → GPR → BO pipeline for the graphite–Li model is **correct at the component level**, before any physics. An error in any component invalidates the conclusion “the minimum energy configuration was found”.

## 2. Setup

**What changes:** nothing in the physics; this is a pure code verifier.
**What is fixed:** random seed = 0 in all tests; data layout (`data/structures/CONTCAR_confN`, `data/training_energies.csv`).
**What is measured:** binary (test passed/failed)

## 3. Data and revision

- 25 structures in `data/structures/`, each 48 C + 8 Li (POSCAR, VASP format).
- 25 energies in `data/training_energies.csv`, indices `conf` match the file names.

## 4. Acceptance rule

The verifier is **accepted** if all of the following hold:
1. `bash checks/run.sh` → exit code 0;
2. 28/28 tests pass;
3. BO(EI) on the synthetic problem finds `y < 0.5` (seed=0, 15 iterations);
4. GPR on `sin(x)` gives RMSE `< 0.2`;
5. the kernel matrix for all 7 kernels is symmetric (`atol=1e-8`) and positive definite (Cholesky with `+1e-6·I`);
6. a repeated run with the same seed produces identical numbers (determinism).

Otherwise — **rejected**, and the code must be fixed.

## 5. Caught-error table

| # | Error | Caught by | Before / after |
|---|---|---|---|
| 1 | EI/PI/UCB implemented for maximization, while BO needs to minimize energy in this current task | `test_ei_finds_known_minimum` (`assert best_found < 0.5`) |

(Other issues — `cho_factor` NameError, `COULBOM_DIM` typo, hybrid kernel without feature split — are trivial and not counted.)

## 6. Limitations

- Physics is not verified (DFT parameters, VASP energies);
- synthetic tests (`sin(x)`, 2D quadratic) are not real graphite–Li;
- tests pin down the *stated formulas*, but do not prove that these formulas are the right ones for the task (the literature review in `work_plan.md` does that);
- `test_marginal_likelihood_improves` may theoretically fail on an unlucky restart (with `n_restarts=3` — extremely unlikely);
- edge cases: GPR with `n=2` is covered, `n=1` is guarded by a clause;
- the hybrid kernel in `kernel_experiments.py` requires SOAP features to come **before** Coulomb features; if they are concatenated in the opposite order, `test_hybrid_delta_limits` will catch it, but `bo_experiments.py` will not.

## 7. Git

- Repository: https://github.com/mariiasolovieva/agentic-kernel-engineering
- Tag: `hw2`
