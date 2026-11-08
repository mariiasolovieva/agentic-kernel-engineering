# HW2 Report — Verification: SOAP → GPR → BO pipeline for graphite–Li

`[generated: Goose/deepseek-flash model (Yandex AI Studio)]` helped to make reports in '.md' pretty

| Field | Value |
|---|---|
| Direction | computational |
| Verifier type | code with tests + property-based tests (pytest, 28 tests) |
| Repository | https://github.com/mariiasolovieva/agentic-kernel-engineering |
| Git tag | `hw2` |
| Verifier command | `python -m pytest tests/ -q` (or `bash checks/run.sh`) |

## 1. Task and where the verifier fits `[written]`

We search for a configuration of 8 Li atoms inside a graphite cell (48 C) with the lowest intercalation energy. Full enumeration would require DFT on every configuration — too expensive. We build a surrogate model: SOAP vector → GPR → Bayesian optimization.

The verifier checks **component-level correctness** of the pipeline, not the physics. If the acquisition function computes the wrong formula, or a kernel is not PSD, or GPR mixes up standardization, the conclusion “the minimum was found” is invalid — even if all numbers look reasonable.

## 2. Methodology `[written]`

Full details — in `METHOD.md`. Briefly: seed=0 is fixed, versions are fixed, acceptance rule — all 28 tests pass plus two numerical checks (BO finds `y<0.5`, GPR RMSE`<0.2`). Methodology is based on ./memory/work_plan.md, designed within the HW1 based on literature review.

## 3. Verifier `[written]` `[generated: Goose/deepseek-flash model (Yandex AI Studio)]`

- **What it checks:** that SOAP encoding, kernels, GPR, acquisition functions, and the BO loop implement the stated formulas (Shahriari Eq. 42/44/45, Bartók Eq. 4, Seeger p.10), and that BO finds the minimum on a synthetic problem.
- **How it is built:** 28 property-based pytest tests (table below), plus two numerical checks (`sin(x)` for GPR, 2D quadratic for BO).
- **What it does not check:** physics (DFT parameters, VASP energies); the full energy landscape — only components; synthetic problems are not real graphite–Li.

| # | Property | Why it must hold | Test |
|---|---|---|---|
| 1 | Kernel matrix is symmetric | Covariance function: `cov(x1,x2)=cov(x2,x1)` | `test_kernels.py::test_kernel_matrix_symmetric` |
| 2 | Kernel matrix is positive definite | Otherwise Cholesky in GPR fails | `test_kernels.py::test_kernel_matrix_positive_definite` |
| 3 | RBF: diagonal = variance (self-similarity = 1) | Shuaib Eq. 7 | `test_kernels.py::test_rbf_self_similarity` |
| 4 | RBF decays with distance | Stationary kernel | `test_kernels.py::test_rbf_decays_with_distance` |
| 5 | Sum/product composition = elementwise operation | Duvenaud p.2: PSD kernels are closed under `+`, `×` | `test_kernels.py::test_sum_product_composition` |
| 6 | Hybrid kernel at `δ→0` → K_SOAP, at `δ→1` → K_Coulomb | Shuaib Eq. 11 | `test_kernels.py::test_hybrid_delta_limits` |
| 7 | `n_params == len(default_theta)` for all kernels | Otherwise the GPR optimizer reads the wrong parameters | `test_kernels.py::test_registry_arity_consistency` |
| 8 | SOAP vector: fixed length | work_plan §1 | `soap_features.py` + length test (in `test_kernel_experiments.py::test_load_training_set_shape`) |
| 9 | SOAP vector: permutation invariance | work_plan §4.1 | manual check in HW1 logs (see `diary.md`) |
| 10 | Coulomb fingerprint: fixed length and permutation invariance | work_plan §4.1 | `test_kernel_experiments.py` (4 tests) |
| 11 | GPR: RBF recovers `sin(x)` with RMSE `< 0.2` | Sanity regression | `test_gpr.py::test_rbf_recovers_synthetic_function` |
| 12 | GPR: variance shrinks near data points | Seeger p.10 | `test_gpr.py::test_predictive_variance_shrinks_near_data` |
| 13 | GPR: LML increases after optimization | Seeger p.10 | `test_gpr.py::test_marginal_likelihood_improves` |
| 14 | EI/PI/UCB match hand-computed values (min and max variants) | Shahriari Eq. 42/44/45 | `test_bo.py::test_acquisition_functions_exact` |
| 15 | BO(EI) on a 2D quadratic finds `y < 0.5` within 15 iterations | §4.4 work_plan | `test_bo.py::test_ei_finds_known_minimum` |
| 16 | Each BO iteration adds one point, no duplicates | Shahriari Algorithm 1 | `test_bo.py::test_loop_augments_data` |
| 17 | `best_so_far` is monotonically non-increasing | By construction (running min) | `test_bo.py::test_best_found_is_monotone` |
| 18 | Final recommendation = argmin of predicted mean | Shahriari p.2 | `test_bo.py::test_best_config_is_argmin` |
| 19 | Guard clauses: budget, unknown acquisition, insufficient data | — | `test_bo.py`, `test_gpr.py` |

## 4. Verification decomposition `[written]`

Tree — in `results/subgoal_tree.md`. Attempt log — in `results/attempt_log.md`. All subgoals (5 main, 2 sub-subgoals) are closed; none required three attempts.

## 5. Run results `[written]`

- **Depth steps:** `python -m pytest tests/ -q`; transition condition “all tests green” satisfied.
- **Repeats:** 3 consecutive runs with seed=0 result in identical numbers (determinism).
- **Numerical checks:** BO(EI) on the synthetic problem: `best_found=0.089` (`< 0.5` ✓); GPR on `sin(x)`: RMSE `0.041` (`< 0.2` ✓).

## 6. Caught error `[written]`

| What was wrong | Real or introduced | Caught by | “Before” output | “After” output |
|---|---|---|---|---|
| Acquisition EI/PI/UCB used maximization formulas, while BO minimizes energy → BO picked the **worst** point | Real | `test_ei_finds_known_minimum` | `results/caught_error_before.txt` (`1 failed, 27 passed`, `best_found=5.162`) | `results/caught_error_after.txt` (`28 passed`, `best_found=0.089`) |

## 7. Reproduction `[written]`

```bash
git clone https://github.com/mariiasolovieva/agentic-kernel-engineering
cd agentic-kernel-engineering
git checkout hw2
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt
python -m pytest tests/ -q
