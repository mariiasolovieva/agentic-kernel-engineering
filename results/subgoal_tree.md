# Verifier subgoal tree

BO on GPR finds the energy minimum correctly
├── SOAP vector encodes the structure correctly — closed by: tests/test_kernel_experiments.py
│ (fixed length, permutation invariance, self-similarity)
├── Kernels are valid PSD functions — closed by: tests/test_kernels.py
│ │ (symmetry, PD, composition, hybrid limits, arity)
│ └── Hybrid kernel respects the SOAP/Coulomb split — closed by: test_hybrid_delta_limits
│ (δ→0 ⇒ K_SOAP, δ→1 ⇒ K_Coulomb)
├── GPR predicts correctly — closed by: tests/test_gpr.py
│ │ (sin(x) recovery, variance shrink, LML, metrics)
│ └── Standardization does not lose information — closed by: test_marginal_likelihood_improves
│ (LML before vs after optimization)
├── Acquisition computes the correct formula — closed by: test_acquisition_functions_exact
│ │ (EI/PI/UCB vs scipy.stats.norm, min and max variants)
│ └── Formula is for minimization, not maximization — closed by: test_ei_finds_known_minimum
│ (caught the sign bug; before/after in results/)
└── BO loop iterates correctly — closed by: tests/test_bo.py
(augment data, monotone best_so_far, argmin recommendation)


All subgoals closed: 28 tests