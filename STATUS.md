# STATUS

## Where we are
- Environment set up, agent installed, `ai4science doctor` passed.
- Project skeleton created: `AGENTS.md`, `literature/seed.md`, `INDEX.md`.
- Agent generated a work plan based on literature; reviewed and verified.
- Article compressed: `memory/L1.md`, `L2.md`, `L3.md`.
- 3 claims from L2 verified against the original (pages and quotes).
- `diary.md` contains all queries and verification checkpoints.
- Created `ontology.yaml` and `graph.md` (classes, relations, instances).
- Added `results/context_queries.md` with examples of local context queries.
- Wrote `report.md`: what was done, how verified, what did not work.
- Added git tag `hw1-submission`, push, share access with lecturer.
- Implemented code prototype in `src/`: SOAP features, GPR, kernels, BO.
- Full pipeline `python src/run_all.py` runs end-to-end and regenerates all
  results tables/plots from real data in `data/structures/`.
- Added `src/active_learning.py`: toy active-learning loop (start with 5
  points, add one per iteration; oracle = lookup from provided CSV). Runs
  across 7 kernels × 3 acquisitions (EI/PI/UCB). Outputs tables + 5 plots in
  `results/active_learning/`.
- All 28 tests in `tests/` pass (24 original + 4 new for active learning).

## NEW: "battle" (production) active-learning loop
- Adapted the old pipeline's `al_run_example.py` + `active_learning_example.run`
  (in `data/old_project/`) to the new SOAP-based pipeline.
- Added `src/config_generator.py`: generates candidate Li configurations
  (random positions in the cell, filtered by rmin to host and rmin_insrt
  between Li atoms) and encodes each with the average-SOAP vector (same
  encoding as the training set). Adapts old `bo._generate_candidates` +
  `_filter_candidates_by_all` + `generate_configs.py`.
- Added `src/active_learning_battle.py`: the "battle" loop — train GPR on SOAP
  vectors, generate candidate configs, score with EI acquisition in SOAP
  space, pick the best, build an ASE Atoms (host C + Li), write a POSCAR, run
  VASP, compute y_new = (E_total - E_host - k*E_int)/k, append, refit, repeat.
- Added `src/active_learning_battle.run`: SLURM script (adapts
  `active_learning_example.run`) that loads VASP modules and runs the battle
  loop on a cluster.
- Verified (without VASP): config generation produces valid 8-Li configs
  satisfying distance constraints; SOAP encoding matches the 144-dim training
  set; the battle loop logic (GPR scoring, EI selection, POSCAR writing,
  y_new, training-set growth) runs end-to-end with a dummy VASP calculator.

## Next
- (optional) run the battle loop on a cluster with real VASP (needs host_energy
  and int_atom_energy reference values).
- (optional) extend kernel comparison or BO experiments.
- (optional) deeper analysis of CV results.
- (optional) include active_learning.py in run_all.py orchestrator.

## Active constraints
- No cluster, DFT, MD, or MLIP calculations. Local Python only.
- `data/papers/` is read-only.
- All input data (POSCAR, .csv) is provided by the researcher — do not generate synthetic data.
- Agent role: literature analysis, code writing, verification. Not data generation.
- Do not read or output `.env` or any file with keys.
- The battle loop requires VASP (via ASE's Vasp calculator) and must be run on
  a cluster; it will not run on a local laptop without VASP.