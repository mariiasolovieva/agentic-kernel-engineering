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

## Paper draft (in progress)
- Created `paper/lib.bib` with 9 references (Bartók, Behler, Shahriari, Seeger,
  Shuaib, Duvenaud, Xie, Corso, Lei).
- Filled `paper/template.tex` sections: Title, Abstract, Introduction,
  Computational methods (SOAP descriptor, GPR, BO loop), Methodology/Problem
  statement. ML-methodology only, no VASP/DFT content yet.
- Added `lei2016_lmkl` to `lib.bib` (Localized Multiple Kernel Learning) to
  justify kernel combination in the Introduction.
- Filled the "preparatory" sections (Abstract, Introduction with literature
  review, Computational methods, Methodology/Problem statement) describing the
  production ("battle") active-learning loop: candidate generation in the cell,
  average-SOAP encoding, EI acquisition in descriptor space, DFT (VASP)
  evaluation, intercalation energy y = (E_tot - E_host - n*E_int)/n, data
  augmentation, refit. All 9 \cite keys in template.tex match lib.bib keys.
- Experiments/results sections intentionally left empty (to be filled after
  user runs experiments).
- pdflatex not installed on this machine — compilation not verified locally.

## Paper draft — completed for course submission (2026-11-22)
- `results/` copied to `results_paper/`; all new artifacts go there, original untouched.
- `src/make_paper_figures.py` → `results_paper/figures/`: `fig_soap.pdf`
  (Li environment + per-atom 8×144 + pooled 25×144), `fig_dataset.pdf`
  (PCA coloured by y with duplicates circled + pairwise distance matrix),
  `fig_best_config.pdf` (48 C + 8 Li, two views).
- `paper/template.tex` now has: Fig. 1 in §2.1; §4 Results (Table 1 dataset
  summary, §4.1 dataset analysis, §4.2 closed-loop mechanics check with lookup
  oracle, Figs. 2–3); §5 Discussion (Table 2 — 8 kernels compared by inductive
  bias / typical use / relevance, no empirical ranking; §5.2 Limitations);
  §6 Conclusion; §7 Data and code availability. Abstract and Intro roadmap updated.
- Kernel comparison is deliberately textual only: 25 structures / 18 distinct
  energies cannot discriminate models. No σ discussion in the paper.
- Lint passed: environments balanced, braces balanced, 9/9 cite keys, 3/3 figures.
- NOT compiled: no LaTeX on this machine. User compiles and checks.

## Submission version (AI4Science-YSDA 2026 template, 2026-11-22)
- `paper/paper_ai4science.tex` — anonymised version for submission
  (`\usepackage{ai4science_ysda2026}`, no options): line numbers, authors and
  affiliations hidden, no URLs in the text.
- `ai4science_ysda2026.sty` / `.bst` copied into `paper/`; bibliography via
  `\bibliography{lib}` + `\bibliographystyle{ai4science_ysda2026}`.
- Main text compressed 3355 -> 2457 words; estimated ~3.9 pages incl. floats
  (limit 4, references and the AI-usage section excluded).
- Mandatory `aiusage` section added (6 rows); `Data and code availability`
  without repository URL.
- Old REVTeX `paper/template.tex` kept unchanged.
- NOT compiled: no LaTeX locally. Check page count and Table 2 height on build.

## to_cluster (battle loop deployment)
- Created `to_cluster/` with everything the battle active-learning loop needs
  on a cluster with VASP: `src/` (7 Python modules), `results/training_set.csv`
  (25×144 SOAP vectors + energies), `data/structures/CONTCAR_conf0` (host C
  sublattice source), `active_learning_battle.run` (SLURM), `README.md`.
- Smoke-tested from `to_cluster/`: training set loads (25×144), host extracted
  from CONTCAR_conf0 (48 C atoms), RBF kernel selected, N_LI=8. OK.
- User must fill in on the cluster: POTCARs (`potcars/`), `--host-energy` and
  `--int-atom-energy` reference values, SLURM paths, VASP module names.

## Structure check: CONTCAR_conf0 (2026-12-02)
- `data/structures/CONTCAR_conf0` = C48Li8 = LiC6, stage-1. 2 graphene layers
  (24 C each, z~0.25/0.75), 2 Li layers (4 each, z=0.0/0.5), Li exactly
  mid-gallery (dz=1.889 A), interlayer spacing 3.778 A. C-C 1.422-1.434 A.
- Li-C min 2.215 A / mean 2.321 A (ideal hollow in this cell = 2.365 A).
  Li-Li min 2.825 A / mean 3.545 A (ideal LiC6 = 4.26 A, bulk Li = 3.04 A).
- Cause: Li0 and Li2 sit off-hollow (~0.3 A toward a C-C bond midpoint,
  in-plane NN 1.12 A vs 1.42 A) and are 2.825/2.850 A from Li7.
- Not an outlier: all 25 configs have rmin_LC 2.21-2.24, rmin_LL 2.76-2.84;
  24/25 have exactly 2/8 off-hollow Li. Only conf12/conf16 are duplicates.
- No atomic overlap (2.215 > covalent sum Li+C = 2.04 A). Open question:
  whether these CONTCARs are DFT-relaxed (custom header `i2a=[C,Li] ; _start0`).
- Note: `src/config_generator.py` rmin=1.45 / rmin_insrt=1.34 are far below
  observed 2.2/2.8 -> they do not enforce anything physical.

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