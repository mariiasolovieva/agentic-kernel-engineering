# to_cluster — files for the battle active-learning loop (VASP on cluster)

Copy this folder to the cluster and run `active_learning_battle.run` (SLURM).

## Contents
- `src/` — Python modules for the battle loop:
  - `active_learning_battle.py` — the production active-learning loop (entry point)
  - `config_generator.py` — generates candidate Li configurations in the cell
  - `soap_features.py` — average-SOAP encoding
  - `kernels.py`, `gpr.py`, `bo.py`, `kernel_experiments.py` — GPR surrogate, kernels, EI acquisition
- `results/training_set.csv` — pooled SOAP vectors (144 dims) + intercalation energies (25 structures)
- `data/structures/CONTCAR_conf0` — reference structure; used to extract the bare C host sublattice
- `active_learning_battle.run` — SLURM script

## Python dependencies (must be installed in the cluster env)
`numpy`, `scipy`, `pandas`, `ase`, `dscribe`

## Before running — fill in on the cluster
1. **Pseudo-potentials (POTCARs).** The `.run` script sets
   `VASP_PP_PATH=.../potcars`. Create a `potcars/` folder with the POTCARs for
   C and Li (VASP 5.4.4, PBE) and point `VASP_PP_PATH` at it.
2. **Reference energies.** In `active_learning_battle.run`, set
   `--host-energy` (energy of the bare C host, eV) and `--int-atom-energy`
   (energy of one isolated Li atom, eV) to the actual DFT reference values.
   The current placeholders are `-100.0` and `-1.0`.
3. **Paths.** Edit the `#SBATCH` lines and the `cd` path in
   `active_learning_battle.run` to match the cluster location of this folder.
4. **VASP module.** The `.run` script loads `q-ch/vasp/5.4.4_mpich_mkl` and
   sets `ASE_VASP_COMMAND="srun vasp_std"`. Adjust to your cluster's module
   names if needed.

## Output
The loop writes per-iteration `calc_iterNNN/POSCAR` files and a final
`battle_queries.csv` (predicted mean, variance, acquisition value, total
energy, intercalation energy, best-so-far) into `results/active_learning_battle/`.

## Note
The loop requires VASP (via ASE's `Vasp` calculator) and will NOT run on a
laptop without VASP. The host sublattice is extracted from `CONTCAR_conf0`
unless `--host-file` is given.