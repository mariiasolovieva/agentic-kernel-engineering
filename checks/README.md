# Верификатор

Свойства проверяются через `pytest` (см. `tests/`):
- `test_kernels.py` — 7 свойств ковариационных функций;
- `test_gpr.py` — 6 свойств GPR;
- `test_bo.py` — 7 свойств BO / acquisition;
- `test_kernel_experiments.py` — 4 свойства Coulomb-фингерпринта.

Запуск: `python -m pytest tests/ -q`  (или `bash checks/run.sh`).
