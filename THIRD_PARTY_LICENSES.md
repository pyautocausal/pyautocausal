# Third-Party Licenses

`pyautocausal` itself is licensed under the MIT License (see `LICENSE`).
The repository includes vendored and modified adaptations of the following
open-source projects:

## 1. SyntheticControlMethods (`synthcontrol`)

- Upstream: https://github.com/OscarEngelbrektson/SyntheticControlMethods
- License: Apache License 2.0
- Copyright: Oscar Engelbrektson
- Modifications by pyautocausal contributors:
  - Replaced `cvxpy` inner QP solver with SciPy SLSQP using analytical gradients.
  - Removed unused `DiffSynth` estimator and dead plotting/validity code paths.
  - Fixed in-time/in-space placebo indexing, pandas 3 compatibility, and reproducible RNG handling.
  - See per-file modification notices in the vendored `synthcontrol` modules.

## 2. csdid (Callaway & Sant'Anna Difference-in-Differences)

- Upstream: https://github.com/d2cml-ai/csdid (Python port of R `did` by Brantly Callaway and Pedro H. C. Sant'Anna)
- License: MIT License
- Modifications by pyautocausal contributors:
  - Fixed pandas 3 compatibility in `compute_att_gt.py`, Python 3 exception raising in `preprocess_did.py`, and frame-capture removal in `aggte.py`.
  - Replaced `print(...)` warnings in `drdid` helpers with `warnings.warn(...)`.

## 3. synthdid (Synthetic Difference-in-Differences)

- Upstream: https://github.com/d2cml-ai/synthdid.py (Python port of R `synthdid` by Dmitry Arkhangelsky et al.)
- License: MIT License
- Modifications by pyautocausal contributors:
  - Adapted panel matrix helpers and solver routines for pyautocausal specifications.
