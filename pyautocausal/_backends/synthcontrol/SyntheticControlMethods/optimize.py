# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# Modified by PyAutoCausal contributors (2025-2026):
#   - Replaced cvxpy inner QP solver with SciPy SLSQP with analytical gradient.
#   - Fixed predictor residual broadcasting and local RNG seeding.
#   - Removed unused DiffSynth and dead experimental optimizer methods.

import numpy as np
from scipy.optimize import minimize


class Optimize:
    """Nested optimizer for Abadie-Diamond-Hainmueller synthetic control weights (W, V)."""

    @staticmethod
    def _solve_weights(
        v_weights: np.ndarray,
        treated_predictors: np.ndarray,
        control_covariates: np.ndarray,
        pairwise_difference: np.ndarray,
        pen_coef: float,
    ) -> np.ndarray | None:
        """Solve the simplex-constrained convex QP for donor weights W given V."""
        n_controls = control_covariates.shape[1]
        if n_controls == 1:
            return np.array([[1.0]], dtype=float)
        x_t = np.asarray(treated_predictors, dtype=float).reshape(-1)
        x_c = np.asarray(control_covariates, dtype=float)
        v = np.asarray(v_weights, dtype=float).reshape(-1)
        if float(np.sum(v)) <= 1e-12:
            return None
        d2 = np.square(np.asarray(pairwise_difference, dtype=float))
        linear_term = float(pen_coef) * (v @ d2)

        def objective(w: np.ndarray) -> float:
            residual = x_c @ w - x_t
            return float(np.dot(v, residual * residual) + np.dot(linear_term, w))

        def gradient(w: np.ndarray) -> np.ndarray:
            residual = x_c @ w - x_t
            return 2.0 * (x_c.T @ (v * residual)) + linear_term

        w0 = np.full(n_controls, 1.0 / n_controls, dtype=float)
        bounds = [(0.0, 1.0)] * n_controls
        constraints = [
            {
                "type": "eq",
                "fun": lambda w: float(np.sum(w) - 1.0),
                "jac": lambda w: np.ones(n_controls, dtype=float),
            }
        ]
        res = minimize(
            objective,
            w0,
            jac=gradient,
            method="SLSQP",
            bounds=bounds,
            constraints=constraints,
            options={"ftol": 1e-12, "maxiter": 500},
        )
        w_val = res.x
        if (
            not res.success
            or w_val is None
            or not np.isfinite(w_val).all()
            or not np.isclose(w_val.sum(), 1.0, atol=1e-5)
            or (w_val < -1e-5).any()
        ):
            return None
        w_val = np.clip(w_val, 0.0, None)
        total = float(w_val.sum())
        if total <= 0.0 or not np.isfinite(total):
            return None
        w_val = w_val / total
        return w_val.reshape(n_controls, 1)

    def optimize(
        self,
        treated_outcome,
        treated_covariates,
        control_outcome,
        control_covariates,
        pairwise_difference,
        data,
        placebo,
        pen,
        steps=8,
        verbose=False,
    ):
        """Solve the nested optimization for synthetic control weights."""
        args = (
            treated_outcome,
            treated_covariates,
            control_outcome,
            control_covariates,
            pairwise_difference,
            pen,
            placebo,
            data,
        )
        if not isinstance(steps, (int, np.integer)) or steps < 1:
            raise ValueError("Synthetic control optimization requires at least one initialization")
        if control_outcome.ndim != 2 or control_outcome.shape[1] == 0:
            raise ValueError("Synthetic control optimization requires at least one donor")
        if placebo:
            placebo_prefix = placebo.replace("-", "_") + "_placebo"
            setattr(data, placebo_prefix + "_w", None)
            setattr(data, placebo_prefix + "_min_loss", np.inf)

        for step in range(steps):
            if step == 0:
                v_0 = np.full(data.n_covariates, 1 / data.n_covariates)
                if pen == "auto":
                    v_0 = np.append(v_0, 0)
            else:
                v_0 = self.original_data.rng.dirichlet(np.ones(data.n_covariates))
                if pen == "auto":
                    v_0 = np.append(v_0, min(float(self.original_data.rng.lognormal(1.5, 1)), 20.0))

            if pen != "auto":
                bnds = tuple((0, 1) for _ in range(data.n_covariates))
            else:
                bnds = tuple(
                    (0, 20) if x == data.n_covariates else (0, 1)
                    for x in range(data.n_covariates + 1)
                )

            minimize(
                self.total_loss,
                v_0,
                args=(args),
                method="L-BFGS-B",
                bounds=bnds,
                options={"gtol": 1e-8},
            )

        weight_name = placebo_prefix + "_w" if placebo else "w"
        fitted_weights = getattr(data, weight_name, None)
        if fitted_weights is None or not np.isfinite(fitted_weights).all():
            context = f" for {placebo} placebo" if placebo else ""
            raise ValueError(
                "Synthetic control optimization could not find finite feasible donor weights"
                + context
            )
        return

    def total_loss(
        self,
        v_0,
        treated_outcome,
        treated_covariates,
        control_outcome,
        control_covariates,
        pairwise_difference,
        pen,
        placebo,
        data,
    ):
        """Solve for w*(v) minimizing predictor loss and return pre-period outcome MSPE."""
        if placebo not in (False, "in-time", "in-space"):
            raise ValueError("Placebo must be False, 'in-time', or 'in-space'")
        if not np.isfinite(v_0).all() or (np.asarray(v_0) < 0).any():
            return float(np.inf)

        if pen == "auto":
            v_weights = np.asarray(v_0[:-1], dtype=float)
            pen_coef = float(v_0[-1])
        else:
            v_weights = np.asarray(v_0, dtype=float)
            pen_coef = float(pen)

        importance_sum = float(v_weights.sum())
        if importance_sum <= 1e-12 or not np.isfinite(importance_sum):
            return float(np.inf)

        try:
            w_value = self._solve_weights(
                v_weights,
                treated_covariates,
                control_covariates,
                pairwise_difference,
                pen_coef,
            )
            if w_value is None or not np.isfinite(w_value).all():
                return float(np.inf)
            residual = treated_outcome - control_outcome @ w_value
            loss = float((residual.T @ residual).item())
            if not np.isfinite(loss):
                return float(np.inf)
        except (ValueError, np.linalg.LinAlgError, FloatingPointError):
            return float(np.inf)

        if not placebo:
            if loss < data.min_loss:
                data.min_loss = loss
                data.w = w_value
                data.v = v_weights / importance_sum
                data.pen = pen_coef
                data.synth_outcome = data.w.T @ data.control_outcome_all.T
                data.synth_covariates = data.control_covariates @ data.w
        else:
            placebo_prefix = placebo.replace("-", "_") + "_placebo"
            minimum_name = placebo_prefix + "_min_loss"
            if loss < getattr(data, minimum_name, np.inf):
                setattr(data, minimum_name, loss)
                setattr(data, placebo_prefix + "_w", w_value.copy())

        return loss
