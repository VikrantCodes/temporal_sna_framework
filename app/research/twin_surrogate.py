"""AI Twin research prototype: validation-gated residual feature forecaster.

The Twin predicts next-window feature changes, compares a regularized linear
residual model and an MLP residual model against persistence, and selects a
forecaster per feature using chronological validation only. It is a feature-state
surrogate, not an exact graph-topology or intervention simulator.
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler


class TemporalTwinSurrogate:
    def __init__(self, config: dict[str, Any] | None = None):
        self.config = config or {}
        self.enabled = bool(self.config.get("enabled", False))
        self.lookback = int(self.config.get("lookback", 4))
        self.hidden = tuple(int(x) for x in self.config.get("hidden_layers", [64, 32]))
        self.max_targets = int(self.config.get("max_targets", 24))
        self.random_state = int(self.config.get("random_state", 42))
        self.epochs = int(self.config.get("epochs", 300))
        self.batch_size = int(self.config.get("batch_size", 32))
        self.ridge_alpha = float(self.config.get("ridge_alpha", 10.0))
        self.minimum_validation_skill = float(
            self.config.get("minimum_validation_skill", 0.02)
        )
        self.selection_cv_folds = int(self.config.get("selection_cv_folds", 3))
        self.minimum_cv_fold_passes = int(self.config.get("minimum_cv_fold_passes", 2))
        self.cv_min_train_fraction = float(self.config.get("cv_min_train_fraction", 0.50))
        if self.selection_cv_folds < 2:
            raise ValueError("selection_cv_folds must be at least 2")
        if not 1 <= self.minimum_cv_fold_passes <= self.selection_cv_folds:
            raise ValueError("minimum_cv_fold_passes must be in [1, selection_cv_folds]")
        if not 0.25 <= self.cv_min_train_fraction <= 0.80:
            raise ValueError("cv_min_train_fraction must be between 0.25 and 0.80")
        self.model = None
        self.ridge_model = None
        self.x_scaler = StandardScaler()
        self.y_scaler = StandardScaler()

    @staticmethod
    def _numeric_frame(feature_df: pd.DataFrame) -> tuple[np.ndarray, list[str]]:
        exclude = {"window_id", "start_time", "end_time"}
        cols = [
            c for c in feature_df.columns
            if c not in exclude and pd.api.types.is_numeric_dtype(feature_df[c])
        ]
        if not cols:
            raise ValueError("twin surrogate needs at least one numeric feature")
        X = (
            feature_df[cols]
            .replace([np.inf, -np.inf], np.nan)
            .fillna(0.0)
            .to_numpy(dtype=np.float32)
        )
        return X, cols

    def _make_train_sequences(
        self, X: np.ndarray, train_idx: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, list[int]]:
        """Build training sequences wholly inside train_idx.

        Targets are residuals X[i] - X[i - 1]. Requiring the history and target
        row to lie in the training partition prevents split-boundary leakage.
        """
        allowed = {int(i) for i in np.asarray(train_idx, dtype=int).tolist()}
        seqs: list[np.ndarray] = []
        targets: list[np.ndarray] = []
        target_ids: list[int] = []
        for i in sorted(allowed):
            if i < self.lookback:
                continue
            required = range(i - self.lookback, i + 1)
            if not all(j in allowed for j in required):
                continue
            seqs.append(X[i - self.lookback:i].reshape(-1))
            targets.append(X[i] - X[i - 1])
            target_ids.append(i)
        if not seqs:
            return (
                np.empty((0, X.shape[1] * self.lookback), dtype=np.float32),
                np.empty((0, X.shape[1]), dtype=np.float32),
                [],
            )
        return (
            np.asarray(seqs, dtype=np.float32),
            np.asarray(targets, dtype=np.float32),
            target_ids,
        )

    @staticmethod
    def _metrics(y: np.ndarray, prediction: np.ndarray) -> dict[str, float | int | None]:
        if len(y) == 0:
            return {"n": 0, "mae": None, "rmse": None, "r2": None}
        r2 = float("nan")
        if len(y) > 1:
            try:
                r2 = float(r2_score(y, prediction, multioutput="variance_weighted"))
            except ValueError:
                pass
        return {
            "n": int(len(y)),
            "mae": float(mean_absolute_error(y, prediction)),
            "rmse": float(np.sqrt(mean_squared_error(y, prediction))),
            "r2": r2 if np.isfinite(r2) else None,
        }

    @staticmethod
    def _feature_rmse(y: np.ndarray, prediction: np.ndarray) -> np.ndarray:
        if y.ndim != 2 or prediction.shape != y.shape or len(y) == 0:
            return np.full(y.shape[1] if y.ndim == 2 else 0, np.nan, dtype=float)
        return np.sqrt(np.mean(np.square(y - prediction), axis=0))

    @staticmethod
    def _skill(model_rmse: float, baseline_rmse: float) -> float | None:
        if not np.isfinite(model_rmse) or not np.isfinite(baseline_rmse) or baseline_rmse <= 1e-12:
            return None
        return float(1.0 - model_rmse / baseline_rmse)

    @classmethod
    def _skill_from_metrics(
        cls, model_metrics: dict[str, Any], baseline_metrics: dict[str, Any]
    ) -> float | None:
        model_rmse = model_metrics.get("rmse")
        baseline_rmse = baseline_metrics.get("rmse")
        if model_rmse is None or baseline_rmse is None:
            return None
        return cls._skill(float(model_rmse), float(baseline_rmse))

    @classmethod
    def _choose_feature_routes_from_candidates(
        cls,
        y_validation: np.ndarray,
        candidates_validation: dict[str, np.ndarray],
        persistence_validation: np.ndarray,
        minimum_validation_skill: float,
        feature_names: list[str] | None = None,
        candidate_fold_skills: dict[str, list[np.ndarray]] | None = None,
        minimum_fold_passes: int = 1,
        selection_partition: str = "validation",
    ) -> tuple[list[str], list[dict[str, Any]]]:
        """Select candidates from either validation scores or training-only OOF CV.

        When fold skills are supplied, a learned candidate must pass the pooled
        out-of-fold skill margin, the median fold skill margin, and the required
        number of folds. This prevents a single favorable chunk from determining
        a feature route. The helper's legacy validation-only mode remains for
        backward-compatible unit tests and external callers.
        """
        base_rmse = cls._feature_rmse(y_validation, persistence_validation)
        candidate_rmses = {
            name: cls._feature_rmse(y_validation, values)
            for name, values in candidates_validation.items()
        }
        use_cv = candidate_fold_skills is not None
        selected: list[str] = []
        routes: list[dict[str, Any]] = []

        for j, baseline in enumerate(base_rmse):
            pooled_skills: dict[str, float | None] = {}
            rmses: dict[str, float | None] = {}
            cv_details: dict[str, dict[str, Any]] = {}
            eligible_candidates: list[tuple[str, float, float]] = []

            for name, values in candidates_validation.items():
                rmse = float(candidate_rmses[name][j])
                pooled_skill = cls._skill(rmse, float(baseline))
                rmses[name] = rmse if np.isfinite(rmse) else None
                pooled_skills[name] = pooled_skill

                if use_cv:
                    fold_values: list[float] = []
                    for fold_array in candidate_fold_skills.get(name, []):
                        if j < len(fold_array):
                            value = float(fold_array[j])
                            if np.isfinite(value):
                                fold_values.append(value)
                    median_fold_skill = (
                        float(np.median(fold_values)) if fold_values else None
                    )
                    passing_folds = sum(
                        value >= minimum_validation_skill for value in fold_values
                    )
                    eligible = bool(
                        pooled_skill is not None
                        and pooled_skill >= minimum_validation_skill
                        and median_fold_skill is not None
                        and median_fold_skill >= minimum_validation_skill
                        and passing_folds >= minimum_fold_passes
                        and len(fold_values) >= minimum_fold_passes
                    )
                    cv_details[name] = {
                        "fold_skills": fold_values,
                        "median_fold_skill": median_fold_skill,
                        "folds_meeting_skill_margin": int(passing_folds),
                        "finite_fold_count": int(len(fold_values)),
                        "pooled_oof_skill": pooled_skill,
                        "eligible": eligible,
                    }
                    if eligible:
                        eligible_candidates.append((
                            name,
                            float(median_fold_skill),
                            float(pooled_skill),
                        ))

            if use_cv:
                # Prefer consistent fold skill, then pooled OOF skill; stable
                # candidate order is the final deterministic tie-break.
                candidate_order = {name: i for i, name in enumerate(candidates_validation)}
                eligible_candidates.sort(
                    key=lambda item: (-item[1], -item[2], candidate_order[item[0]])
                )
                if eligible_candidates:
                    best_name = eligible_candidates[0][0]
                    reason = "passes_pooled_median_and_fold_count_cv_guards"
                    selected_skill = eligible_candidates[0][2]
                else:
                    best_name = "persistence"
                    reason = "no_candidate_passes_rolling_origin_cv_guards"
                    selected_skill = 0.0 if np.isfinite(baseline) and baseline > 1e-12 else None
            else:
                best_name = "persistence"
                best_skill: float | None = None
                for name in candidates_validation:
                    skill = pooled_skills[name]
                    if skill is not None and (
                        best_skill is None or skill > best_skill
                    ):
                        best_name, best_skill = name, skill
                if best_name == "persistence" or best_skill is None or best_skill < minimum_validation_skill:
                    best_name = "persistence"
                    selected_skill = 0.0 if np.isfinite(baseline) and baseline > 1e-12 else None
                    reason = "no_candidate_meets_validation_skill_margin"
                else:
                    selected_skill = best_skill
                    reason = "best_candidate_meets_validation_skill_margin"

            selected.append(best_name)
            route: dict[str, Any] = {
                "feature": feature_names[j] if feature_names and j < len(feature_names) else str(j),
                "persistence_selection_rmse": (
                    float(baseline) if np.isfinite(baseline) else None
                ),
                "selected_selection_skill_vs_persistence": selected_skill,
                "selected_forecaster": best_name,
                "selection_reason": reason,
                "selection_partition": selection_partition,
            }
            if use_cv:
                route.update({
                    "candidate_selection_rmse_by_model": rmses,
                    "candidate_selection_skill_by_model": pooled_skills,
                    "candidate_cv_qualification_by_model": cv_details,
                })
            else:
                # Preserve the original helper output for compatibility.
                route.update({
                    "candidate_validation_rmse_by_model": rmses,
                    "candidate_validation_skill_by_model": pooled_skills,
                })
            routes.append(route)
        return selected, routes

    @classmethod
    def _choose_feature_routes(
        cls,
        y_validation: np.ndarray,
        candidate_validation: np.ndarray,
        persistence_validation: np.ndarray,
        minimum_validation_skill: float,
        feature_names: list[str] | None = None,
    ) -> tuple[np.ndarray, list[dict[str, Any]]]:
        """Backward-compatible helper used by tests and older callers."""
        selected_names, routes = cls._choose_feature_routes_from_candidates(
            y_validation=y_validation,
            candidates_validation={"residual_mlp": candidate_validation},
            persistence_validation=persistence_validation,
            minimum_validation_skill=minimum_validation_skill,
            feature_names=feature_names,
        )
        return np.asarray([name != "persistence" for name in selected_names]), routes

    @staticmethod
    def _apply_routes(
        candidate_predictions: dict[str, np.ndarray],
        persistence: np.ndarray,
        selected_names: list[str],
    ) -> np.ndarray:
        output = np.array(persistence, copy=True)
        for j, name in enumerate(selected_names):
            if name in candidate_predictions:
                output[:, j] = candidate_predictions[name][:, j]
        return output

    def _fit_candidate_models(
        self,
        X: np.ndarray,
        fit_indices: np.ndarray,
        random_state_offset: int = 0,
    ) -> dict[str, Any] | None:
        """Fit candidate models and scalers using only the provided prefix."""
        X_fit, Y_fit, target_ids = self._make_train_sequences(X, fit_indices)
        if len(X_fit) < max(8, self.lookback + 1):
            return None
        x_scaler = StandardScaler().fit(X_fit)
        y_scaler = StandardScaler().fit(Y_fit)
        X_fit_scaled = x_scaler.transform(X_fit)
        Y_fit_scaled = y_scaler.transform(Y_fit)
        mlp = MLPRegressor(
            hidden_layer_sizes=self.hidden,
            max_iter=self.epochs,
            batch_size=self.batch_size,
            random_state=self.random_state + int(random_state_offset),
            early_stopping=False,
        )
        mlp.fit(X_fit_scaled, Y_fit_scaled)
        ridge = Ridge(alpha=self.ridge_alpha)
        ridge.fit(X_fit_scaled, Y_fit_scaled)
        return {
            "x_scaler": x_scaler,
            "y_scaler": y_scaler,
            "mlp": mlp,
            "ridge": ridge,
            "X_fit": X_fit,
            "Y_fit": Y_fit,
            "train_target_indices": target_ids,
        }

    def _predict_with_models(
        self,
        X: np.ndarray,
        indices: np.ndarray,
        fitted: dict[str, Any],
    ) -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray], np.ndarray]:
        """Create rolling one-step forecasts from the supplied fitted models."""
        target_ids: list[int] = []
        rows: list[np.ndarray] = []
        ys: list[np.ndarray] = []
        persistence: list[np.ndarray] = []
        for raw_idx in np.asarray(indices, dtype=int):
            i = int(raw_idx)
            if i < self.lookback or i >= len(X):
                continue
            rows.append(X[i - self.lookback:i].reshape(-1))
            ys.append(X[i])
            persistence.append(X[i - 1])
            target_ids.append(i)
        n_features = X.shape[1]
        if not rows:
            empty = np.empty((0, n_features), dtype=np.float32)
            return np.asarray([], dtype=int), empty, {
                "residual_mlp": empty.copy(), "ridge_residual": empty.copy()
            }, empty.copy()
        xx = fitted["x_scaler"].transform(np.asarray(rows, dtype=np.float32))
        base = np.asarray(persistence, dtype=np.float32)
        mlp_delta = fitted["y_scaler"].inverse_transform(fitted["mlp"].predict(xx))
        ridge_delta = fitted["y_scaler"].inverse_transform(fitted["ridge"].predict(xx))
        candidates = {
            "residual_mlp": base + np.asarray(mlp_delta, dtype=np.float32),
            "ridge_residual": base + np.asarray(ridge_delta, dtype=np.float32),
        }
        return (
            np.asarray(target_ids, dtype=int),
            np.asarray(ys, dtype=np.float32),
            candidates,
            base,
        )

    def _rolling_origin_cv(
        self, X: np.ndarray, train_indices: np.ndarray
    ) -> list[dict[str, Any]]:
        """Build expanding-window out-of-fold forecasts wholly within training."""
        ordered = np.sort(np.asarray(train_indices, dtype=int))
        if len(ordered) < max(24, 4 * self.lookback + 12):
            return []
        first_fold_pos = max(
            int(np.ceil(len(ordered) * self.cv_min_train_fraction)),
            self.lookback + 12,
        )
        if len(ordered) - first_fold_pos < self.selection_cv_folds * 3:
            return []
        positions = np.arange(first_fold_pos, len(ordered))
        chunks = [
            chunk for chunk in np.array_split(positions, self.selection_cv_folds)
            if len(chunk)
        ]
        outputs: list[dict[str, Any]] = []
        for fold_idx, chunk in enumerate(chunks):
            fit_indices = ordered[:int(chunk[0])]
            fold_indices = ordered[chunk]
            fitted = self._fit_candidate_models(X, fit_indices, random_state_offset=0)
            if fitted is None:
                continue
            ids, y, candidates, base = self._predict_with_models(X, fold_indices, fitted)
            if len(y) == 0:
                continue
            outputs.append({
                "fold": int(fold_idx + 1),
                "fit_window_count": int(len(fit_indices)),
                "fit_sequence_count": int(len(fitted["X_fit"])),
                "evaluation_window_count": int(len(ids)),
                "first_evaluation_index": int(ids.min()),
                "last_evaluation_index": int(ids.max()),
                "target_ids": ids,
                "y": y,
                "persistence": base,
                "candidates": candidates,
            })
        return outputs

    def run(
        self,
        feature_df: pd.DataFrame,
        train_idx,
        val_idx,
        test_idx,
        artifact_manager,
    ) -> dict[str, Any]:
        if not self.enabled:
            return {"enabled": False, "status": "disabled"}
        if "window_id" in feature_df.columns:
            ids = pd.to_numeric(feature_df["window_id"], errors="coerce")
            if ids.isna().any() or ids.duplicated().any():
                raise ValueError("twin surrogate requires unique numeric window_id values")
            if ids.tolist() != sorted(ids.tolist()):
                raise ValueError(
                    "twin surrogate feature rows must be chronologically ordered by window_id"
                )

        X_all, cols = self._numeric_frame(feature_df)
        n_rows = len(X_all)
        train = np.asarray(train_idx, dtype=int)
        validation = np.asarray(val_idx, dtype=int)
        test = np.asarray(test_idx, dtype=int)
        _validate_splits(n_rows, train, validation, test)

        target_cols = cols[: min(len(cols), self.max_targets)]
        target_idx = [cols.index(c) for c in target_cols]
        X = X_all[:, target_idx]
        # Select feature routes using expanding-window out-of-fold forecasts
        # created entirely inside the training partition. The regular validation
        # partition is not used to choose model families/routes.
        cv_outputs = self._rolling_origin_cv(X, train)
        cv_y = (
            np.concatenate([item["y"] for item in cv_outputs], axis=0)
            if cv_outputs else np.empty((0, X.shape[1]), dtype=np.float32)
        )
        cv_base = (
            np.concatenate([item["persistence"] for item in cv_outputs], axis=0)
            if cv_outputs else np.empty((0, X.shape[1]), dtype=np.float32)
        )
        cv_candidates = {
            name: (
                np.concatenate([item["candidates"][name] for item in cv_outputs], axis=0)
                if cv_outputs else np.empty((0, X.shape[1]), dtype=np.float32)
            )
            for name in ("residual_mlp", "ridge_residual")
        }
        fold_skill_arrays: dict[str, list[np.ndarray]] = {
            name: [] for name in cv_candidates
        }
        for item in cv_outputs:
            base_rmse_fold = self._feature_rmse(item["y"], item["persistence"])
            for name, prediction in item["candidates"].items():
                model_rmse_fold = self._feature_rmse(item["y"], prediction)
                skills = np.asarray([
                    self._skill(float(model_rmse_fold[j]), float(base_rmse_fold[j]))
                    if np.isfinite(model_rmse_fold[j]) and np.isfinite(base_rmse_fold[j])
                    else np.nan
                    for j in range(X.shape[1])
                ], dtype=float)
                fold_skill_arrays[name].append(skills)

        # Fit final candidates once on the full training partition. These models
        # produce validation/test predictions after routing has been chosen by CV.
        full_fit = self._fit_candidate_models(X, train, random_state_offset=0)
        if full_fit is None:
            return {
                "enabled": True,
                "status": "pending_data",
                "reason": "too_few_training_sequences",
            }
        Xtr = full_fit["X_fit"]
        Ytr = full_fit["Y_fit"]
        train_target_indices = full_fit["train_target_indices"]
        self.x_scaler = full_fit["x_scaler"]
        self.y_scaler = full_fit["y_scaler"]
        self.model = full_fit["mlp"]
        self.ridge_model = full_fit["ridge"]

        val_ids, val_y, val_candidates, val_base = self._predict_with_models(
            X, validation, full_fit
        )
        test_ids, test_y, test_candidates, test_base = self._predict_with_models(
            X, test, full_fit
        )
        if len(val_y) == 0 or len(test_y) == 0:
            return {
                "enabled": True,
                "status": "pending_data",
                "reason": "no_valid_validation_or_test_targets_after_lookback",
            }

        selected_names, feature_routes = self._choose_feature_routes_from_candidates(
            y_validation=cv_y,
            candidates_validation=cv_candidates,
            persistence_validation=cv_base,
            minimum_validation_skill=self.minimum_validation_skill,
            feature_names=target_cols,
            candidate_fold_skills=fold_skill_arrays,
            minimum_fold_passes=self.minimum_cv_fold_passes,
            selection_partition="train_rolling_origin_cv",
        )
        selected_val = self._apply_routes(val_candidates, val_base, selected_names)
        selected_test = self._apply_routes(test_candidates, test_base, selected_names)

        val_baseline_metrics = self._metrics(val_y, val_base)
        test_baseline_metrics = self._metrics(test_y, test_base)
        selected_val_metrics = self._metrics(val_y, selected_val)
        selected_test_metrics = self._metrics(test_y, selected_test)

        candidate_metrics: dict[str, dict[str, Any]] = {}
        cv_baseline_metrics = self._metrics(cv_y, cv_base)
        for name in val_candidates:
            val_metrics = self._metrics(val_y, val_candidates[name])
            test_metrics = self._metrics(test_y, test_candidates[name])
            cv_metrics = self._metrics(cv_y, cv_candidates[name])
            candidate_metrics[name] = {
                "selection_cv": cv_metrics,
                "selection_cv_rmse_skill_vs_persistence": self._skill_from_metrics(
                    cv_metrics, cv_baseline_metrics
                ),
                "validation": val_metrics,
                "test": test_metrics,
                "validation_rmse_skill_vs_persistence": self._skill_from_metrics(
                    val_metrics, val_baseline_metrics
                ),
                "test_rmse_skill_vs_persistence": self._skill_from_metrics(
                    test_metrics, test_baseline_metrics
                ),
            }

        candidate_count = sum(name != "persistence" for name in selected_names)
        fallback_count = len(selected_names) - candidate_count
        route_counts = {
            name: int(selected_names.count(name))
            for name in ("residual_mlp", "ridge_residual", "persistence")
        }
        candidate_test_skills = [
            value["test_rmse_skill_vs_persistence"]
            for value in candidate_metrics.values()
        ]
        finite_candidate_skills = [v for v in candidate_test_skills if v is not None and np.isfinite(v)]

        selected_skill_val = self._skill_from_metrics(selected_val_metrics, val_baseline_metrics)
        selected_skill_test = self._skill_from_metrics(selected_test_metrics, test_baseline_metrics)
        from app.research.integrated_quality import moving_block_bootstrap_skill
        skill_ci = moving_block_bootstrap_skill(
            test_y, selected_test, test_base,
            n_bootstrap=int(self.config.get("bootstrap_samples", 2000)),
            block_length=self.config.get("bootstrap_block_length"),
            seed=int(self.config.get("bootstrap_seed", self.random_state)),
        )
        unseen_attested = bool(self.config.get("confirmatory_unseen_holdout", False))
        skill_ci["confirmatory_unseen_holdout_attested"] = unseen_attested
        skill_ci["confirmatory_gate_pass"] = bool(unseen_attested and skill_ci.get("skill_gate_pass"))
        skill_ci["gate_note"] = (
            "CI lower endpoint must exceed zero. This is a development gate unless the protocol "
            "was frozen and the dataset hash was consumed exactly once by the confirmatory runner."
        )
        skill_ci["development_skill_gate_status"] = (
            "PASS" if skill_ci.get("skill_gate_pass") is True
            else ("FAIL" if skill_ci.get("status") == "complete_descriptive" else "BLOCKED")
        )
        skill_ci["confirmatory_skill_gate_status"] = (
            "PASS" if skill_ci.get("confirmatory_gate_pass") is True
            else ("FAIL" if unseen_attested and skill_ci.get("status") == "complete_descriptive" else "BLOCKED_NOT_CONFIRMED")
        )
        mlp_val = candidate_metrics["residual_mlp"]["validation"]
        mlp_test = candidate_metrics["residual_mlp"]["test"]
        report = {
            "schema_version": 4,
            "enabled": True,
            "status": "complete",
            "quality_status": (
                "hybrid_candidate_and_persistence" if candidate_count > 0
                else "persistence_fallback_only"
            ),
            "model": "rolling_origin_cv_gated_mlp_or_ridge_residual_feature_surrogate",
            "lookback": self.lookback,
            "target_features": target_cols,
            "train_sequences": int(len(Xtr)),
            "train_target_indices": [int(i) for i in train_target_indices],
            # Backward-compatible metric fields retain the raw MLP candidate.
            "validation": mlp_val,
            "test": mlp_test,
            "persistence_baseline": {
                "validation": val_baseline_metrics,
                "test": test_baseline_metrics,
            },
            "validation_rmse_skill_vs_persistence": candidate_metrics["residual_mlp"]["validation_rmse_skill_vs_persistence"],
            "test_rmse_skill_vs_persistence": candidate_metrics["residual_mlp"]["test_rmse_skill_vs_persistence"],
            "selected_test_skill_moving_block_bootstrap_ci": skill_ci,
            "candidate_model": {
                "name": "residual_mlp",
                "target": "next_feature_state_minus_previous_observed_state",
                "internal_random_early_stopping": False,
                "validation": mlp_val,
                "test": mlp_test,
                "validation_rmse_skill_vs_persistence": candidate_metrics["residual_mlp"]["validation_rmse_skill_vs_persistence"],
                "test_rmse_skill_vs_persistence": candidate_metrics["residual_mlp"]["test_rmse_skill_vs_persistence"],
            },
            "candidate_models": candidate_metrics,
            "ridge_config": {"alpha": self.ridge_alpha, "standardized_inputs_and_targets": True},
            "selection_cv": {
                "method": "expanding_window_rolling_origin_within_training_partition",
                "requested_folds": self.selection_cv_folds,
                "completed_folds": len(cv_outputs),
                "minimum_training_fraction": self.cv_min_train_fraction,
                "minimum_skill_per_qualifying_fold": self.minimum_validation_skill,
                "minimum_qualifying_folds": self.minimum_cv_fold_passes,
                "selection_used_validation_partition": False,
                "selection_used_test_partition": False,
                "folds": [
                    {key: value for key, value in item.items()
                     if key not in {"target_ids", "y", "persistence", "candidates"}}
                    for item in cv_outputs
                ],
                "persistence_baseline": cv_baseline_metrics,
                "candidate_models": {
                    name: {
                        "out_of_fold_metrics": self._metrics(cv_y, cv_candidates[name]),
                        "out_of_fold_rmse_skill_vs_persistence": self._skill_from_metrics(
                            self._metrics(cv_y, cv_candidates[name]), cv_baseline_metrics
                        ),
                    }
                    for name in cv_candidates
                },
                "status": "complete" if len(cv_outputs) >= 2 else "insufficient_folds_persistence_fallback",
            },
            "selected_forecast": {
                "name": "per_feature_rolling_origin_cv_gated_ridge_or_mlp_residual_with_persistence_fallback",
                "minimum_validation_skill": self.minimum_validation_skill,
                "minimum_cv_fold_passes": self.minimum_cv_fold_passes,
                "validation": selected_val_metrics,
                "test": selected_test_metrics,
                "validation_rmse_skill_vs_persistence": selected_skill_val,
                "test_rmse_skill_vs_persistence": selected_skill_test,
                "test_skill_moving_block_bootstrap_ci": skill_ci,
                "validation_metrics_are_selection_biased": False,
                "selection_partition": "train_rolling_origin_cv",
                "test_partition_used_for_fit_or_model_selection": False,
                "selected_candidate_feature_count": candidate_count,
                "persistence_fallback_feature_count": fallback_count,
                "selected_forecaster_counts": route_counts,
                "feature_routes": feature_routes,
            },
            "exact_graph_reconstruction": False,
            "interpretation": (
                "next-window feature-state surrogate; selects per-feature residual MLP or "
                "regularized Ridge using expanding-window out-of-fold predictions inside "
                "the training partition, requiring pooled and fold-consistency skill guards, "
                "and falls back to persistence otherwise; not a graph-topology twin"
            ),
            "training_indices_restricted_to_training_partition": True,
            "test_partition_used_for_fit_or_model_selection": False,
            "internal_random_early_stopping": False,
            "test_evaluation_status": "confirmatory_holdout_run" if bool(self.config.get("confirmatory_unseen_holdout", False)) else "diagnostic_after_prior_test_inspection",
            "model_selection_method": "training_only_expanding_window_rolling_origin_cv",
        }
        artifact_manager.write_json("twin_surrogate.json", report, "twin")

        frame_window_ids = (
            feature_df["window_id"].to_numpy()
            if "window_id" in feature_df.columns else np.arange(n_rows)
        )
        # Construct all columns together to avoid pandas fragmentation from
        # repeated DataFrame column insertion.
        output_columns: dict[str, np.ndarray] = {
            "window_id": frame_window_ids[test_ids]
        }
        for col_idx, col in enumerate(target_cols):
            output_columns[f"true_{col}"] = test_y[:, col_idx]
            output_columns[f"pred_{col}"] = test_candidates["residual_mlp"][:, col_idx]
            output_columns[f"candidate_pred_{col}"] = test_candidates["residual_mlp"][:, col_idx]
            output_columns[f"ridge_pred_{col}"] = test_candidates["ridge_residual"][:, col_idx]
            output_columns[f"persistence_{col}"] = test_base[:, col_idx]
            output_columns[f"selected_{col}"] = selected_test[:, col_idx]
        out = pd.DataFrame(output_columns)
        artifact_manager.write_dataframe("twin_test_predictions.csv", out, "twin")
        return report


def _validate_splits(
    n_rows: int, train: np.ndarray, validation: np.ndarray, test: np.ndarray
) -> None:
    for name, values in (("train", train), ("validation", validation), ("test", test)):
        if values.ndim != 1 or len(values) == 0:
            raise ValueError(f"{name} indices must be a non-empty one-dimensional array")
        if np.any(values < 0) or np.any(values >= n_rows):
            raise ValueError(f"{name} indices outside feature frame bounds")
        if len(set(values.tolist())) != len(values):
            raise ValueError(f"{name} indices contain duplicates")
    sets = [set(train.tolist()), set(validation.tolist()), set(test.tolist())]
    if sets[0] & sets[1] or sets[0] & sets[2] or sets[1] & sets[2]:
        raise ValueError("train, validation, and test indices must be disjoint")
    if max(train) >= min(validation) or max(validation) >= min(test):
        raise ValueError("twin surrogate requires chronological train < validation < test partitions")
