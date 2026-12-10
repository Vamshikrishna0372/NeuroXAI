"""Binary Grey Wolf Optimization (GWO) feature selector over 512-D fusion embeddings.

Fitness function:
    Fitness = 0.92 * (1 - ValAccuracy) + 0.08 * (SelectedFeatures / 512)

Wolf leadership hierarchy (Alpha, Beta, Delta) updates continuous positions with
linearly decreasing control parameter a in [2, 0] and maps positions to binary
feature masks via sigmoid transfer: 1 / (1 + exp(-x)) > 0.5.
"""

from __future__ import annotations

import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

DEFAULT_GWO_WOLVES: int = 12
DEFAULT_GWO_ITERS: int = 20
DEFAULT_SEED: int = 42


@dataclass(frozen=True)
class GWOResult:
    """Outputs of binary Grey Wolf Optimization and post-GWO classifier fit."""

    mask: np.ndarray
    selected_count: int
    total_features: int
    best_fitness: float
    val_accuracy: float
    classifier: Pipeline
    convergence_history: List[Dict[str, Any]]


def _sigmoid_to_mask(position: np.ndarray) -> np.ndarray:
    """Convert continuous wolf position vector to a non-empty boolean mask."""
    clipped = np.clip(position, -6.0, 6.0)
    probs = 1.0 / (1.0 + np.exp(-clipped))
    mask = probs > 0.5
    if not np.any(mask):
        mask[int(np.argmax(clipped))] = True
    return mask.astype(bool)


def _build_classifier(seed: int = DEFAULT_SEED, max_iter: int = 500) -> Pipeline:
    """Build a regularized StandardScaler + LogisticRegression classifier pipeline."""
    return Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            (
                "clf",
                LogisticRegression(
                    C=1.0,
                    max_iter=max_iter,
                    random_state=seed,
                ),
            ),
        ]
    )


def _evaluate_mask(
    mask: np.ndarray,
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    total_features: int,
    seed: int,
) -> Tuple[float, float]:
    """Evaluate a binary feature mask and return (fitness, val_accuracy)."""
    selected_count = int(mask.sum())
    clf = _build_classifier(seed=seed, max_iter=300)
    clf.fit(x_train[:, mask], y_train)
    val_preds = clf.predict(x_val[:, mask])
    val_acc = float(accuracy_score(y_val, val_preds))
    fitness = 0.92 * (1.0 - val_acc) + 0.08 * (selected_count / float(total_features))
    return float(fitness), val_acc


def run_gwo_feature_selection(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    n_wolves: int = DEFAULT_GWO_WOLVES,
    max_iter: int = DEFAULT_GWO_ITERS,
    seed: int = DEFAULT_SEED,
) -> GWOResult:
    """Execute binary GWO over fusion features and fit the final masked classifier."""
    if x_train.ndim != 2 or x_val.ndim != 2:
        raise ValueError("Expected 2D feature matrices for train and validation splits.")
    if x_train.shape[1] != x_val.shape[1]:
        raise ValueError("Train and validation feature dimensions must match.")
    if n_wolves < 3:
        raise ValueError(f"GWO requires at least 3 wolves (alpha/beta/delta), got {n_wolves}.")
    if max_iter < 1:
        raise ValueError(f"max_iter must be >= 1, got {max_iter}.")

    n_features = int(x_train.shape[1])
    rng = np.random.default_rng(seed)

    # Initialize continuous wolf positions with mild compactness bias (~35-45% active)
    positions = rng.uniform(low=-2.2, high=1.4, size=(n_wolves, n_features)).astype(np.float64)

    alpha_pos = np.zeros(n_features, dtype=np.float64)
    alpha_mask = np.ones(n_features, dtype=bool)
    alpha_fitness = float("inf")
    alpha_val_acc = 0.0

    beta_pos = np.zeros(n_features, dtype=np.float64)
    beta_fitness = float("inf")

    delta_pos = np.zeros(n_features, dtype=np.float64)
    delta_fitness = float("inf")

    convergence_history: List[Dict[str, Any]] = []
    fitness_cache: Dict[bytes, Tuple[float, float]] = {}

    def _eval_cached(mask: np.ndarray) -> Tuple[float, float]:
        key = np.packbits(mask).tobytes()
        cached = fitness_cache.get(key)
        if cached is not None:
            return cached
        res = _evaluate_mask(
            mask=mask,
            x_train=x_train,
            y_train=y_train,
            x_val=x_val,
            y_val=y_val,
            total_features=n_features,
            seed=seed,
        )
        fitness_cache[key] = res
        return res

    for iteration in range(max_iter):
        for i in range(n_wolves):
            mask = _sigmoid_to_mask(positions[i])
            fitness, val_acc = _eval_cached(mask)

            if fitness < alpha_fitness:
                delta_fitness = beta_fitness
                delta_pos = beta_pos.copy()
                beta_fitness = alpha_fitness
                beta_pos = alpha_pos.copy()
                alpha_fitness = fitness
                alpha_pos = positions[i].copy()
                alpha_mask = mask.copy()
                alpha_val_acc = val_acc
            elif fitness < beta_fitness:
                delta_fitness = beta_fitness
                delta_pos = beta_pos.copy()
                beta_fitness = fitness
                beta_pos = positions[i].copy()
            elif fitness < delta_fitness:
                delta_fitness = fitness
                delta_pos = positions[i].copy()

        a = 2.0 * (1.0 - (iteration / float(max_iter)))

        convergence_history.append(
            {
                "iteration": iteration + 1,
                "best_fitness": round(float(alpha_fitness), 6),
                "val_accuracy": round(float(alpha_val_acc), 6),
                "selected_features": int(alpha_mask.sum()),
                "a": round(float(a), 4),
            }
        )

        # Update wolf positions guided by Alpha, Beta, Delta leaders
        for i in range(n_wolves):
            r1 = rng.random(size=(3, n_features))
            r2 = rng.random(size=(3, n_features))
            A = 2.0 * a * r1 - a
            C = 2.0 * r2

            leaders = np.stack([alpha_pos, beta_pos, delta_pos], axis=0)
            D = np.abs(C * leaders - positions[i][None, :])
            X_leaders = leaders - A * D
            positions[i] = np.clip(X_leaders.mean(axis=0), -6.0, 6.0)

    # Fit final regularized post-GWO classifier on the best feature subset
    final_classifier = _build_classifier(seed=seed, max_iter=1000)
    final_classifier.fit(x_train[:, alpha_mask], y_train)
    final_val_acc = float(accuracy_score(y_val, final_classifier.predict(x_val[:, alpha_mask])))
    final_fitness = 0.92 * (1.0 - final_val_acc) + 0.08 * (
        int(alpha_mask.sum()) / float(n_features)
    )

    return GWOResult(
        mask=alpha_mask,
        selected_count=int(alpha_mask.sum()),
        total_features=n_features,
        best_fitness=float(final_fitness),
        val_accuracy=final_val_acc,
        classifier=final_classifier,
        convergence_history=convergence_history,
    )


def save_gwo_artifacts(
    gwo_result: GWOResult,
    output_dir: str | Path,
) -> Tuple[Path, Path]:
    """Persist ``gwo_mask.npy`` and ``gwo_classifier.pkl`` into ``output_dir``."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    mask_path = out_dir / "gwo_mask.npy"
    clf_path = out_dir / "gwo_classifier.pkl"

    np.save(str(mask_path), gwo_result.mask.astype(bool))
    with clf_path.open("wb") as f:
        pickle.dump(gwo_result.classifier, f, protocol=pickle.HIGHEST_PROTOCOL)

    return mask_path, clf_path


def load_gwo_artifacts(artifacts_dir: str | Path) -> Tuple[np.ndarray, Pipeline]:
    """Load persisted ``gwo_mask.npy`` and ``gwo_classifier.pkl``."""
    art_dir = Path(artifacts_dir)
    mask = np.load(str(art_dir / "gwo_mask.npy")).astype(bool)
    with (art_dir / "gwo_classifier.pkl").open("rb") as f:
        classifier = pickle.load(f)
    return mask, classifier
