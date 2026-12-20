"""Small calibrated action ensemble; all tuning uses training folds only."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.linalg import solve

RECIPES = ((False, .1), (False, 1.), (True, .1), (True, 1.))
TEMPERATURES = (.02, .05, .1, .2, .5, 1.)


def _normalize(x):
    x = np.asarray(x, dtype=np.float32)
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-9)


def _softmax(logits):
    logits = np.asarray(logits, dtype=np.float64)
    logits -= logits.max(axis=1, keepdims=True)
    probabilities = np.exp(logits)
    return (probabilities / probabilities.sum(axis=1, keepdims=True)).astype(np.float32)


def validation_splits(labels, groups=None, max_folds=8):
    labels = np.asarray(labels)
    unique = sorted(set(groups)) if groups is not None else []
    folds = np.zeros(len(labels), dtype=np.int32)
    if len(unique) >= 2:
        count = min(max_folds, len(unique))
        positions = {g: np.flatnonzero(np.asarray(groups) == g) for g in unique}
        sizes = np.zeros(count, dtype=np.int64)
        for group in sorted(unique, key=lambda g: (-len(positions[g]), g)):
            fold = int(np.argmin(sizes))
            folds[positions[group]] = fold
            sizes[fold] += len(positions[group])
    else:
        count = min(5, len(labels))
        rng = np.random.default_rng(42)
        for label in np.unique(labels):
            indices = rng.permutation(np.flatnonzero(labels == label))
            folds[indices] = np.arange(len(indices)) % max(1, count)
    for fold in range(count):
        train, validation = np.flatnonzero(folds != fold), np.flatnonzero(folds == fold)
        if len(train) and len(validation):
            yield train, validation


def _fit(x, labels, classes, centered, regularization):
    center = x.mean(axis=0) if centered else np.zeros(x.shape[1], dtype=np.float32)
    features = _normalize(x - center)
    targets = np.eye(classes, dtype=np.float64)[labels]
    n, dimension = features.shape
    if n <= dimension:
        gram = features @ features.T + regularization * np.eye(n)
        coefficients = solve(gram, targets, assume_a="pos")
        weights = coefficients.T @ features
    else:
        gram = features.T @ features + regularization * np.eye(dimension)
        weights = solve(gram, features.T @ targets, assume_a="pos").T
    return weights.astype(np.float32), center.astype(np.float32)


def _scores(x, weights, center, supported):
    logits = _normalize(x - center) @ weights.T
    logits[:, ~supported] = -1e6
    return logits


@dataclass
class ActionEnsemble:
    weights: np.ndarray  # (models, classes, features)
    centers: np.ndarray
    temperatures: np.ndarray
    supported: np.ndarray

    def predict_batch(self, embeddings):
        x = _normalize(embeddings)
        probabilities = [_softmax(_scores(x, w, center, self.supported) / temperature)
                         for w, center, temperature in zip(self.weights, self.centers, self.temperatures)]
        return np.mean(probabilities, axis=0, dtype=np.float32)

    def payload(self, prefix):
        return {f"{prefix}_ensemble_W": self.weights,
                f"{prefix}_ensemble_centers": self.centers,
                f"{prefix}_ensemble_temperatures": self.temperatures,
                f"{prefix}_ensemble_supported": self.supported}

    @classmethod
    def read(cls, data, prefix, classes, dimension):
        if f"{prefix}_ensemble_W" not in data:
            return None
        w = np.asarray(data[f"{prefix}_ensemble_W"], dtype=np.float32)
        centers = np.asarray(data[f"{prefix}_ensemble_centers"], dtype=np.float32)
        temperatures = np.asarray(data[f"{prefix}_ensemble_temperatures"], dtype=np.float32)
        supported = np.asarray(data[f"{prefix}_ensemble_supported"], dtype=bool)
        if (w.ndim != 3 or w.shape[1:] != (classes, dimension) or len(w) == 0
                or centers.shape != (len(w), dimension) or temperatures.shape != (len(w),)
                or supported.shape != (classes,) or not supported.any()
                or not np.isfinite(w).all() or not np.isfinite(centers).all()
                or not np.isfinite(temperatures).all() or np.any(temperatures <= 0)):
            raise ValueError("Invalid action ensemble")
        return cls(w, centers, temperatures, supported)


def fit_action_ensemble(embeddings, labels, classes, groups=None):
    x, y = _normalize(embeddings), np.asarray(labels, dtype=np.int64)
    if len(x) < 8 or len(np.unique(y)) < 2:
        return None  # Retain the existing small-sample learner.
    if x.ndim != 2 or len(y) != len(x) or not np.isfinite(x).all():
        raise ValueError("Invalid action training features")
    if groups is not None and len(groups) != len(y):
        raise ValueError("Invalid action training groups")
    if np.any(y < 0) or np.any(y >= classes):
        raise ValueError("Invalid action training labels")
    supported = np.bincount(y, minlength=classes) > 0
    splits = list(validation_splits(y, groups))
    models, centers, temperatures = [], [], []
    for centered, regularization in RECIPES:
        held_scores, held_labels = [], []
        for train, validation in splits:
            inner_supported = np.bincount(y[train], minlength=classes) > 0
            weights, center = _fit(x[train], y[train], classes, centered, regularization)
            usable = validation[inner_supported[y[validation]]]
            if len(usable):
                held_scores.append(_scores(x[usable], weights, center, inner_supported))
                held_labels.extend(y[usable].tolist())
        temperature = .2
        if len(held_labels) >= 4 and len(set(held_labels)) >= 2:
            scores, truth = np.concatenate(held_scores), np.asarray(held_labels)
            losses = [-np.log(np.maximum(_softmax(scores / t)[np.arange(len(truth)), truth], 1e-12)).mean()
                      for t in TEMPERATURES]
            temperature = TEMPERATURES[int(np.argmin(losses))]
        weights, center = _fit(x, y, classes, centered, regularization)
        models.append(weights)
        centers.append(center)
        temperatures.append(temperature)
    return ActionEnsemble(np.asarray(models), np.asarray(centers),
                          np.asarray(temperatures, dtype=np.float32), supported)
