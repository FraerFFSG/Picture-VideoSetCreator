from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "App"))

import numpy as np
from core.action_learning import ActionEnsemble, fit_action_ensemble, validation_splits
from core.training import TrainingStore, TaskHead, _read_adapter_file
from core.action import action_cache_signature, ACTION_PIPELINE_VERSION, ACTION_CACHE_VERSION


class ActionLearningTests(unittest.TestCase):
    def samples(self):
        rng = np.random.default_rng(28)
        x = rng.normal(size=(24, 8)).astype(np.float32)
        labels = np.tile([0, 1, 2], 8)
        x[np.arange(24), labels] += 3.
        return x, labels, [f"folder-{i // 6}" for i in range(24)]

    def test_folders_never_cross_calibration_splits(self):
        x, labels, groups = self.samples()
        splits = list(validation_splits(labels, groups))
        self.assertEqual(len(splits), 4)
        validation = []
        for train, held in splits:
            self.assertFalse(set(groups[i] for i in train) & set(groups[i] for i in held))
            validation.extend(held.tolist())
        self.assertEqual(sorted(validation), list(range(len(x))))

    def test_prediction_is_deterministic_and_normalized(self):
        x, labels, groups = self.samples()
        first = fit_action_ensemble(x, labels, 3, groups)
        second = fit_action_ensemble(x, labels, 3, groups)
        probs = first.predict_batch(x)
        self.assertEqual(first.weights.shape, (4, 3, 8))
        self.assertTrue(np.isfinite(probs).all())
        np.testing.assert_allclose(probs.sum(1), 1., atol=1e-6)
        np.testing.assert_allclose(probs, second.predict_batch(x), atol=1e-7)

    def test_absent_classes_do_not_receive_model_votes(self):
        x, labels, groups = self.samples()
        model = fit_action_ensemble(x, labels, 4, groups)
        self.assertFalse(model.supported[3])
        np.testing.assert_array_equal(model.predict_batch(x)[:, 3], 0.)

    def test_small_datasets_retain_previous_learner(self):
        self.assertIsNone(fit_action_ensemble(np.eye(4), [0, 1, 0, 1], 2))
        self.assertIsNone(fit_action_ensemble(np.eye(8), [0] * 8, 2))

    def test_serialization_roundtrip(self):
        x, labels, groups = self.samples()
        model = fit_action_ensemble(x, labels, 3, groups)
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "adapter.npz"
            data = {"model_tag": "test", "dim": 8, "updated": 1.,
                    "action_classes": np.array(["a", "b", "c"]),
                    "action_W": model.weights[0] / model.temperatures[0], "action_b": np.zeros(3),
                    "action_support": x, "action_support_labels": labels, "action_neighbor_weight": 0.}
            data.update(model.payload("action"))
            np.savez(path, **data)
            restored = _read_adapter_file(path)
            self.assertIsNotNone(restored.action.ensemble)
            np.testing.assert_allclose(restored.action.predict_batch(x), model.predict_batch(x), atol=1e-6)

    def test_invalid_calibration_is_rejected(self):
        x, labels, groups = self.samples()
        model = fit_action_ensemble(x, labels, 3, groups)
        data = model.payload("action")
        data["action_ensemble_temperatures"] = np.zeros(4)
        with self.assertRaises(ValueError):
            ActionEnsemble.read(data, "action", 3, 8)

    def test_outer_validation_never_enters_action_fitting(self):
        store = TrainingStore()
        x = np.eye(4, dtype=np.float32)
        fitted = []

        def fit(features, labels, classes, groups):
            fitted.append((np.argmax(features, axis=1).tolist(), list(groups)))
            return None

        with patch("core.training.fit_action_ensemble", side_effect=fit):
            store._evaluate_task(x, [(0, "a"), (1, "b"), (2, "a"), (3, "b")],
                                 ["a", "b"], groups=["one", "one", "two", "two"], task_name="action")
        self.assertEqual(sorted(indices for indices, _ in fitted), [[0, 1], [2, 3]])
        for _, groups in fitted:
            self.assertEqual(len(set(groups)), 1)

    def test_action_signature_includes_effective_versions(self):
        self.assertIn(f"v{ACTION_PIPELINE_VERSION}.{ACTION_CACHE_VERSION}", action_cache_signature("test"))


if __name__ == "__main__":
    unittest.main(verbosity=2)
