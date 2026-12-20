"""Compare the previous action learner with nested-calibrated ridge ensembles."""
from __future__ import annotations

import argparse
import json
import sqlite3
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "App"))

import numpy as np
from core.action import get_action_catalog, select_action_labels
from core.action_learning import fit_action_ensemble
from core.config import CACHE_DIR
from core.recognition import prefer_vlm
from core.training import (TaskHead, TrainingAdapter, TrainingStore, _normalize_rows,
                           _gate_alpha, _blend_with_embedding)


def read_cached_predictions(records, catalog):
    path = (CACHE_DIR / "themes_v1.db").resolve()
    entries = {}
    if not path.is_file():
        return entries
    with sqlite3.connect(f"file:{path.as_posix()}?mode=ro", uri=True) as database:
        for i, record in enumerate(records):
            row = database.execute("SELECT value FROM kv WHERE key=?", (record.get("key", ""),)).fetchone()
            if row is None:
                continue
            entry = json.loads(row[0])
            if (catalog.signature in str(entry.get("action_sig", ""))
                    and len(entry.get("action_probs", [])) == len(catalog.ids) + 1):
                entries[i] = entry
    return entries


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path("Tools/action_precision_report.json"))
    args = parser.parse_args()
    store = TrainingStore()
    records, vectors = store.load()
    x = _normalize_rows(vectors)
    # Original keys identify historical classifier outputs; load() may migrate keys.
    raw = json.loads(store.examples_path.read_text(encoding="utf-8"))
    raw = raw.get("examples", []) if isinstance(raw, dict) else raw
    catalog = get_action_catalog()
    entries = read_cached_predictions(raw, catalog)
    groups = np.asarray([str(Path(r.get("path") or r.get("rel") or "").parent) for r in records])
    labels = [str(r.get("action") or "unknown") for r in records]
    classes = sorted(set(labels))
    if len(set(groups)) < 2:
        raise ValueError("Нужны примеры как минимум из двух папок для этой проверки")
    truth, cached_truth = [], []
    predicted = {"previous": [], "updated": []}
    replay = {"previous": [], "updated": []}
    top3 = {"previous": [], "updated": []}
    folds = []
    all_ids = tuple(catalog.ids) + ("unknown",)
    for number, group in enumerate(sorted(set(groups)), 1):
        train, validation = np.flatnonzero(groups != group), np.flatnonzero(groups == group)
        present = tuple(c for c in classes if any(labels[i] == c for i in train))
        y = np.asarray([present.index(labels[i]) for i in train])
        weights, bias = store._train_head(x[train], list(y), present)
        previous = TaskHead(present, weights, bias, x[train], y, .5)
        ensemble = fit_action_ensemble(x[train], y, len(present), list(groups[train]))
        updated = TaskHead(present, weights, bias, x[train], y, 0., ensemble)
        folds.append({"fold": number, "train": len(train), "validation": len(validation),
                      "temperatures": ensemble.temperatures.tolist() if ensemble else []})
        for i in validation:
            truth.append(labels[i])
            if i in entries:
                cached_truth.append(labels[i])
            for name, head in (("previous", previous), ("updated", updated)):
                probs = head.predict(x[i])
                predicted[name].append(present[int(np.argmax(probs))])
                top3[name].append(labels[i] in [present[j] for j in np.argsort(probs)[-3:]])
                if i not in entries:
                    continue
                entry = entries[i]
                adapter = TrainingAdapter("benchmark", x.shape[1], action=head)
                base = np.asarray(entry["action_probs"], dtype=np.float32)
                combined = _blend_with_embedding(adapter, "action", x[i], base, all_ids)
                combined = base if combined is None else combined
                action, confidence, _ = select_action_labels(combined, all_ids, entry.get("action_branch", "clip_all"))
                vlm, vlm_confidence = str(entry.get("vlm_action") or "unknown"), float(entry.get("vlm_confidence", 0.) or 0.)
                if vlm in catalog.ids and prefer_vlm(action, confidence, vlm_confidence, _gate_alpha(x[i], head.support)):
                    action = vlm
                replay[name].append(action)
    summary = {}
    for name in predicted:
        metrics = store._classification_metrics(truth, predicted[name], classes)
        summary[name] = {k: metrics[k] for k in ("accuracy", "macro_f1")}
        summary[name]["top3_accuracy"] = round(float(np.mean(top3[name])), 3)
    cached = {}
    for name in replay:
        if cached_truth:
            metrics = store._classification_metrics(cached_truth, replay[name], classes)
            cached[name] = {k: metrics[k] for k in ("accuracy", "macro_f1")}
            cached[name]["unknown_predictions"] = replay[name].count("unknown")
    report = {"examples": len(records), "folders": len(set(groups)), "adapter": summary,
              "historical_prediction_replay": {"examples": len(cached_truth), "metrics": cached},
              "validation": "leave_one_folder_out; temperatures fitted only on inner training-folder folds",
              "manual_label_overrides": "disabled in validation",
              "note": "Architecture was explored on this corpus. This is not an independent test-set score. Cached replay uses historical neural predictions, not a fresh full-model run.",
              "folds": folds}
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "folds"}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
