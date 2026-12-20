"""Read-only comparison on saved labels with whole folders held out."""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "App"))

from core.training import TrainingStore, _normalize_rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    store = TrainingStore()
    records, vectors = store.load()
    vectors = _normalize_rows(vectors)
    groups = [str(Path(r.get("path") or r.get("rel") or "").parent) for r in records]
    report = {"examples": len(records), "folders": len(set(groups)),
              "validation": "leave_one_folder_out", "tasks": {},
              "note": "Adapter-only cross-validation on existing labels; not a full-pipeline or independent test-set score."}
    for task, field in (("style", "style"), ("action", "action"), ("nsfw", "nsfw"), ("view", "view")):
        labels = [(i, ("nsfw" if r.get("nsfw") else "normal") if task == "nsfw"
                   else str(r.get(field) or "")) for i, r in enumerate(records)]
        labels = [(i, label) for i, label in labels if label]
        classes = sorted({label for _, label in labels})
        baseline = store._evaluate_task(vectors, labels, classes, folds=max(2, len(set(groups))), groups=groups)
        updated = store._evaluate_task(vectors, labels, classes, folds=max(2, len(set(groups))), groups=groups, task_name=task)
        report["tasks"][task] = {
            "examples": len(labels), "class_counts": dict(Counter(label for _, label in labels)),
            "before": {k: baseline[k] for k in ("accuracy", "macro_f1")},
            "after": {k: updated[k] for k in ("accuracy", "macro_f1")},
        }
    text = json.dumps(report, indent=2, ensure_ascii=False)
    if args.output:
        args.output.write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
