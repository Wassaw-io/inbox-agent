"""Score a recorded run against the hand labels in data/emails.csv.

    python src/evaluate.py runs/inbox_run.json
"""
import json
import pathlib
import statistics
import sys
from collections import Counter

CATS = ["urgent", "deadline", "routine", "informational", "personal", "spam"]
CRITICAL = {"urgent", "deadline"}


def summarize(path):
    run = json.loads(pathlib.Path(path).read_text())
    E = run["emails"]
    n = len(E)
    correct = sum(e["label"] == e["category"] for e in E)
    confusion = {a: {b: 0 for b in CATS} for a in CATS}
    for e in E:
        confusion[e["label"]][e["category"]] += 1
    crit_true = [e for e in E if e["label"] in CRITICAL]
    crit_pred = [e for e in E if e["category"] in CRITICAL]
    drafted = [e for e in E if e.get("draft")]
    judged = [e["judge"] for e in drafted if isinstance(e.get("judge"), dict) and "faithful" in e["judge"]]
    calls = run.get("calls", [])
    return {
        "emails": n,
        "accuracy": correct / n,
        "critical_recall": sum(e["category"] in CRITICAL for e in crit_true) / max(1, len(crit_true)),
        "critical_precision": sum(e["label"] in CRITICAL for e in crit_pred) / max(1, len(crit_pred)),
        "missed_critical": [e["subject"] for e in crit_true if e["category"] not in CRITICAL],
        "drafts": len(drafted),
        "passed_first_try": sum(e["attempts"] == 1 and e["status"] == "passed" for e in drafted),
        "passed_after_fix": sum(e["attempts"] > 1 and e["status"] == "passed" for e in drafted),
        "flagged_for_owner": sum(e["status"] == "flagged_for_owner" for e in drafted),
        "judge_means": {k: statistics.mean(j[k] for j in judged) for k in ("faithful", "actionable", "tone")} if judged else {},
        "median_seconds_per_email": statistics.median(e["seconds"] for e in E),
        "model_calls": len(calls),
        "tokens": {"input": sum(c["input_tokens"] for c in calls), "output": sum(c["output_tokens"] for c in calls)},
        "confusion": confusion,
        "label_counts": dict(Counter(e["label"] for e in E)),
    }


if __name__ == "__main__":
    print(json.dumps(summarize(sys.argv[1] if len(sys.argv) > 1 else "runs/inbox_run.json"), indent=2))
