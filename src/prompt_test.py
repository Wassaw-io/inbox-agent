"""Test prompt strategies for the classifier before shipping one.

Three versions of the same instruction, each run three times on the labelled
emails: category names only, names with written rules, and rules plus one worked
example per category.  The examples are taken out of the test set, so every
strategy is scored on the same 30 emails.  Reported: accuracy, recall on the
urgent and deadline emails, and how often the same email gets the same answer
across the three runs.

    python src/prompt_test.py --config "path/to/config.json"
"""
import argparse
import json
import pathlib
import sys
from collections import Counter

import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from agent import CATEGORIES, CRITICAL, GUIDE, OWNER, Models, email_text, parse_category  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[1]
NAMES_ONLY = f"""You sort emails for {OWNER}.
Categories: {", ".join(CATEGORIES)}.
Reply with the category name only, in lower case."""
WITH_RULES = f"""You sort emails for {OWNER}.
Put the email into exactly one category:
{GUIDE}

If an email is both urgent and deadline-driven, choose urgent.  Judge by the content, not by words such as URGENT in the subject.
Reply with the category name only, in lower case."""


def few_shot(examples):
    shots = "\n\n".join(f"Example:\n{email_text(e)}\nCategory: {e['label']}" for e in examples)
    return WITH_RULES + "\n\n" + shots


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--repeats", type=int, default=3)
    args = ap.parse_args(argv)
    m = Models(args.config)
    df = pd.read_csv(ROOT / "data" / "emails.csv")
    examples = df.groupby("label", sort=False).head(1)            # first email of each category
    test = df.drop(examples.index).to_dict(orient="records")
    strategies = {"names only": NAMES_ONLY, "names and rules": WITH_RULES,
                  "rules and examples": few_shot(examples.to_dict(orient="records"))}
    out = {}
    for name, prompt in strategies.items():
        answers = {e["email_id"]: [] for e in test}
        for rep in range(args.repeats):
            for e in test:
                answers[e["email_id"]].append(parse_category(m.ask("worker", prompt, email_text(e), f"{name}:{rep}:{e['email_id']}")))
        acc = [sum(answers[e["email_id"]][r] == e["label"] for e in test) / len(test) for r in range(args.repeats)]
        crit = [e for e in test if e["label"] in CRITICAL]
        rec = [sum(answers[e["email_id"]][r] in CRITICAL for e in crit) / len(crit) for r in range(args.repeats)]
        consistent = sum(len(set(v)) == 1 for v in answers.values()) / len(test)
        mistakes = Counter((e["label"], a) for e in test for a in answers[e["email_id"]] if a != e["label"])
        out[name] = {"accuracy_by_run": acc, "critical_recall_by_run": rec, "consistent_share": consistent,
                     "prompt_words": len(prompt.split()),
                     "mistakes": [{"label": k[0], "answer": k[1], "count": v} for k, v in mistakes.most_common()],
                     "answers": answers}
        print(f"{name:<20} accuracy {acc}  critical recall {rec}  consistent {consistent:.2f}")
    (ROOT / "runs").mkdir(exist_ok=True)
    (ROOT / "runs" / "prompt_test.json").write_text(json.dumps({"model": m.worker.model_name, "n_test": len(test),
                                                               "strategies": out, "calls": m.log}, indent=2))


if __name__ == "__main__":
    main()
