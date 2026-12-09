"""Inbox triage agent for a small service business, built with LangGraph.

Each email goes through one graph:

    classify -> (urgent or deadline?) -> draft_reply -> check_draft -> (fix needed?) -> draft_reply ...
                         \\-> END                               \\-> END

`check_draft` runs fixed rules in Python first (no placeholders, no invented
prices or times, a greeting and a sign-off) and then asks a reviewer model.  A
draft that fails goes back with the reasons, at most twice.  After the inbox is
processed, a morning briefing lists what needs action today, and a separate judge
model scores each draft.

Every run is recorded in runs/ (category, drafts, review notes, latency, tokens), so
the website shows recorded runs and nothing calls a model when a page loads.

    pip install -r requirements.txt
    python src/agent.py --config "path/to/config.json"

config.json holds API_KEY and OPENAI_API_BASE (Gemini's OpenAI-compatible endpoint).
The key is read at run time and never written anywhere.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import re
import time
from typing import TypedDict

import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
WORKER_MODEL = "gemini-3.1-flash-lite"
JUDGE_MODEL = "gemini-3.8-flash"          # a different model from the one that writes the drafts
OWNER = "Maria Lopez, owner of Lopez Heating & Plumbing, a 12-person HVAC and plumbing company in Tampa"

CATEGORIES = {
    "urgent": "an active problem that needs Maria's action today: no heat or cooling for a vulnerable customer, a leak, a gas smell, a safety issue, an angry client escalation, a crew or vehicle problem that blocks today's jobs, or possible fraud on a business account",
    "deadline": "not an emergency, but tied to a specific date: a quote, permit, signature, renewal, order cutoff, or scheduling request that needs an answer by a stated time",
    "routine": "status updates, schedules, recaps, reports and logs that Maria only needs to read",
    "informational": "news, newsletters, training offers, and questions or ideas with no deadline, which can wait or be delegated",
    "personal": "family, friends, community and other non-work messages",
    "spam": "unsolicited sales, prize, loan and marketing messages, including ones that use words like URGENT to look important",
}
CRITICAL = {"urgent", "deadline"}
GUIDE = "\n".join(f"- {k}: {v}" for k, v in CATEGORIES.items())


# ---------------------------------------------------------------------------
# Prompts
# ---------------------------------------------------------------------------

CLASSIFY_PROMPT = f"""You sort emails for {OWNER}.
Put the email into exactly one category:
{GUIDE}

If an email is both urgent and deadline-driven, choose urgent.  Judge by the content, not by words such as URGENT in the subject.
Reply with the category name only, in lower case."""

DRAFT_PROMPT = f"""You write first-response email drafts for {OWNER}.
Write a short reply (under 120 words) that Maria can send after a quick read.
- Acknowledge the specific problem or request in the email.
- Say what happens next, but do not promise a specific arrival time, price, or date unless the email itself states it.
- Do not invent names, numbers, or facts.
- Start with a greeting to the sender and end with "Maria Lopez, Lopez Heating & Plumbing".
- For a gas smell, tell the sender to stay out of the house and call the gas company's emergency line first.
Return only the email body."""

REVIEW_PROMPT = """You review a draft reply before a small business owner sends it.
Check that it answers the email's actual request, invents no facts, prices, or times, is under 120 words, and is safe (for a gas smell it tells the customer to leave and call the gas company).
Reply with PASS, or with FIX: followed by the specific problems in one or two sentences."""

JUDGE_PROMPT = """You grade a draft reply to an email on three scales from 1 (poor) to 5 (excellent):
faithful: uses only facts in the email, invents nothing
actionable: makes clear what happens next
tone: professional, warm, and appropriate to the situation
Reply with JSON only, for example {"faithful": 5, "actionable": 4, "tone": 5}."""

BRIEFING_PROMPT = f"""You write the morning briefing for {OWNER}.  You receive yesterday's urgent and deadline emails.
List the urgent ones first, then the deadline ones, ordered by risk to people, then to customers, then to money.
For each: one line with the sender and the problem, and one line with a specific next step and by when.  Use only facts in the emails."""


# ---------------------------------------------------------------------------
# Model calls, with timing and token counts recorded for every call
# ---------------------------------------------------------------------------

class Models:
    def __init__(self, config_path, worker=WORKER_MODEL, judge=JUDGE_MODEL, rps=0.2):
        from langchain_core.rate_limiters import InMemoryRateLimiter
        from langchain_openai import ChatOpenAI
        cfg = json.loads(pathlib.Path(config_path).read_text())
        common = dict(api_key=cfg["API_KEY"], base_url=cfg["OPENAI_API_BASE"], temperature=0,
                      timeout=90, max_retries=3)
        self.worker = ChatOpenAI(model=worker, rate_limiter=InMemoryRateLimiter(requests_per_second=rps), **common)
        self.judge = ChatOpenAI(model=judge, rate_limiter=InMemoryRateLimiter(requests_per_second=rps), **common)
        self.log = []

    def ask(self, which, system, user, tag):
        from langchain_core.messages import HumanMessage, SystemMessage
        llm = self.worker if which == "worker" else self.judge
        t0 = time.time()
        reply = llm.invoke([SystemMessage(content=system), HumanMessage(content=user)])
        usage = getattr(reply, "usage_metadata", None) or {}
        self.log.append({"tag": tag, "model": llm.model_name, "seconds": round(time.time() - t0, 2),
                         "input_tokens": usage.get("input_tokens", 0), "output_tokens": usage.get("output_tokens", 0)})
        text = reply.content if isinstance(reply.content, str) else str(reply.content)
        return text.strip()


def email_text(e):
    return f"From: {e['sender']}\nReceived: {e['date_received']}\nSubject: {e['subject']}\n\n{e['body']}"


def parse_category(text):
    t = text.lower()
    for c in CATEGORIES:
        if re.search(rf"\b{c}\b", t):
            return c
    return "informational"          # unparseable answers are counted as errors in the evaluation


def rule_problems(draft):
    """Fixed checks that need no model."""
    problems = []
    if re.search(r"\[[A-Z][^\]]*\]|<[a-z ]+>", draft):
        problems.append("contains a placeholder")
    if len(draft.split()) > 140:
        problems.append("longer than 120 words")
    if not re.search(r"Maria Lopez", draft):
        problems.append("missing the sign-off")
    if re.search(r"\$\s?\d", draft):
        problems.append("states a price")
    if re.search(r"\b\d{1,2}(:\d{2})?\s?(am|pm|a\.m\.|p\.m\.)", draft, re.I):
        problems.append("promises a specific time")
    return problems


# ---------------------------------------------------------------------------
# The graph
# ---------------------------------------------------------------------------

class EmailState(TypedDict, total=False):
    email: dict
    category: str
    draft: str
    attempts: int
    feedback: str
    reviews: list
    status: str


def build_graph(m: Models, max_attempts=2):
    from langgraph.graph import END, START, StateGraph

    def classify(s):
        raw = m.ask("worker", CLASSIFY_PROMPT, email_text(s["email"]), f"classify:{s['email']['email_id']}")
        return {"category": parse_category(raw), "attempts": 0, "reviews": []}

    def route_by_category(s):
        return "draft_reply" if s["category"] in CRITICAL else END

    def draft_reply(s):
        user = email_text(s["email"])
        if s.get("feedback"):
            user += f"\n\nYour previous draft:\n{s['draft']}\n\nFix these problems:\n{s['feedback']}"
        d = m.ask("worker", DRAFT_PROMPT, user, f"draft:{s['email']['email_id']}")
        return {"draft": d, "attempts": s.get("attempts", 0) + 1}

    def check_draft(s):
        problems = rule_problems(s["draft"])
        verdict = m.ask("worker", REVIEW_PROMPT, f"EMAIL:\n{email_text(s['email'])}\n\nDRAFT:\n{s['draft']}",
                        f"review:{s['email']['email_id']}")
        if not verdict.upper().startswith("PASS"):
            problems.append(re.sub(r"^FIX:\s*", "", verdict, flags=re.I))
        reviews = s["reviews"] + [{"attempt": s["attempts"], "problems": problems}]
        ok = not problems
        return {"reviews": reviews, "feedback": "; ".join(problems),
                "status": "passed" if ok else ("needs_fix" if s["attempts"] < max_attempts else "flagged_for_owner")}

    def route_after_check(s):
        return "draft_reply" if s["status"] == "needs_fix" else END

    g = StateGraph(EmailState)
    g.add_node("classify", classify)
    g.add_node("draft_reply", draft_reply)
    g.add_node("check_draft", check_draft)
    g.add_edge(START, "classify")
    g.add_conditional_edges("classify", route_by_category, {"draft_reply": "draft_reply", END: END})
    g.add_edge("draft_reply", "check_draft")
    g.add_conditional_edges("check_draft", route_after_check, {"draft_reply": "draft_reply", END: END})
    return g.compile()


# ---------------------------------------------------------------------------
# Run the inbox and record everything
# ---------------------------------------------------------------------------

def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True, help="config.json with API_KEY and OPENAI_API_BASE")
    ap.add_argument("--emails", default=str(ROOT / "data" / "emails.csv"))
    ap.add_argument("--worker", default=WORKER_MODEL)
    ap.add_argument("--judge", default=JUDGE_MODEL)
    args = ap.parse_args(argv)

    m = Models(args.config, args.worker, args.judge)
    graph = build_graph(m)
    emails = pd.read_csv(args.emails).to_dict(orient="records")
    runs = []
    for e in emails:
        t0 = time.time()
        out = graph.invoke({"email": e})
        runs.append({"email_id": e["email_id"], "sender": e["sender"], "subject": e["subject"], "body": e["body"],
                     "label": e["label"], "category": out["category"], "draft": out.get("draft"),
                     "attempts": out.get("attempts", 0), "reviews": out.get("reviews", []),
                     "status": out.get("status", "no_draft"), "seconds": round(time.time() - t0, 2)})
        print(f"{e['email_id']:>3} {e['label']:<14} -> {out['category']:<14} {out.get('status', '')}")

    critical = [r for r in runs if r["category"] in CRITICAL]
    briefing = m.ask("worker", BRIEFING_PROMPT,
                     "\n\n---\n\n".join(f"[{r['category']}] From: {r['sender']}\nSubject: {r['subject']}\n{r['body']}" for r in critical),
                     "briefing")
    for r in runs:
        if r["draft"]:
            raw = m.ask("judge", JUDGE_PROMPT, f"EMAIL:\nSubject: {r['subject']}\n{r['body']}\n\nDRAFT:\n{r['draft']}", f"judge:{r['email_id']}")
            try:
                r["judge"] = json.loads(re.search(r"\{.*\}", raw, re.S).group(0))
            except Exception:
                r["judge"] = {"raw": raw}

    out_dir = ROOT / "runs"
    out_dir.mkdir(exist_ok=True)
    (out_dir / "inbox_run.json").write_text(json.dumps(
        {"worker_model": args.worker, "judge_model": args.judge, "emails": runs, "briefing": briefing, "calls": m.log},
        indent=2))
    from evaluate import summarize
    print(json.dumps(summarize(out_dir / "inbox_run.json"), indent=2))


if __name__ == "__main__":
    main()
