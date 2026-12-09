"""The graph's routing and checks, run against a scripted fake model (no network)."""
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
import agent  # noqa: E402


class Fake:
    """Answers each kind of call from a script, and records the calls."""
    def __init__(self, category, drafts, reviews):
        self.category, self.drafts, self.reviews, self.log = category, list(drafts), list(reviews), []

    def ask(self, which, system, user, tag):
        self.log.append(tag)
        kind = tag.split(":")[0]
        if kind == "classify":
            return self.category
        if kind == "draft":
            return self.drafts.pop(0)
        if kind == "review":
            return self.reviews.pop(0)
        raise AssertionError(tag)


EMAIL = {"email_id": 1, "sender": "Kevin", "date_received": "2026-03-03", "subject": "Gas smell", "body": "We smell gas."}
GOOD = "Hi Kevin,\nPlease leave the house and call the gas company's emergency line now.\nMaria Lopez, Lopez Heating & Plumbing"


def test_non_critical_email_gets_no_draft():
    f = Fake("routine", [], [])
    out = agent.build_graph(f).invoke({"email": EMAIL})
    assert out["category"] == "routine" and "draft" not in out
    assert f.log == ["classify:1"]


def test_draft_that_passes_goes_straight_out():
    f = Fake("urgent", [GOOD], ["PASS"])
    out = agent.build_graph(f).invoke({"email": EMAIL})
    assert out["status"] == "passed" and out["attempts"] == 1


def test_rule_failure_sends_the_draft_back_with_the_reason():
    bad = "Hi Kevin, a tech will be there at 9:30 am for $89.\nMaria Lopez, Lopez Heating & Plumbing"
    f = Fake("urgent", [bad, GOOD], ["PASS", "PASS"])
    out = agent.build_graph(f).invoke({"email": EMAIL})
    assert out["attempts"] == 2 and out["status"] == "passed"
    assert "states a price" in out["reviews"][0]["problems"]
    assert "promises a specific time" in out["reviews"][0]["problems"]


def test_draft_that_keeps_failing_is_flagged_not_sent():
    f = Fake("deadline", [GOOD, GOOD], ["FIX: does not mention the deadline", "FIX: still missing"])
    out = agent.build_graph(f, max_attempts=2).invoke({"email": EMAIL})
    assert out["status"] == "flagged_for_owner" and out["attempts"] == 2


def test_category_parsing_is_strict_about_names():
    assert agent.parse_category("Urgent") == "urgent"
    assert agent.parse_category("Category: spam.") == "spam"
    assert agent.parse_category("I am not sure") == "informational"


def test_placeholders_are_caught():
    assert "contains a placeholder" in agent.rule_problems("Hi [NAME], ... Maria Lopez")
