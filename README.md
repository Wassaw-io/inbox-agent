# Inbox triage agent

A LangGraph agent that sorts a small business owner's inbox, drafts first replies to
the urgent and deadline emails, checks each draft before it can be sent, and writes a
morning briefing.  A second script tests prompt strategies for the classifier before
one is chosen.

**Client names and real figures are withheld.**  The 36 emails in `data/emails.csv`
are written for a fictional HVAC and plumbing company and labelled by hand, six per
category, including a few written to be easy to misread (a sales email marked URGENT,
an urgent request with a deadline in it).

## How it works

```
classify -> urgent or deadline? -> draft_reply -> check_draft -> passed -> done
                 \-> done                               \-> fix needed -> draft_reply (at most twice)
                                                        \-> still failing -> flagged for the owner
```

`check_draft` runs fixed rules in Python before asking a reviewer model: no
placeholders, no prices, no promised times, under 120 words, and the sign-off.  A
draft that fails twice is flagged for the owner instead of sent.  A different model
then scores every draft for faithfulness, actionability and tone.

Every call's latency and token count is recorded in `runs/`, and the website page
replays recorded runs, so nothing calls a model when someone reads it.

## Run it

You need a Gemini API key from Google AI Studio in a `config.json` with `API_KEY`
and `OPENAI_API_BASE` (`https://generativelanguage.googleapis.com/v1beta/openai/`).
Keep it outside the repository.

```bash
pip install -r requirements.txt
python src/agent.py --config path/to/config.json        # about 8 minutes on the free tier
python src/prompt_test.py --config path/to/config.json  # about 25 minutes
pytest -q                                               # no key needed, uses a scripted fake model
```

`src/evaluate.py` scores a run against the hand labels: accuracy, recall on the
emails that need action today, drafts that passed first time or after a fix, judge
scores, time per email, and tokens.

---

Joseph Park · [wassaw.io](https://wassaw.io) · joseph.park@wassaw.io
