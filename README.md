# Meeting Coach v4

A multi-agent, evidence-based reviewer for sales-call transcripts. Five specialist AI agents run in parallel, a Fact-Check agent compares claims with approved product files, and a Coach agent writes advice. Plain Python code checks every quote against the transcript and calculates the score, so nothing counts without proof.

**Status:** learning prototype. The company (Brightwave Digital), product files and meetings are all fictional, and the test labels were written by the author.

## Why

AI reviewers are fast, but they can invent quotes and scores. This project asks: what if the AI must show its evidence, and code checks that evidence?

## Architecture

```
transcript -> numbered turns [T1] [T2] ... + measured metrics (code)
   WAVE 1 (parallel):  Discovery | Solution & Objection | Closing | Compliance | Evidence Collector
   EVIDENCE AUDITOR (code): every quote is checked against the transcript
   WAVE 2:             Fact-Check Agent (search over products + FAQ, must cite approved text)
   EVIDENCE AUDITOR (code): approved text checked, unproven verdicts downgraded
   SCORING (code):     weights, caps, confidence, totals
   WAVE 3:             Coach Agent (every tip names the findings it is based on)
   REPORT:             scorecard, evidence ledger, audit log
```

A plain-Python orchestrator runs the steps in a fixed order. The agents do not choose their own steps. If one agent fails, the others still run and the result is marked PARTIAL.

## Evidence rules (enforced in code)

- A score above half marks needs a verified quote, or it is lowered to half marks.
- A MEDDIC element, or a next-meeting level above "none", needs a verified quote.
- A guardrail flag with an unverifiable quote is excluded from scoring.
- A fact verdict of accurate or inaccurate needs a verifiable quote from the approved files, or it becomes "not in playbook".
- Coaching items must cite finding ids; invalid ids are removed.

## Results

Three fictional test meetings (good, poor, wrong facts), one run each, model `minimaxai/minimax-m3.1-flash` via the NVIDIA API, embeddings `nvidia/nemotron-3.5-embed-1b`.

| Meeting | Score | Expected range |
|---|---|---|
| meeting_1_poor | 27 | 0 to 40 |
| meeting_2_good | 98 | 80 to 100 |
| meeting_3_wrong_facts | 66 | 45 to 79 |

| Check | Result |
|---|---|
| Score inside expected range | 3 of 3 |
| Next-step level correct | 100% |
| Known guardrail breaches found | 100% |
| Quotes verified in the transcript | 100% (177 of 177) |
| MEDDIC elements correct | 75% |
| Known facts extracted | 75% |
| Fact verdicts correct (of those extracted) | 100% |
| False guardrail flags | 1 |

Full details: `evaluation_report_run1.md` and `evaluation_report.md`.

## Limitations

- All data is fictional and the gold labels in `test_meetings/gold.json` were written by the author. A person should review them.
- Each meeting was run once. Scores moved by about 2 points between runs of the same meeting, so stability is not yet measured.
- A quote that exists does not prove it supports the claim. The evidence check cannot catch this alone, and one false guardrail flag got through.
- MEDDIC misses all went one way (an element marked found where the label says not). Either the coach is too lenient or the labels are too strict.
- Fact extraction varies between runs: on the good meeting, five known facts were not extracted in one run.
- Scheduling statements ("I will send the invite") are sometimes checked as facts and marked "not in playbook".
- A run takes 15 to 35 minutes per meeting on the model used.

## Next steps

- Stop scheduling statements being fact-checked, split compound customer questions, and require a success target for the Metrics element.
- Re-run the benchmark with repeated runs (`RUNS=3`) and compare before and after.
- Have a person review the gold labels.

## Run it

```
python3 -m pip install openai
export NVIDIA_API_KEY="your-key"      # never commit your key
python3 check_models.py               # finds working models and prints settings
# copy the export lines it prints, then:
python3 meeting_coach_v4.py test_meetings/meeting_2_good.txt --parallel 1
python3 evaluate.py                   # benchmark against test_meetings/gold.json
```

Settings you may need: `LLM_MODEL`, `EMBED_MODEL`, `LLM_MAX_TOKENS` (16000 worked), `LLM_TIMEOUT` (600 for slow models), `LLM_REASONING_EFFORT`, `MAX_PARALLEL`.

Outputs: `coach_report.md`, `coach_result.json`, and `evaluation_report.md` from `evaluate.py`.

## Files

| File | Purpose |
|---|---|
| `meeting_coach_v4.py` | agents, orchestrator, evidence auditor, scoring, report |
| `meeting_coach_v3.py` | shared core: knowledge loading, search, measuring, API helpers |
| `check_models.py` | tests which models work on your account |
| `evaluate.py` | measures the coach against the gold labels |
| `brain/` | fictional playbook, products, FAQ, objections, techniques, must/must-not rules |
| `test_meetings/` | three fictional meetings and gold labels |

## Author

Reet Passi, BCA student. A self-started project to learn parallel agents, model integration and evidence-based evaluation.

*AI-generated reviews can be wrong. A person should check results before acting on them.*
