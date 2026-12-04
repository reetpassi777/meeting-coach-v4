# Meeting Coach v4: multi-agent, evidence-based

All content is for a FICTIONAL company (Brightwave Digital). Use fake or approved data only.

## Architecture
    transcript -> numbered turns [T1] [T2] ... + measured metrics (code)
       WAVE 1 (parallel):  Discovery | Solution & Objection | Closing | Compliance | Evidence Collector
       EVIDENCE AUDITOR (code): every quote is checked against the transcript
       WAVE 2:             Fact-Check Agent (RAG over products + FAQ, must cite approved text)
       EVIDENCE AUDITOR (code): approved text checked, unproven verdicts downgraded
       SCORING (code):     weights, caps, confidence, totals
       WAVE 3:             Coach Agent (every item must name the findings it is based on)
       REPORT:             scorecard, evidence ledger, audit log

The agents follow a fixed workflow run by an orchestrator in plain Python. They do not choose their own steps.

## Evidence rules (enforced in code)
- A score above half marks needs a verified quote, or it is lowered to half marks.
- A MEDDIC element, or a next-meeting level above "none", needs a verified quote.
- A guardrail flag with an unverifiable quote is excluded from scoring and listed as unverified.
- A fact verdict of accurate or inaccurate needs a verifiable quote from the approved files, else "not in playbook".
- Coaching items must cite finding ids; invalid ids are removed.
- If an agent fails, the others still run and the result is marked PARTIAL.

## Run on your Mac (do this in order)
    cd ~/Desktop/meeting_coach_v4_agents
    python3 -m pip install openai

    export NVIDIA_API_KEY="your-key"          # never paste your key into chat or files
    python3 check_models.py                   # tests which models work, how fast, and prints the settings

    # copy the export lines that check_models.py prints, then:
    python3 meeting_coach_v4.py test_meetings/meeting_2_good.txt
    python3 meeting_coach_v4.py test_meetings/meeting_3_wrong_facts.txt --parallel 1   # if your API is slow
    python3 evaluate.py                       # benchmark against gold labels  (RUNS=3 python3 evaluate.py for stability)

Outputs: coach_report.md, coach_result.json (and evaluation_report.md from evaluate.py).
Terminal forgets exports when it is closed or restored: set them again.

## If something goes wrong
| You see | Meaning | Do this |
|---|---|---|
| 410 Gone ... end of life | the model was retired | python3 check_models.py, then export the new LLM_MODEL |
| 404 not found | model not available on your account | same |
| empty answer, finish_reason length | a thinking model used its tokens thinking | export LLM_REASONING_EFFORT="low" and LLM_MAX_TOKENS="8000", or pick another model |
| APITimeoutError | slow or huge model | export LLM_TIMEOUT="240", use --parallel 1, or pick a faster model |
| 422 content safety (embeddings) | the service's filter rejected a section | handled automatically; the section is still found by keywords. Reword it if you like |
| invalid JSON | output cut off | raise LLM_MAX_TOKENS; the agent is retried once with more room |

Setting names accepted: LLM_API_KEY or NVIDIA_API_KEY; LLM_MODEL or NVIDIA_MODEL; EMBED_MODEL or NVIDIA_EMBEDDING_MODEL;
LLM_BASE_URL, LLM_REASONING_EFFORT, LLM_MAX_TOKENS, LLM_TIMEOUT, MAX_PARALLEL.

## Files
- meeting_coach_v4.py   agents, orchestrator, evidence auditor, scoring, report
- meeting_coach_v3.py   shared core (brain loading, search, measuring, API helpers)
- check_models.py       finds working models and settings for your account
- evaluate.py           measures the coach against test_meetings/gold.json
- brain/                playbook (with evidence rules), products, FAQ, objections, techniques, must/must-not
- test_meetings/        three fake meetings and gold labels (the author's starting labels; a person should review them)
