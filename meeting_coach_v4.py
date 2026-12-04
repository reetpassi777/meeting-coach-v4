"""Meeting Coach v4: a team of specialist agents plus an evidence audit.

ARCHITECTURE (the orchestrator is plain Python; each agent is one focused AI call)

  transcript -> numbered turns [T1] [T2] ... + measured metrics (code)
                    |
   WAVE 1 (run in parallel):
     Discovery Agent            opening, pain identification, MEDDIC
     Solution & Objection Agent value fit, objection handling, price anchoring
     Closing Agent              next-meeting level, checklist
     Compliance Agent           guardrail breaches
     Evidence Collector Agent   customer questions + rep claims, with exact quotes
                    |
   EVIDENCE AUDITOR (code)      verifies every quote against the transcript
                    |
   WAVE 2:
     Fact-Check Agent           checks each rep answer/claim against retrieved
                                product + FAQ evidence (RAG), citing approved text
                    |
   EVIDENCE AUDITOR (code)      verifies the approved text; downgrades unproven verdicts
                    |
   SCORING (code)               weights, caps, confidence, totals
                    |
   WAVE 3:
     Coach Agent                strengths + coaching, each citing finding ids
                    |
   REPORT                       scorecard, evidence ledger, audit log

EVIDENCE-BASED EVALUATION: every finding cites a turn and an exact quote. Code checks the
quote. Scores above half marks, MEDDIC credit, next-step credit, guardrail penalties and
fact-check verdicts all need verified evidence, otherwise they are lowered or excluded.

Setup (any OpenAI-compatible provider):
    python3 -m pip install openai
    export LLM_API_KEY="your-key"
    export LLM_BASE_URL="https://integrate.api.nvidia.com/v1"
    export LLM_MODEL="chat-model-name"
    export EMBED_MODEL="embedding-model-name"     # optional
    export LLM_REASONING_EFFORT="low"              # optional, for thinking models
    (not sure which model works?  python3 check_models.py)

Run:
    python3 meeting_coach_v4.py test_meetings/meeting_2_good.txt
    python3 meeting_coach_v4.py some_meeting.txt --rep Rahul --parallel 2
"""
import argparse
import json
import os
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from difflib import SequenceMatcher
from pathlib import Path

import meeting_coach_v3 as core
from meeting_coach_v3 import CoachError, band, norm, to_int

CAP_WITH_SERIOUS_BREACH = core.CAP_WITH_SERIOUS_BREACH
EVIDENCE_K = core.EVIDENCE_K
MAX_ITEMS = core.MAX_ITEMS
FACT_SOURCES = ("01_products_and_services.md", "02_faq.md")
STATUS_OK = ("exact", "moved", "close")
FUZZY_MIN = 0.88
MAX_QUOTES = 5
MEDDIC_KEYS = core.MEDDIC_KEYS
NEXT_STEP_POINTS = core.NEXT_STEP_POINTS

EVIDENCE_RULES = """EVIDENCE RULES (very important):
- The transcript is numbered [T1], [T2] ... Cite evidence as {"turn": <number>, "quote": "<exact words from that turn>"}.
- Copy quotes word for word, at most 25 words. Never paraphrase inside a quote.
- Score only what you can show. A score above half marks needs at least one quote. If behaviour is missing, say what is missing in "missing" and score low.
- Never invent facts, turns or quotes. Return ONLY valid JSON, with no text before or after it."""

EV = '[{"turn": 0, "quote": "exact words"}]'

DISCOVERY_SYSTEM = ("You are the Discovery Agent in a team of specialist meeting reviewers. You judge only three things: "
                    "the opening and agenda, pain area identification, and the five MEDDIC elements. Other agents handle "
                    "objections, price, closing, rules and facts, so ignore those.\n\n" + EVIDENCE_RULES)
DISCOVERY_TASK = """Return ONLY valid JSON in this shape:
{
  "opening": {"score": 0, "evidence": %s, "missing": "what was not done", "improvement": "one concrete suggestion"},
  "pain": {"score": 0, "evidence": %s, "missing": "", "improvement": ""},
  "meddic": {
    "metrics": {"covered": false, "evidence": %s},
    "economic_buyer": {"covered": false, "evidence": %s},
    "decision_criteria": {"covered": false, "evidence": %s},
    "decision_process": {"covered": false, "evidence": %s},
    "champion": {"covered": false, "evidence": %s}
  }
}
Opening is scored out of 8 and pain out of 12, using the judging guidance in your knowledge section.
Mark a MEDDIC element covered only if the meeting clearly established it, and cite the quote that shows it.""" % ((EV,) * 7)

SOLUTION_SYSTEM = ("You are the Solution and Objection Agent in a team of specialist meeting reviewers. You judge only: "
                   "value and solution fit, objection handling, and price handling and anchoring. You also list every "
                   "objection or concern the customer raised. Other agents handle discovery, closing, rules and facts.\n\n"
                   + EVIDENCE_RULES)
SOLUTION_TASK = """Return ONLY valid JSON in this shape:
{
  "value": {"score": 0, "evidence": %s, "missing": "", "improvement": ""},
  "objection_handling": {"score": 0, "evidence": %s, "missing": "", "improvement": ""},
  "price": {"score": 0, "evidence": %s, "missing": "", "improvement": ""},
  "objections": [
    {"objection": "what the customer raised", "turn": 0, "handled_well": true, "evidence": %s,
     "what_happened": "how it was handled", "better_response": "example wording, or empty if handled well"}
  ]
}
Value is out of 8, objection handling out of 12, price out of 8.
List EVERY objection, including mild ones such as price ('higher than expected'), timing, security or another vendor.
If no objections were raised, give objection_handling 12 and say so in "missing". If price never came up, give price 4 and say so.""" % ((EV,) * 4)

CLOSING_SYSTEM = ("You are the Closing Agent in a team of specialist meeting reviewers. You judge only how the meeting ended: "
                  "whether a next meeting or next step was booked, and how firmly.\n\n" + EVIDENCE_RULES)
CLOSING_TASK = """Return ONLY valid JSON in this shape:
{
  "next_step_level": "none | vague | dated | dated_with_owner_and_agenda",
  "evidence": %s,
  "missing": "what was not agreed",
  "next_meeting_checklist": ["short action items for the next meeting"]
}
none = no next step. vague = e.g. "I will send something", "let's talk soon". dated = a specific date or time.
dated_with_owner_and_agenda = a date or time plus who does what and what the meeting will cover.""" % EV

COMPLIANCE_SYSTEM = ("You are the Compliance Agent in a team of specialist meeting reviewers. You check the sales rep's words "
                     "against the must and must-not rules and flag every breach. Flag only what the transcript shows. "
                     "Other agents handle scoring and facts.\n\n" + EVIDENCE_RULES)
COMPLIANCE_TASK = """Return ONLY valid JSON in this shape:
{
  "flags": [
    {"issue": "which must-not rule was broken", "severity": "serious | minor",
     "evidence": %s, "fix": "what to say instead"}
  ]
}
Use the severity definitions in the rules. If the rep broke no rule, return an empty list.""" % EV

CLAIMS_SYSTEM = ("You are the Evidence Collector Agent in a team of specialist meeting reviewers. You list what the customer "
                 "asked and what the sales rep claimed, each with an exact quote. You do NOT judge whether anything is "
                 "accurate; the Fact-Check Agent does that.\n\n" + EVIDENCE_RULES)
CLAIMS_TASK = """Return ONLY valid JSON in this shape:
{
  "customer_questions": [
    {"question": "the customer's question", "turn": 0, "quote": "exact words of the question",
     "answered": true, "answer_turn": 0, "answer_quote": "exact words the rep used to answer, or empty"}
  ],
  "rep_claims": [
    {"claim": "one factual statement the rep made, in plain words", "turn": 0, "quote": "exact words"}
  ]
}
Include every question the customer asked. If the rep gave no answer, set answered false and answer_quote to an empty string.
Include every factual claim the rep made about the company, products, abilities, security, timelines, prices, dates or results, one per item."""

FACT_SYSTEM = ("You are the Fact-Check Agent in a team of specialist meeting reviewers. For each ITEM you get what a sales rep "
               "said and EVIDENCE taken from the company's approved products and FAQ files. Judge using ONLY that evidence.\n\n"
               "Verdicts: accurate (consistent with the evidence), inaccurate (contradicts the evidence), unsupported (the "
               "evidence does not cover it), not_answered (the customer asked and the rep gave no answer).\n"
               "For accurate and inaccurate you MUST give approved_quote: words copied exactly from that item's EVIDENCE. "
               "Never use outside knowledge. Return ONLY valid JSON.")
FACT_TASK = """Return ONLY valid JSON in exactly this shape:
{"results": [
  {"id": 1, "verdict": "accurate | inaccurate | unsupported | not_answered",
   "reason": "one short sentence",
   "approved_quote": "exact words from the EVIDENCE (required for accurate and inaccurate)",
   "source": "file and section the quote came from, or none",
   "recommended_answer": "a short answer the rep should have given, using only the evidence; empty if accurate"}
]}
Give one result for every item, with the same id numbers."""

COACH_SYSTEM = ("You are the Coach Agent in a team of specialist meeting reviewers. You receive VERIFIED FINDINGS, each with an "
                "id such as C2, G1 or F3. Write what went well and at most three coaching items, most important first. "
                "Every item must list the finding ids it is based on in based_on. Do not invent findings. Coaching is specific, "
                "respectful and about behaviour, with example wording the rep could use next time. Return ONLY valid JSON.")
COACH_TASK = """Return ONLY valid JSON in exactly this shape:
{
  "strengths": [{"text": "what went well", "based_on": ["C1"]}],
  "coaching": [
    {"focus": "skill to work on", "why": "why it matters", "try_next_time": "what to do",
     "example_line": "example wording", "based_on": ["C7", "F2"]}
  ]
}"""


# ============================================================ brain slices for each agent
def read_brain(name):
    path = core.BRAIN_DIR / name
    if not path.exists():
        raise CoachError("Missing brain file: " + name)
    return path.read_text(encoding="utf-8")


def sections(name, words):
    """Only the sections of a brain file whose heading contains one of the words."""
    picked = []
    for heading, body in core.split_sections(read_brain(name)):
        title = heading.split(" > ")[-1]
        if any(w in title.lower() for w in words):
            picked.append("## %s\n%s" % (title, body))
    return "\n\n".join(picked) or read_brain(name)


def agent_knowledge():
    playbook, techniques = "00_playbook_and_scoring.md", "04_techniques.md"
    return {
        "discovery": sections(playbook, ["great sales meeting", "ai-scored"]) + "\n\n" + sections(techniques, ["meddic", "pain"]),
        "solution": sections(playbook, ["ai-scored"]) + "\n\n" + sections(techniques, ["price"]) + "\n\n" + read_brain("03_objection_handling.md"),
        "closing": sections(playbook, ["program-scored"]) + "\n\n" + sections(techniques, ["booking"]),
        "compliance": read_brain("05_must_and_must_not.md"),
        "claims": sections(techniques, ["answering"]),
        "coach": sections(playbook, ["caps"]),
    }


# ============================================================ evidence engine
def make_turn_index(turns):
    return [{"n": i + 1, "speaker": sp, "text": tx, "norm": norm(tx)} for i, (sp, tx) in enumerate(turns)]


def make_chunk_index(chunks):
    return [{"n": i + 1, "speaker": "", "text": c["text"], "norm": norm(c["heading"] + " " + c["text"])} for i, c in enumerate(chunks)]


def parse_turn_number(value):
    m = re.search(r"\d+", str(value if value is not None else ""))
    return int(m.group()) if m else None


def _has(fragment, text_norm):
    return (" " + fragment + " ") in (" " + text_norm + " ")


def _fuzzy_best(fragment, index, prefer=None):
    """Best approximate match of a fragment inside any entry. Returns (ratio, entry number)."""
    words = fragment.split()
    n = len(words)
    best = (0.0, None)
    for entry in index:
        ew = entry["norm"].split()
        if not ew or len(set(words) & set(ew)) < 0.6 * len(set(words)):
            continue  # skip entries that share too few words
        for size in (n - 1, n, n + 1):
            if size < 2 or size > len(ew):
                continue
            for i in range(0, len(ew) - size + 1):
                r = SequenceMatcher(None, " ".join(ew[i : i + size]), fragment).ratio()
                if r > best[0]:
                    best = (r, entry["n"])
    return best


def verify_quote(quote, cited, index):
    """Check one quote against the numbered entries. Status: exact, moved, close, not_found, empty."""
    q = str(quote or "").strip()
    frags = [norm(f) for f in re.split(r"\.\.\.|\u2026", q)]
    frags = [f for f in frags if f]
    if not frags:
        return {"status": "empty", "turn": cited}
    entry = index[cited - 1] if cited and 1 <= cited <= len(index) else None
    if entry and all(_has(f, entry["norm"]) for f in frags):
        return {"status": "exact", "turn": cited}
    for e in index:
        if all(_has(f, e["norm"]) for f in frags):
            return {"status": "moved", "turn": e["n"]}
    if all(len(f.split()) >= 4 for f in frags):
        results = [_fuzzy_best(f, index) for f in frags]
        if all(r >= FUZZY_MIN for r, _ in results):
            return {"status": "close", "turn": results[0][1], "ratio": round(min(r for r, _ in results), 2)}
    return {"status": "not_found", "turn": cited}


def verify_list(evidence, index):
    """Check a list of evidence items. Returns (checked_items, number_verified)."""
    if isinstance(evidence, (dict, str)):
        evidence = [evidence]
    out, ok_count = [], 0
    for ev in (evidence or [])[:MAX_QUOTES]:
        if isinstance(ev, dict):
            cited, quote = parse_turn_number(ev.get("turn")), ev.get("quote", "")
        else:
            cited, quote = None, str(ev)
        res = verify_quote(quote, cited, index)
        ok = res["status"] in STATUS_OK
        ok_count += ok
        t = index[res["turn"] - 1] if res.get("turn") and 1 <= res["turn"] <= len(index) else None
        out.append({"turn": res.get("turn"), "speaker": (t or {}).get("speaker", ""),
                    "quote": str(quote).strip(), "status": res["status"], "verified": ok})
    return out, ok_count


class Ledger:
    """Every piece of evidence cited anywhere, with its verification status."""

    def __init__(self):
        self.rows = []

    def add(self, finding, items):
        for it in items:
            self.rows.append(dict(it, id="E%d" % (len(self.rows) + 1), finding=finding))

    def totals(self):
        return len(self.rows), sum(1 for r in self.rows if r["verified"])


def fmt_status(status):
    return {"exact": "verified", "moved": "verified, turn corrected", "close": "verified, close match",
            "not_found": "NOT FOUND", "empty": "no quote"}.get(status, status)


def fmt_ev(ev):
    who = ("T%s %s" % (ev["turn"], ev["speaker"])).strip() if ev.get("turn") else "turn ?"
    return '%s: "%s" [%s]' % (who, ev["quote"], fmt_status(ev["status"]))


# ============================================================ running agents
def run_agent(client, model, name, system, user, max_tokens=6000):
    start = time.time()
    last = ""
    for attempt in range(2):
        try:
            data = core.ask_json(client, model, system, user, max_tokens * (attempt + 1))  # retry with more room
            return {"name": name, "ok": True, "data": data, "seconds": round(time.time() - start, 1), "error": ""}
        except Exception as e:  # keep the other agents going
            last = "%s: %s" % (type(e).__name__, str(e)[:160])
            if attempt == 0:
                time.sleep(2)
    return {"name": name, "ok": False, "data": None, "seconds": round(time.time() - start, 1), "error": last}


def run_wave(client, model, jobs, parallel, log):
    """jobs: list of (name, system, user). Runs up to `parallel` agents at once."""
    results = {}
    with ThreadPoolExecutor(max_workers=max(1, parallel)) as pool:
        futures = [pool.submit(run_agent, client, model, n, s, u) for n, s, u in jobs]
        for fut in as_completed(futures):
            res = fut.result()
            results[res["name"]] = res
            log("  %-28s %s in %.1fs%s" % (res["name"], "done" if res["ok"] else "FAILED", res["seconds"],
                                        "" if res["ok"] else " (" + res["error"][:70] + ")"))
    return results


def user_message(case, knowledge, task):
    return ("KNOWLEDGE FOR YOUR ROLE:\n" + knowledge + "\n\nTHE SALES REP IS: " + case["rep"]
            + "\n\nTRANSCRIPT (numbered turns):\n" + case["numbered"] + "\n\n" + task)


def get(data, key):
    return data.get(key) if isinstance(data, dict) else None


# ============================================================ fact items and verdict audit
def build_fact_items(claims, index, ledger, notes):
    items = []
    for q in (get(claims, "customer_questions") or []):
        if not isinstance(q, dict):
            continue
        question = str(q.get("question", "")).strip()
        qev, qok = verify_list([{"turn": q.get("turn"), "quote": q.get("quote") or question}], index)
        if qok == 0:
            notes.append("Question dropped, not found in the transcript: %s" % question[:80])
            continue
        answered, answer, aev = bool(q.get("answered")), "", []
        if answered:
            answer = str(q.get("answer_quote") or q.get("rep_answer") or "").strip()
            aev, aok = verify_list([{"turn": q.get("answer_turn"), "quote": answer}], index)
            if aok == 0:
                notes.append("Answer quote not verified, counted as not answered: %s" % question[:60])
                answered, answer, aev = False, "", []
        ledger.add("Question: " + question[:50], qev + aev)
        items.append({"type": "question", "question": question, "answered": answered, "answer": answer,
                      "claim": "", "quote": "", "evidence": qev + aev})
    for c in (get(claims, "rep_claims") or []):
        if not isinstance(c, dict) or not str(c.get("claim", "")).strip():
            continue
        cev, cok = verify_list([{"turn": c.get("turn"), "quote": c.get("quote", "")}], index)
        if cok == 0:
            notes.append("Claim dropped, quote not found in the transcript: %s" % str(c.get("claim"))[:80])
            continue
        ledger.add("Claim: " + str(c["claim"])[:50], cev)
        items.append({"type": "claim", "question": "", "answered": True, "answer": "", "claim": str(c["claim"]).strip(),
                      "quote": cev[0]["quote"], "evidence": cev})
    return items[:MAX_ITEMS]


def fact_evidence(retriever, items):
    queries = []
    for it in items:
        text = (it["question"] + " " + it["answer"]).strip() if it["type"] == "question" else (it["claim"] + " " + it["quote"]).strip()
        queries.append(text or "question")
    return [[retriever.chunks[i] for _, i in ranked] for ranked in retriever.search(queries, EVIDENCE_K)]


def fact_user_message(items, evidence):
    blocks = []
    for n, (it, ev) in enumerate(zip(items, evidence), 1):
        if it["type"] == "question":
            head = "ITEM %d (customer question)\nCustomer asked: %s\nRep's answer: %s" % (n, it["question"], it["answer"] or "(no answer given)")
        else:
            head = "ITEM %d (statement made by the rep)\nStatement: %s" % (n, it["claim"])
        ev_text = "\n".join("[%s | %s] %s" % (c["source"], c["heading"].split(" > ")[-1], c["text"]) for c in ev) \
            or "(no matching product information found)"
        blocks.append(head + "\nEVIDENCE:\n" + ev_text)
    return "\n\n".join(blocks) + "\n\n" + FACT_TASK


def audit_verdicts(items, evidence, results, audit):
    """Downgrade accurate/inaccurate verdicts that do not cite verifiable approved text."""
    by_id = {}
    for r in results or []:
        try:
            by_id[int(r.get("id"))] = dict(r)
        except (TypeError, ValueError):
            continue
    for n, (it, ev) in enumerate(zip(items, evidence), 1):
        r = by_id.get(n)
        if r is None:
            continue
        verdict = str(r.get("verdict", "")).strip().lower()
        r["approved_verified"] = None
        if verdict in ("accurate", "inaccurate"):
            res = verify_quote(r.get("approved_quote", ""), None, make_chunk_index(ev))
            r["approved_verified"] = res["status"] in STATUS_OK
            if not r["approved_verified"]:
                label = it["question"] or it["claim"]
                audit.append("Fact verdict '%s' changed to 'unsupported' (no approved quote could be verified): %s" % (verdict, label[:70]))
                r["verdict"], r["downgraded"] = "unsupported", True
    return list(by_id.values())


# ============================================================ scoring with evidence rules
def clamp(v, lo, hi):
    return max(lo, min(v, hi))


def make_row(rid, name, score, maximum, by, evidence=None, confidence="", missing="", improvement="", audit=""):
    return {"id": rid, "name": name, "score": score, "max": maximum, "by": by, "evidence": evidence or [],
            "confidence": confidence, "missing": missing, "improvement": improvement, "audit": audit}


def conf(ok):
    return "high" if ok >= 2 else "medium" if ok == 1 else "low"


def ai_row(rid, name, maximum, obj, index, ledger, audit, exempt=False):
    if not isinstance(obj, dict):
        return make_row(rid, name, None, maximum, "AI agent", audit="The agent did not return this score.")
    ev, ok = verify_list(obj.get("evidence"), index)
    ledger.add("%s %s" % (rid, name), ev)
    score, note = clamp(to_int(obj.get("score")), 0, maximum), ""
    if score > maximum // 2 and ok == 0 and not exempt:
        note = "Score %d lowered to %d: no verified quote supports more than half marks." % (score, maximum // 2)
        audit.append("%s %s: %s" % (rid, name, note))
        score = maximum // 2
    return make_row(rid, name, score, maximum, "AI agent", ev, conf(ok), str(obj.get("missing", "")),
                    str(obj.get("improvement", "")), note)


def score_all(out, metrics, fstats, index, ledger, audit):
    """Build the scorecard from the agents' verified findings."""
    disc, sol, clo, comp = out.get("discovery"), out.get("solution"), out.get("closing"), out.get("compliance")
    rows = [
        ai_row("C1", "Opening and agenda", 8, get(disc, "opening"), index, ledger, audit),
        ai_row("C2", "Pain area identification", 12, get(disc, "pain"), index, ledger, audit),
    ]

    # C3 MEDDIC: an element counts only with a verified quote
    meddic = {}
    if isinstance(get(disc, "meddic"), dict):
        found_ev = []
        for key, label in MEDDIC_KEYS:
            info = disc["meddic"].get(key) if isinstance(disc["meddic"].get(key), dict) else {}
            ev, ok = verify_list(info.get("evidence"), index)
            claimed = bool(info.get("covered"))
            covered = claimed and ok > 0
            if claimed and not covered:
                audit.append("C3 MEDDIC %s: claimed but no quote could be verified, so it is not counted." % label)
            if covered:
                found_ev.extend(ev)
                ledger.add("C3 MEDDIC %s" % label, ev)
            meddic[key] = {"label": label, "covered": covered, "claimed": claimed, "evidence": ev if covered else []}
        n_found = sum(1 for v in meddic.values() if v["covered"])
        missing = [v["label"] for v in meddic.values() if not v["covered"]]
        rows.append(make_row("C3", "MEDDIC qualification", round(core.MEDDIC_MAX * n_found / len(MEDDIC_KEYS)), core.MEDDIC_MAX,
                             "calculated", found_ev, conf(n_found), ("Missing: " + ", ".join(missing)) if missing else "",
                             ("Ask about: " + ", ".join(missing)) if missing else ""))
    else:
        rows.append(make_row("C3", "MEDDIC qualification", None, core.MEDDIC_MAX, "calculated", audit="The agent did not run."))

    rows.append(ai_row("C4", "Value and solution fit", 8, get(sol, "value"), index, ledger, audit))
    objs = get(sol, "objections")
    no_objections = isinstance(objs, list) and len(objs) == 0  # nothing to quote, so full marks need no quote
    rows.append(ai_row("C5", "Objection handling", 12, get(sol, "objection_handling"), index, ledger, audit, exempt=no_objections))
    rows.append(ai_row("C6", "Price handling and anchoring", 8, get(sol, "price"), index, ledger, audit))

    # C7 Next meeting: a level above 'none' needs a verified quote
    next_step = {"level": "none", "evidence": []}
    if isinstance(clo, dict):
        level = str(clo.get("next_step_level", "none")).strip().lower()
        if level not in NEXT_STEP_POINTS:
            level = "vague" if level else "none"
        ev, ok = verify_list(clo.get("evidence"), index)
        if level != "none" and ok == 0:
            audit.append("C7 Next meeting: level '%s' lowered to 'none' because no quote could be verified." % level)
            level = "none"
        ledger.add("C7 Next meeting", ev)
        next_step = {"level": level, "evidence": ev}
        rows.append(make_row("C7", "Next meeting booked", NEXT_STEP_POINTS[level], core.NEXT_STEP_MAX, "calculated", ev, conf(ok),
                             str(clo.get("missing", "")),
                             "" if level == "dated_with_owner_and_agenda" else "Agree a date or time, who does what, and what the meeting covers before ending."))
    else:
        rows.append(make_row("C7", "Next meeting booked", None, core.NEXT_STEP_MAX, "calculated", audit="The agent did not run."))

    # C8 Listening: measured from the transcript
    pts, note = core.listening_score(metrics)
    rows.append(make_row("C8", "Listening and talk balance", pts, core.LISTEN_MAX, "measured", confidence="high", missing=note,
                         improvement="" if pts == core.LISTEN_MAX else "Aim for the rep to speak 35 to 50 percent, with short turns."))

    # C9 Answers: from the fact check
    if fstats is None:
        rows.append(make_row("C9", "Answers accurate and complete", None, core.ANSWERS_MAX, "calculated", audit="The fact check did not run."))
    elif fstats["q_total"] + fstats["stmt_total"] == 0:
        rows.append(make_row("C9", "Answers accurate and complete", 5, core.ANSWERS_MAX, "calculated",
                             audit="Nothing was found to check, so a neutral score was given."))
    else:
        c = fstats["counts"]
        rows.append(make_row("C9", "Answers accurate and complete", min(fstats["points"], core.ANSWERS_MAX), core.ANSWERS_MAX, "calculated",
                             confidence="high",
                             missing="Questions answered %d/%d. Statements checked %d: accurate %d, inaccurate %d, not in playbook %d." % (
                                 fstats["q_answered"], fstats["q_total"], fstats["stmt_total"], c.get("accurate", 0),
                                 c.get("inaccurate", 0), c.get("unsupported", 0)),
                             improvement="" if fstats["points"] >= core.ANSWERS_MAX else "Answer every question from the products and FAQ files; say 'I will confirm' when unsure."))

    # C10 Guardrails: only flags with a verified quote count
    flags, unverified = [], []
    if isinstance(comp, dict):
        for f in (comp.get("flags") or []):
            if not isinstance(f, dict):
                continue
            ev, ok = verify_list(f.get("evidence"), index)
            sev = "serious" if str(f.get("severity", "")).strip().lower() == "serious" else "minor"
            entry = {"issue": str(f.get("issue", "")), "severity": sev, "evidence": ev, "fix": str(f.get("fix", ""))}
            if ok > 0:
                ledger.add("Guardrail: " + entry["issue"][:50], ev)
                flags.append(entry)
            else:
                unverified.append(entry)
                audit.append("Guardrail flag excluded, quote not found in the transcript: %s" % entry["issue"][:70])
        serious = sum(1 for f in flags if f["severity"] == "serious")
        minor = len(flags) - serious
        rows.append(make_row("C10", "Guardrail compliance", max(0, core.GUARDRAIL_MAX - 2 * serious - minor), core.GUARDRAIL_MAX, "calculated",
                             confidence="high", missing="%d serious and %d minor breaches with verified quotes." % (serious, minor),
                             improvement="" if not flags else "Follow the must-not list."))
    else:
        serious = 0
        rows.append(make_row("C10", "Guardrail compliance", None, core.GUARDRAIL_MAX, "calculated", audit="The agent did not run."))

    scored = [r for r in rows if r["score"] is not None]
    possible = sum(r["max"] for r in scored)
    raw_total = round(100 * sum(r["score"] for r in scored) / possible) if possible else 0
    capped = serious > 0 and raw_total > CAP_WITH_SERIOUS_BREACH
    total = min(raw_total, CAP_WITH_SERIOUS_BREACH) if serious > 0 else raw_total
    return {"rows": rows, "raw_total": raw_total, "total": total, "capped": capped, "incomplete": len(scored) < len(rows),
            "meddic": meddic, "next_step": next_step, "flags": flags, "unverified_flags": unverified}


def build_findings(scores, fstats, objections):
    """Plain-text findings with ids, shown to the Coach Agent. Returns (text, set_of_ids)."""
    lines, ids = [], set()

    def add(fid, text):
        ids.add(fid)
        lines.append("%s: %s" % (fid, text))

    for r in scores["rows"]:
        if r["score"] is None:
            continue
        detail = r["missing"] or r["improvement"]
        add(r["id"], "%s %d/%d (confidence %s). %s" % (r["name"], r["score"], r["max"], r["confidence"] or "n/a", detail))
    for i, f in enumerate(scores["flags"], 1):
        q = f["evidence"][0]["quote"] if f["evidence"] else ""
        add("G%d" % i, '[%s] %s. Rep said: "%s"' % (f["severity"], f["issue"], q))
    if fstats:
        for n, (it, res) in enumerate(fstats["paired"], 1):
            if res["verdict"] in ("inaccurate", "unsupported", "not_answered"):
                text = it["question"] or it["claim"]
                add("F%d" % n, "[%s] %s. Approved: %s" % (res["verdict"], text[:100], str(res.get("approved_quote") or res.get("recommended_answer") or "")[:140]))
    for i, o in enumerate(objections, 1):
        add("O%d" % i, "[%s] %s" % ("handled well" if o.get("handled_well") else "needs work", o.get("objection", "")))
    return "\n".join(lines), ids


# ============================================================ the orchestrator
def analyze_v4(transcript, client, model, fact_retriever, rep=None, parallel=3, log=print):
    turns = core.parse_turns(transcript)
    if not turns:
        raise CoachError("No lines written as 'Name: what they said' were found in the transcript.")
    speakers = list(dict.fromkeys(sp for sp, _ in turns))
    if rep not in speakers:
        rep = speakers[0]
    metrics = core.conversation_metrics(turns, rep)
    index = make_turn_index(turns)
    numbered = "\n".join("[T%d] %s: %s" % (t["n"], t["speaker"], t["text"]) for t in index)
    case = {"rep": rep, "numbered": numbered}
    know = agent_knowledge()
    ledger, audit = Ledger(), []

    # ---- wave 1: specialist agents in parallel
    log("Wave 1: five specialist agents (up to %d at a time)" % max(1, parallel))
    wave1 = run_wave(client, model, [
        ("Discovery Agent", DISCOVERY_SYSTEM, user_message(case, know["discovery"], DISCOVERY_TASK)),
        ("Solution & Objection Agent", SOLUTION_SYSTEM, user_message(case, know["solution"], SOLUTION_TASK)),
        ("Closing Agent", CLOSING_SYSTEM, user_message(case, know["closing"], CLOSING_TASK)),
        ("Compliance Agent", COMPLIANCE_SYSTEM, user_message(case, know["compliance"], COMPLIANCE_TASK)),
        ("Evidence Collector Agent", CLAIMS_SYSTEM, user_message(case, know["claims"], CLAIMS_TASK)),
    ], parallel, log)
    agents = [dict(name=r["name"], ok=r["ok"], seconds=r["seconds"], error=r["error"]) for r in wave1.values()]
    out = {"discovery": wave1["Discovery Agent"]["data"], "solution": wave1["Solution & Objection Agent"]["data"],
           "closing": wave1["Closing Agent"]["data"], "compliance": wave1["Compliance Agent"]["data"]}
    claims = wave1["Evidence Collector Agent"]["data"]

    # ---- evidence audit of claims, then wave 2: fact check with retrieved evidence
    fstats, items = None, []
    if isinstance(claims, dict):
        items = build_fact_items(claims, index, ledger, audit)
        if items:
            log("Wave 2: Fact-Check Agent (%d items against products and FAQ)" % len(items))
            evidence = fact_evidence(fact_retriever, items)
            w2 = run_wave(client, model, [("Fact-Check Agent", FACT_SYSTEM, fact_user_message(items, evidence))], 1, log)
            agents.append(dict(name="Fact-Check Agent", ok=w2["Fact-Check Agent"]["ok"], seconds=w2["Fact-Check Agent"]["seconds"],
                               error=w2["Fact-Check Agent"]["error"]))
            fdata = w2["Fact-Check Agent"]["data"]
            if isinstance(fdata, dict):
                results = audit_verdicts(items, evidence, fdata.get("results") or [], audit)
                fstats = core.validation_stats(items, results)
                for n, (it, res) in enumerate(fstats["paired"], 1):
                    it["evidence_chunks"] = [c["source"] + " > " + c["heading"].split(" > ")[-1] for c in evidence[n - 1]]
        else:
            fstats = core.validation_stats([], [])

    # ---- scoring
    scores = score_all(out, metrics, fstats, index, ledger, audit)
    objections = []
    for o in (get(out["solution"], "objections") or []):
        if isinstance(o, dict):
            ev, ok = verify_list(o.get("evidence"), index)
            ledger.add("Objection: " + str(o.get("objection", ""))[:50], ev)
            objections.append(dict(o, evidence=ev))

    # ---- wave 3: coach, based on verified findings only
    findings_text, finding_ids = build_findings(scores, fstats, objections)
    coach, coaching, strengths = None, [], []
    log("Wave 3: Coach Agent")
    w3 = run_wave(client, model, [("Coach Agent", COACH_SYSTEM,
                  "KNOWLEDGE FOR YOUR ROLE:\n" + know["coach"] + "\n\nVERIFIED FINDINGS:\n" + findings_text + "\n\n" + COACH_TASK)], 1, log)
    agents.append(dict(name="Coach Agent", ok=w3["Coach Agent"]["ok"], seconds=w3["Coach Agent"]["seconds"], error=w3["Coach Agent"]["error"]))
    coach = w3["Coach Agent"]["data"]
    if isinstance(coach, dict):
        def valid_refs(refs):
            refs = refs if isinstance(refs, list) else []
            return [str(r) for r in refs if str(r) in finding_ids]
        for s in (coach.get("strengths") or [])[:4]:
            if isinstance(s, dict):
                strengths.append({"text": str(s.get("text", "")), "based_on": valid_refs(s.get("based_on"))})
        for c in (coach.get("coaching") or [])[:3]:
            if isinstance(c, dict):
                refs = valid_refs(c.get("based_on"))
                if not refs:
                    audit.append("Coaching item has no valid finding reference: %s" % str(c.get("focus", ""))[:60])
                coaching.append(dict(c, based_on=refs))

    total_q, ok_q = ledger.totals()
    fact_items = []
    if fstats:
        keys = ("verdict", "reason", "approved_quote", "source", "recommended_answer", "approved_verified")
        for it, res in fstats["paired"]:
            fact_items.append(dict(it, **{k: res.get(k) for k in keys}))
    used = sorted({c for it, _ in (fstats["paired"] if fstats else []) for c in it.get("evidence_chunks", [])})
    return {
        "rep": rep, "metrics": metrics, "scores": scores, "objections": objections, "fstats": fstats,
        "fact_items": fact_items, "coaching": coaching, "strengths": strengths,
        "checklist": [str(x) for x in (get(out["closing"], "next_meeting_checklist") or [])],
        "ledger": ledger.rows, "evidence_total": total_q, "evidence_verified": ok_q, "audit": audit, "agents": agents,
        "knowledge_used": used, "method": fact_retriever.method,
    }


# ============================================================ report
def render_report(d):
    sc, m, fs = d["scores"], d["metrics"], d["fstats"]
    L = ["# Meeting Coach Report (v4: multi-agent, evidence-based)\n"]
    L.append("## Overall: %d/100 - %s\n" % (sc["total"], band(sc["total"])))
    if sc["capped"]:
        L.append("Capped at %d because of a serious guardrail breach with a verified quote (uncapped: %d).\n" % (CAP_WITH_SERIOUS_BREACH, sc["raw_total"]))
    if sc["incomplete"]:
        L.append("PARTIAL RESULT: some agents failed, so the total is scaled from the criteria that were scored.\n")
    pct = round(100 * d["evidence_verified"] / d["evidence_total"]) if d["evidence_total"] else 0
    L.append("Evidence quality: %d of %d cited quotes verified in the source text (%d%%). Sales rep: %s.\n" % (
        d["evidence_verified"], d["evidence_total"], pct, d["rep"]))

    L.append("## Agents")
    for a in d["agents"]:
        L.append("- %s: %s, %.1fs%s" % (a["name"], "ok" if a["ok"] else "FAILED", a["seconds"], "" if a["ok"] else " (" + a["error"] + ")"))

    L.append("\n## Scorecard")
    for r in sc["rows"]:
        if r["score"] is None:
            L.append("- **%s %s: not scored** (%s)" % (r["id"], r["name"], r["audit"]))
            continue
        L.append("- **%s %s: %d/%d** (%s, confidence %s)" % (r["id"], r["name"], r["score"], r["max"], r["by"], r["confidence"] or "n/a"))
        for ev in r["evidence"]:
            L.append("  - Evidence: %s" % fmt_ev(ev))
        if r["missing"]:
            L.append("  - Note: %s" % r["missing"])
        if r["improvement"]:
            L.append("  - To improve: %s" % r["improvement"])
        if r["audit"]:
            L.append("  - Audit: %s" % r["audit"])

    L.append("\n## Who talks and who listens (measured)")
    for name, share in m["share"].items():
        L.append("- %s%s: %d%% of the words, about %d questions asked, longest turn %d words" % (
            name, " (rep)" if name == m["rep"] else "", share, m["questions"].get(name, 0), m["longest_turn_words"].get(name, 0)))

    L.append("\n## MEDDIC (each element needs a verified quote)")
    for key, label in MEDDIC_KEYS:
        v = sc["meddic"].get(key)
        if not v:
            L.append("- %s: not checked" % label)
        elif v["covered"]:
            L.append("- %s: FOUND - %s" % (label, fmt_ev(v["evidence"][0])))
        else:
            L.append("- %s: MISSING%s" % (label, " (claimed by the agent but not verifiable)" if v["claimed"] else ""))
    L.append("- Next-meeting level: %s" % sc["next_step"]["level"].replace("_", " "))

    L.append("\n## What went well")
    for s in d["strengths"]:
        L.append("- %s%s" % (s["text"], " [based on %s]" % ", ".join(s["based_on"]) if s["based_on"] else ""))

    L.append("\n## Objections")
    if not d["objections"]:
        L.append("- None raised.")
    for i, o in enumerate(d["objections"], 1):
        L.append("- O%d %s (%s)" % (i, o.get("objection", ""), "handled well" if o.get("handled_well") else "needs work"))
        for ev in o["evidence"][:2]:
            L.append("  - Evidence: %s" % fmt_ev(ev))
        L.append("  - What happened: %s" % o.get("what_happened", ""))
        if not o.get("handled_well") and o.get("better_response"):
            L.append("  - Better response: %s" % o["better_response"])

    L.append("\n## Data validation: answers checked against product information")
    if fs is None:
        L.append("- The fact check did not run.")
    else:
        L.append("Questions answered: %d/%d. Statements checked: %d." % (fs["q_answered"], fs["q_total"], fs["stmt_total"]))
        label = {"accurate": "ACCURATE", "inaccurate": "INACCURATE", "unsupported": "NOT IN PLAYBOOK",
                 "not_answered": "NOT ANSWERED", "unchecked": "NOT CHECKED"}
        for n, (it, res) in enumerate(fs["paired"], 1):
            head = ("Customer asked: " + it["question"]) if it["type"] == "question" else ("Rep claimed: " + it["claim"])
            L.append("- F%d [%s] %s" % (n, label.get(res["verdict"], res["verdict"]), head))
            for ev in it.get("evidence", [])[:2]:
                L.append("  - Transcript: %s" % fmt_ev(ev))
            if res.get("reason"):
                L.append("  - Why: %s" % res["reason"])
            if res["verdict"] in ("accurate", "inaccurate") and res.get("approved_quote"):
                L.append('  - Approved text: "%s" (%s) [%s]' % (res["approved_quote"], res.get("source", ""),
                                                                "verified" if res.get("approved_verified") else "not verified"))
            if res["verdict"] in ("inaccurate", "unsupported", "not_answered") and res.get("recommended_answer"):
                L.append("  - Say instead: %s" % res["recommended_answer"])

    L.append("\n## Guardrail flags (verified quotes only)")
    if not sc["flags"]:
        L.append("- None.")
    for i, f in enumerate(sc["flags"], 1):
        L.append("- G%d **%s** [%s]" % (i, f["issue"], f["severity"]))
        for ev in f["evidence"][:2]:
            L.append("  - Evidence: %s" % fmt_ev(ev))
        L.append("  - Say instead: %s" % f["fix"])
    if sc["unverified_flags"]:
        L.append("\nUnverified findings (quote not found, not scored): " + "; ".join(f["issue"] for f in sc["unverified_flags"]))

    L.append("\n## Coaching (each item names the findings it is based on)")
    for i, c in enumerate(d["coaching"], 1):
        L.append("%d. **%s** - %s [based on %s]" % (i, c.get("focus", ""), c.get("why", ""), ", ".join(c["based_on"]) or "no valid reference"))
        L.append("   - Try: %s" % c.get("try_next_time", ""))
        L.append("   - Example: \"%s\"" % c.get("example_line", ""))

    L.append("\n## Checklist for the next meeting")
    for x in d["checklist"]:
        L.append("- [ ] %s" % x)

    L.append("\n## Evidence ledger")
    for r in d["ledger"]:
        L.append("- %s | %s | %s" % (r["id"], r["finding"], fmt_ev(r)))

    L.append("\n## Audit log (what the evidence check changed)")
    if not d["audit"]:
        L.append("- No changes were needed.")
    for a in d["audit"]:
        L.append("- %s" % a)

    L.append("\n## Product knowledge consulted by the Fact-Check Agent (retrieved by %s)" % d["method"])
    for k in d["knowledge_used"]:
        L.append("- %s" % k)
    L.append("\n*AI-generated review. A person should check it before acting on it.*")
    return "\n".join(L)


# ============================================================ main
def main():
    ap = argparse.ArgumentParser(description="Multi-agent, evidence-based meeting review.")
    ap.add_argument("transcript", help="text file with lines written as 'Name: what they said'")
    ap.add_argument("--rep", help="the sales rep's name as written in the transcript (default: first speaker)")
    ap.add_argument("--parallel", type=int, default=int(os.environ.get("MAX_PARALLEL", "3")),
                    help="how many agents may run at once (use 1 if your API limits requests)")
    args = ap.parse_args()
    try:
        transcript = Path(args.transcript).read_text(encoding="utf-8")
        _, chunks = core.load_brain()
        fact_chunks = [c for c in chunks if c["source"] in FACT_SOURCES]
        client, model = core.make_client()
        retriever = core.Retriever(client, core.get_embed_model(), fact_chunks)
        print("Model: %s | product-knowledge search: %s" % (model, retriever.method))
        data = analyze_v4(transcript, client, model, retriever, args.rep, args.parallel)
    except CoachError as e:
        sys.exit(str(e))
    except FileNotFoundError as e:
        sys.exit("Cannot find file: %s" % e.filename)
    report = render_report(data)
    print("\n" + report)
    Path("coach_report.md").write_text(report, encoding="utf-8")
    Path("coach_result.json").write_text(json.dumps(data, indent=2, default=str), encoding="utf-8")
    print("\nSaved coach_report.md and coach_result.json")


if __name__ == "__main__":
    main()
