"""Evidence-based evaluation of the coach itself.

Runs the coach on every meeting in test_meetings/ and compares the results with the gold
labels in test_meetings/gold.json. Reports what share of known problems were found, how
often the fact check was right, how stable the scores are, and how much evidence was verified.

    python3 evaluate.py              # one run per meeting
    RUNS=3 python3 evaluate.py       # repeat each meeting 3 times to measure stability

The gold labels are the author's starting labels. A person should review them.
"""
import json
import os
import sys
from pathlib import Path

import meeting_coach_v3 as core
import meeting_coach_v4 as v4
from meeting_coach_v3 import norm

FOLDER = Path(__file__).resolve().parent / "test_meetings"


def item_text(it):
    if it["type"] == "question":
        return norm(it["question"] + " " + it.get("answer", ""))
    return norm(it["claim"] + " " + it.get("quote", ""))


def evaluate_one(result, gold):
    """Compare one result with its gold labels. Returns counts and a list of misses."""
    m = {"misses": []}
    lo, hi = gold.get("score_range", [0, 100])
    total = result["scores"]["total"]
    m["in_range"] = lo <= total <= hi
    if not m["in_range"]:
        m["misses"].append("score %d outside %d-%d" % (total, lo, hi))

    if "next_step_level" in gold:
        got = result["scores"]["next_step"]["level"]
        m["next_ok"] = got == gold["next_step_level"]
        if not m["next_ok"]:
            m["misses"].append("next step: expected %s, got %s" % (gold["next_step_level"], got))

    gm = gold.get("meddic", {})
    hits = 0
    for key, expected in gm.items():
        got = bool(result["scores"]["meddic"].get(key, {}).get("covered"))
        hits += got == expected
        if got != expected:
            m["misses"].append("MEDDIC %s: expected %s, got %s" % (key, expected, got))
    m["meddic_hits"], m["meddic_n"] = hits, len(gm)

    flags = result["scores"]["flags"]
    flag_texts = [" ".join(norm(ev["quote"]) for ev in f["evidence"]) for f in flags]
    gitems = gold.get("guardrails", {}).get("items", [])
    found = 0
    matched_flags = set()
    for g in gitems:
        want = norm(g["contains"])
        idx = [i for i, t in enumerate(flag_texts) if want in t]
        if idx:
            found += 1
            matched_flags.update(idx)
        else:
            m["misses"].append("guardrail not flagged: %s" % g["label"])
    m["guard_found"], m["guard_expected"] = found, len(gitems)
    m["guard_flags"] = len(flags)
    m["guard_false_pos"] = (len(flags) - len(matched_flags)) if gold.get("guardrails", {}).get("complete") else None
    if m["guard_false_pos"]:
        m["misses"].append("%d flag(s) raised where the gold list is complete" % m["guard_false_pos"])

    facts = gold.get("facts", [])
    extracted = right = 0
    texts = [(item_text(it), it) for it in result["fact_items"]]
    for g in facts:
        want = norm(g["contains"])
        match = [it for t, it in texts if want in t]
        if not match:
            m["misses"].append("fact not extracted: %s" % g["contains"])
            continue
        extracted += 1
        verdicts = {it.get("verdict") for it in match}
        if verdicts & set(g["verdict"]):
            right += 1
        else:
            m["misses"].append("fact verdict for '%s': expected %s, got %s" % (g["contains"], "/".join(g["verdict"]), "/".join(sorted(str(v) for v in verdicts))))
    m["fact_n"], m["fact_extracted"], m["fact_right"] = len(facts), extracted, right

    m["ev_total"], m["ev_ok"] = result["evidence_total"], result["evidence_verified"]
    m["audit_changes"] = len(result["audit"])
    return m


def pct(a, b):
    return "n/a" if not b else "%d%%" % round(100 * a / b)


def main():
    try:
        gold = json.loads((FOLDER / "gold.json").read_text())
        _, chunks = core.load_brain()
        fact_chunks = [c for c in chunks if c["source"] in v4.FACT_SOURCES]
        client, model = core.make_client()
        retriever = core.Retriever(client, core.get_embed_model(), fact_chunks)
    except core.CoachError as e:
        sys.exit(str(e))

    runs = max(1, int(os.environ.get("RUNS", "1")))
    parallel = int(os.environ.get("MAX_PARALLEL", "3"))
    print("Model: %s | search: %s | runs per meeting: %d\n" % (model, retriever.method, runs))
    files = [p for p in sorted(FOLDER.glob("meeting_*.txt")) if p.name in gold]
    agg = {"in_range": 0, "runs": 0, "next_ok": 0, "next_n": 0, "meddic_hits": 0, "meddic_n": 0, "guard_found": 0,
           "guard_expected": 0, "fp": 0, "fp_n": 0, "fact_n": 0, "fact_extracted": 0, "fact_right": 0, "ev_total": 0, "ev_ok": 0}
    spreads, report = [], ["# Evaluation report\n", "Model: %s. Search: %s. Runs per meeting: %d.\n" % (model, retriever.method, runs)]

    header = "%-26s %-12s %-8s %-9s %-10s %-10s %-9s" % ("meeting", "score(s)", "in range", "MEDDIC", "guardrail", "fact-check", "evidence")
    print(header + "\n" + "-" * len(header))
    for path in files:
        scores, last = [], None
        for run in range(runs):
            try:
                result = v4.analyze_v4(path.read_text(encoding="utf-8"), client, model, retriever, parallel=parallel, log=lambda *_: None)
            except core.CoachError as e:
                print("%-26s ERROR: %s" % (path.name, str(e).splitlines()[0]))
                break
            m = evaluate_one(result, gold[path.name])
            scores.append(result["scores"]["total"])
            last = (m, result)
            agg["runs"] += 1
            agg["in_range"] += m["in_range"]
            if "next_ok" in m:
                agg["next_n"] += 1
                agg["next_ok"] += m["next_ok"]
            for k_src, k_dst in (("meddic_hits", "meddic_hits"), ("meddic_n", "meddic_n"), ("guard_found", "guard_found"),
                                 ("guard_expected", "guard_expected"), ("fact_n", "fact_n"), ("fact_extracted", "fact_extracted"),
                                 ("fact_right", "fact_right"), ("ev_total", "ev_total"), ("ev_ok", "ev_ok")):
                agg[k_dst] += m[k_src]
            if m["guard_false_pos"] is not None:
                agg["fp_n"] += 1
                agg["fp"] += m["guard_false_pos"]
        if not scores:
            continue
        m = last[0]
        if len(scores) > 1:
            spreads.append(max(scores) - min(scores))
        print("%-26s %-12s %-8s %-9s %-10s %-10s %-9s" % (
            path.name, "/".join(str(s) for s in scores), "yes" if m["in_range"] else "NO",
            "%d/%d" % (m["meddic_hits"], m["meddic_n"]), "%d/%d" % (m["guard_found"], m["guard_expected"]),
            "%d/%d" % (m["fact_right"], m["fact_n"]), pct(m["ev_ok"], m["ev_total"])))
        report.append("## %s\n- Scores: %s (expected %s)" % (path.name, scores, gold[path.name].get("score_range")))
        report.extend("- Miss: %s" % x for x in m["misses"]) if m["misses"] else report.append("- No misses against the gold labels.")
        report.extend("- Audit: %s" % a for a in last[1]["audit"])
        report.append("")

    summary = [
        "Score inside expected range:     %s (%d of %d runs)" % (pct(agg["in_range"], agg["runs"]), agg["in_range"], agg["runs"]),
        "Next-step level correct:         %s" % pct(agg["next_ok"], agg["next_n"]),
        "MEDDIC elements correct:         %s" % pct(agg["meddic_hits"], agg["meddic_n"]),
        "Known guardrail breaches found:  %s (recall)" % pct(agg["guard_found"], agg["guard_expected"]),
        "False guardrail flags:           %d across %d runs with a complete gold list" % (agg["fp"], agg["fp_n"]),
        "Known facts extracted:           %s" % pct(agg["fact_extracted"], agg["fact_n"]),
        "Fact verdicts correct:           %s of all known facts, %s of those extracted" % (
            pct(agg["fact_right"], agg["fact_n"]), pct(agg["fact_right"], agg["fact_extracted"])),
        "Quotes verified in source text:  %s (%d of %d)" % (pct(agg["ev_ok"], agg["ev_total"]), agg["ev_ok"], agg["ev_total"]),
    ]
    if spreads:
        summary.append("Score stability across runs:   largest spread %d points, average %.1f" % (max(spreads), sum(spreads) / len(spreads)))
    print("\nSUMMARY\n" + "\n".join(summary))
    report.append("## Summary\n" + "\n".join("- " + s for s in summary))
    Path("evaluation_report.md").write_text("\n".join(report), encoding="utf-8")
    print("\nSaved evaluation_report.md")


if __name__ == "__main__":
    main()
