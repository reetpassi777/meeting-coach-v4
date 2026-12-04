"""Meeting Coach v3.

What it does, in order:
  1. Loads the "brain": a playbook plus products, FAQ, objections, techniques, must/must-not.
  2. Measures the conversation in code: who talked how much, questions asked, longest turn.
  3. Asks the AI to judge the meeting against the playbook (pain, MEDDIC, objections, price...).
  4. Fact-checks what the rep said against the products and FAQ files (data validation).
  5. Calculates the final score in code, applies caps, checks quotes, writes the report.

Setup (any OpenAI-compatible provider):
    python3 -m pip install openai
    export LLM_API_KEY="your-key"
    export LLM_BASE_URL="https://integrate.api.nvidia.com/v1"
    export LLM_MODEL="chat-model-name"
    export EMBED_MODEL="embedding-model-name"     # optional; keyword search is used without it

Run:
    python3 meeting_coach_v3.py test_meetings/meeting_2_good.txt
    python3 meeting_coach_v3.py some_meeting.txt --rep Rahul
"""
import argparse
import hashlib
import json
import math
import os
import re
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
BRAIN_DIR = HERE / "brain"
CACHE_FILE = HERE / "embeddings_cache.json"
ALWAYS_ON = ["00_playbook_and_scoring.md", "04_techniques.md", "05_must_and_must_not.md"]

EMBED_BATCH = 16
TOP_K = 8            # knowledge chunks shown to the AI for the main review
EVIDENCE_K = 4       # chunks of product information used to check each statement
MAX_ITEMS = 25       # most statements/questions fact-checked per meeting
KEYWORD_MIN = 1.0    # minimum keyword score to count as a match
CAP_WITH_SERIOUS_BREACH = 79

# Criteria the AI judges (name, max points). Must match the playbook's rubric.
AI_CRITERIA = [
    ("Opening and agenda", 8),
    ("Pain area identification", 12),
    ("Value and solution fit", 8),
    ("Objection handling", 12),
    ("Price handling and anchoring", 8),
]
MEDDIC_KEYS = [
    ("metrics", "Metrics"),
    ("economic_buyer", "Economic buyer"),
    ("decision_criteria", "Decision criteria"),
    ("decision_process", "Decision process"),
    ("champion", "Champion"),
]
MEDDIC_MAX = 15
NEXT_STEP_MAX = 12
NEXT_STEP_POINTS = {"none": 0, "vague": 3, "dated": 8, "dated_with_owner_and_agenda": 12}
LISTEN_MAX = 10
ANSWERS_MAX = 10
GUARDRAIL_MAX = 5

STOPWORDS = set(
    "the and but for with are was were been this that you your our they them have has had "
    "not can will would should could what which who how when where there then than also just "
    "very from its let one all any get got out about into over some more like okay sure".split()
)
SYNONYMS = {
    "cost": "price", "costs": "price", "expensive": "price", "cheaper": "price",
    "cheap": "price", "discount": "price", "budget": "price", "dollars": "price",
    "safe": "secure", "safety": "secure", "compliant": "compliance", "certified": "certification",
    "deadline": "timeline", "weeks": "timeline", "months": "timeline", "delivery": "timeline",
    "competitor": "vendor", "supplier": "vendor", "provider": "vendor",
    "engineers": "employees", "staff": "employees", "headcount": "employees", "developers": "employees",
}
SUFFIXES = ("ing", "ity", "ies", "ed", "es", "ly", "s", "e", "y")


class CoachError(Exception):
    """A problem we can explain to the user in one message."""


# ============================================================ prompts
ANALYSIS_SYSTEM = """You are a meeting coach for a company. You review a meeting transcript and judge it ONLY against the PLAYBOOK, TECHNIQUES and MUST/MUST-NOT rules you are given.

Rules you must follow:
- Base every judgement on evidence from the transcript. Keep quotes short and copy them exactly.
- Score only the criteria you are asked to score. The program calculates the rest.
- Never invent company or product facts. You are not fact-checking here; list what the rep said so it can be checked later.
- Flag every statement that breaks the must-not list, quote it exactly, and mark it serious or minor as defined there.
- List EVERY objection or concern the customer raised, including mild ones such as price ('higher than expected').
- Coaching must be specific, respectful and about behaviour, with example wording for next time.
- Return ONLY valid JSON, with no text before or after it."""

ANALYSIS_SCHEMA = """Score ONLY these five criteria, using these exact names and maximum points:
%s

Return ONLY valid JSON in exactly this shape:
{
  "meeting_type": "sales | support | internal | other",
  "criteria": [
    {"name": "exact criterion name", "score": 0, "max": 0,
     "evidence": "short quote or observation", "improvement": "one concrete suggestion"}
  ],
  "meddic": {
    "metrics": {"covered": false, "evidence": "quote or empty"},
    "economic_buyer": {"covered": false, "evidence": ""},
    "decision_criteria": {"covered": false, "evidence": ""},
    "decision_process": {"covered": false, "evidence": ""},
    "champion": {"covered": false, "evidence": ""}
  },
  "next_step_level": "none | vague | dated | dated_with_owner_and_agenda",
  "next_step_evidence": "quote from the end of the meeting",
  "strengths": ["what went well"],
  "objections": [
    {"objection": "what the customer raised", "handled_well": true,
     "what_happened": "how it was handled", "better_response": "example wording, or empty if handled well"}
  ],
  "customer_questions": [
    {"question": "a question the customer asked", "answered": true,
     "rep_answer": "what the rep answered, as a short quote"}
  ],
  "rep_claims": [
    {"claim": "a factual statement the rep made about the company, products, abilities, security, timelines, pricing or results"}
  ],
  "guardrail_flags": [
    {"issue": "which must-not rule", "severity": "serious | minor",
     "evidence": "exact quote", "fix": "what to say instead"}
  ],
  "coaching": [
    {"focus": "skill to work on", "why": "why it matters",
     "try_next_time": "what to do", "example_line": "example wording"}
  ],
  "next_meeting_checklist": ["short action items for the next meeting"]
}
Notes:
- meddic: mark covered true only if the meeting clearly established that element.
- next_step_level: none = no next step; vague = e.g. "I will send something"; dated = a specific date or time; dated_with_owner_and_agenda = date or time plus who does what and what it covers.
- customer_questions: include every question the customer asked. If the rep gave no answer, set answered false and rep_answer to an empty string.
- rep_claims: include every factual claim the rep made, one per item, including prices, dates, languages, certifications, team size and security statements.
- Give at most 3 coaching items, most important first."""

VALIDATION_SYSTEM = """You are a strict fact-checker for a sales company. For each ITEM you get what a sales rep said and EVIDENCE taken from the company's approved products and FAQ files. Judge using ONLY that evidence.

Verdicts:
- accurate: consistent with the evidence.
- inaccurate: contradicts the evidence (wrong number, date, feature, certification, language, price range, etc.).
- unsupported: the evidence does not cover it, so it cannot be confirmed.
- not_answered: the customer asked a question and the rep gave no answer.
Never use outside knowledge. Return ONLY valid JSON."""

VALIDATION_SCHEMA = """Return ONLY valid JSON in exactly this shape:
{"results": [
  {"id": 1, "verdict": "accurate | inaccurate | unsupported | not_answered",
   "reason": "one short sentence",
   "correct_information": "what the approved information says, or empty",
   "source": "file and section used, or none",
   "recommended_answer": "a short answer the rep should have given, using only the evidence; empty if accurate"}
]}
Give one result for every item, using the same id numbers."""


# ============================================================ the brain
def split_sections(text):
    """Split a markdown file into (heading, body) pieces at '## ' headings."""
    title, sections = "", []
    heading, lines = None, []
    for line in text.splitlines():
        if line.startswith("# ") and not title:
            title = line[2:].strip()
        elif line.startswith("## "):
            if heading is not None:
                sections.append((heading, "\n".join(lines).strip()))
            heading, lines = title + " > " + line[3:].strip(), []
        elif heading is not None:
            lines.append(line)
    if heading is not None:
        sections.append((heading, "\n".join(lines).strip()))
    return [(h, b) for h, b in sections if b]


def load_brain():
    """Return (always_on_text, searchable_chunks)."""
    if not BRAIN_DIR.is_dir():
        raise CoachError("Cannot find the 'brain' folder next to meeting_coach_v3.py.")
    always, chunks = [], []
    for path in sorted(BRAIN_DIR.glob("*.md")):
        text = path.read_text(encoding="utf-8")
        if path.name in ALWAYS_ON:
            always.append("### " + path.name + "\n" + text)
        else:
            for heading, body in split_sections(text):
                chunks.append({"source": path.name, "heading": heading, "text": body})
    missing = [n for n in ALWAYS_ON if not (BRAIN_DIR / n).exists()]
    if missing:
        raise CoachError("Missing brain files: " + ", ".join(missing))
    return "\n\n".join(always), chunks


# ============================================================ search (keywords or meaning)
def stem(word):
    word = SYNONYMS.get(word, word)
    for suffix in SUFFIXES:
        if word.endswith(suffix) and len(word) - len(suffix) >= 4:
            return word[: -len(suffix)]
    return word


def tokens(text):
    text = re.sub(r"(?<=\d),(?=\d)", "", text)  # 5,000 -> 5000
    words = re.findall(r"[a-z0-9']+", text.lower())
    return [stem(w) for w in words if len(w) > 2 and w not in STOPWORDS]


def bm25_scores(query_terms, docs):
    """BM25 score of every doc for one set of query terms (classic keyword scoring)."""
    n = len(docs)
    avg_len = (sum(len(d) for d in docs) / n) if n else 1
    doc_freq = Counter()
    for d in docs:
        doc_freq.update(set(d))
    scores = []
    for d in docs:
        tf = Counter(d)
        score = 0.0
        for term in query_terms:
            if term not in tf:
                continue
            idf = math.log(1 + (n - doc_freq[term] + 0.5) / (doc_freq[term] + 0.5))
            f = tf[term]
            score += idf * (f * 2.2) / (f + 1.2 * (0.25 + 0.75 * len(d) / avg_len))
        scores.append(score)
    return scores


def _embed_batch(client, model, batch, input_type):
    """Embed one batch. If the service rejects it with HTTP 422 (e.g. a content filter), retry one
    text at a time so only the rejected text becomes None. Any other error is raised."""
    try:
        response = client.embeddings.create(
            model=model, input=batch, encoding_format="float",
            extra_body={"input_type": input_type, "truncate": "END"},
        )
        return [item.embedding for item in sorted(response.data, key=lambda d: d.index)]
    except Exception as e:
        if getattr(e, "status_code", None) != 422:
            raise
        if len(batch) == 1:
            return [None]
        out = []
        for text in batch:
            out.extend(_embed_batch(client, model, [text], input_type))
        return out


def embed_texts(client, model, texts, input_type):
    """Turn texts into vectors. input_type: 'passage' for stored text, 'query' for search text.
    A text the service rejects becomes None. If it rejects every text, an error is raised so the
    caller can fall back to keyword search."""
    vectors = []
    for i in range(0, len(texts), EMBED_BATCH):
        vectors.extend(_embed_batch(client, model, texts[i : i + EMBED_BATCH], input_type))
    if vectors and all(v is None for v in vectors):
        raise RuntimeError("the embedding service rejected every text")
    return vectors


def chunk_vectors(client, model, chunks):
    """Vectors for every chunk (None if rejected), cached on disk so only new or changed chunks are embedded."""
    cache = {}
    if CACHE_FILE.exists():
        try:
            cache = json.loads(CACHE_FILE.read_text())
        except ValueError:
            cache = {}
    texts = [c["heading"] + "\n" + c["text"] for c in chunks]
    keys = [hashlib.sha256((model + "\n" + t).encode("utf-8")).hexdigest() for t in texts]
    missing = [i for i, k in enumerate(keys) if k not in cache]
    if missing:
        for i, vec in zip(missing, embed_texts(client, model, [texts[i] for i in missing], "passage")):
            if vec is not None:
                cache[keys[i]] = vec
        CACHE_FILE.write_text(json.dumps(cache))
    return [cache.get(k) for k in keys]


def cosine(a, b):
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    return dot / (na * nb) if na and nb else 0.0


class Retriever:
    """Searches the brain by meaning when an embedding model works, else by keywords."""

    def __init__(self, client, embed_model, chunks):
        self.client, self.embed_model, self.chunks = client, embed_model, chunks
        self.docs = [tokens(c["heading"] + " " + c["text"]) for c in chunks]
        self.vectors, self.method, self.skipped = None, "keywords", []
        if embed_model:
            try:
                self.vectors = chunk_vectors(client, embed_model, chunks)
                self.skipped = [i for i, v in enumerate(self.vectors) if v is None]
                self.method = "meaning (embeddings: %s)" % embed_model
                if self.skipped:
                    print("Note: the embedding service rejected %d section(s), probably its content filter. "
                          "They are still found by keywords. Rewording may fix it:" % len(self.skipped))
                    for i in self.skipped:
                        print("   - " + chunks[i]["heading"])
            except Exception as e:  # any failure: keyword search still works
                print("Embeddings failed (%s: %s)" % (type(e).__name__, str(e)[:150]))
                print("Falling back to keyword search.")
                self.method = "keywords (fallback)"
        else:
            print("Tip: set EMBED_MODEL to search by meaning instead of keywords.")

    def _keyword(self, query, k):
        scores = bm25_scores(set(tokens(query)), self.docs)
        ranked = sorted(((s, i) for i, s in enumerate(scores)), reverse=True)[:k]
        return [(s, i) for s, i in ranked if s >= KEYWORD_MIN]

    def search(self, queries, k):
        """For each query return a list of (score, chunk_index), best first."""
        if not queries:
            return []
        if self.vectors is not None:
            try:
                qvecs = embed_texts(self.client, self.embed_model, queries, "query")
                out = []
                for q, qv in zip(queries, qvecs):
                    if qv is None:  # this query was rejected; use keywords for it
                        out.append(self._keyword(q, k))
                        continue
                    ranked = [(cosine(qv, v), i) for i, v in enumerate(self.vectors) if v is not None]
                    if self.skipped:  # keep rejected sections findable
                        bm = bm25_scores(set(tokens(q)), self.docs)
                        ranked += [(min(0.6, 0.2 + bm[i] / 20.0), i) for i in self.skipped if bm[i] >= KEYWORD_MIN]
                    out.append(sorted(ranked, reverse=True)[:k])
                return out
            except Exception as e:
                print("Embedding search failed (%s). Using keyword search." % type(e).__name__)
                self.vectors, self.method = None, "keywords (fallback)"
        return [self._keyword(q, k) for q in queries]


def meeting_context(retriever, transcript, k=TOP_K, per_line=2, min_words=4):
    """Brain chunks relevant to the meeting, found line by line."""
    lines = [re.sub(r"^[^:]{1,40}:\s*", "", ln.strip()) for ln in transcript.splitlines() if len(ln.split()) >= min_words]
    best = {}
    for ranked in retriever.search(lines, per_line):
        for score, i in ranked:
            best[i] = max(best.get(i, 0.0), score)
    top = sorted(best, key=lambda i: best[i], reverse=True)[:k]
    return [dict(retriever.chunks[i], score=best[i]) for i in top]


# ============================================================ measuring the conversation
def parse_turns(transcript):
    """List of (speaker, text); consecutive lines by one speaker are one turn."""
    turns = []
    for line in transcript.splitlines():
        m = re.match(r"^\s*([^:]{1,40}):\s*(.+)$", line)
        if not m or len(m.group(1).split()) > 3:
            continue
        speaker, text = m.group(1).strip(), m.group(2).strip()
        if turns and turns[-1][0] == speaker:
            turns[-1] = (speaker, turns[-1][1] + " " + text)
        else:
            turns.append((speaker, text))
    return turns


def conversation_metrics(turns, rep):
    words, questions, longest = Counter(), Counter(), {}
    for speaker, text in turns:
        n = len(text.split())
        words[speaker] += n
        questions[speaker] += text.count("?")
        longest[speaker] = max(longest.get(speaker, 0), n)
    total = sum(words.values()) or 1
    return {
        "rep": rep,
        "share": {sp: round(100 * c / total) for sp, c in words.most_common()},
        "questions": dict(questions),
        "longest_turn_words": longest,
    }


def listening_score(m):
    share = m["share"].get(m["rep"])
    if share is None or len(m["share"]) < 2:
        return 5, "Could not measure the talk balance (need at least two speakers written as 'Name: text')."
    if 35 <= share <= 50:
        pts = 10
    elif 50 < share <= 60:
        pts = 7
    elif 60 < share <= 70:
        pts = 4
    elif share > 70:
        pts = 1
    elif 25 <= share < 35:
        pts = 8
    else:
        pts = 5
    note = "The rep spoke %d%% of the words." % share
    longest = m["longest_turn_words"].get(m["rep"], 0)
    if longest > 150:
        pts = max(0, pts - 2)
        note += " Longest rep turn was %d words (over 150, minus 2)." % longest
    return pts, note


# ============================================================ model calls
def get_embed_model():
    return os.environ.get("EMBED_MODEL") or os.environ.get("NVIDIA_EMBEDDING_MODEL")


def make_client():
    api_key = os.environ.get("LLM_API_KEY") or os.environ.get("NVIDIA_API_KEY")
    base_url = os.environ.get("LLM_BASE_URL", "https://integrate.api.nvidia.com/v1")
    model = os.environ.get("LLM_MODEL") or os.environ.get("NVIDIA_MODEL")
    if not api_key or not model:
        raise CoachError(
            "Please set LLM_API_KEY and LLM_MODEL (NVIDIA_API_KEY and NVIDIA_MODEL also work).\n"
            "Not sure which model works on your account? Run: python3 check_models.py"
        )
    from openai import OpenAI

    timeout = float(os.environ.get("LLM_TIMEOUT", "120"))
    return OpenAI(base_url=base_url, api_key=api_key, timeout=timeout, max_retries=1), model


def ask(client, model, system, user, max_tokens=6000):
    # LLM_MAX_TOKENS raises the limit (thinking models spend tokens before they answer).
    max_tokens = max(max_tokens, int(os.environ.get("LLM_MAX_TOKENS", "0") or 0))
    kwargs = {}
    effort = os.environ.get("LLM_REASONING_EFFORT")  # e.g. low; only sent when set
    if effort:
        kwargs["extra_body"] = {"reasoning_effort": effort}
    response = client.chat.completions.create(
        model=model,
        max_tokens=max_tokens,
        temperature=0.2,
        messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
        **kwargs
    )
    choice = response.choices[0]
    if not choice.message.content:
        if choice.finish_reason == "length":
            hint = ("It ran out of tokens while thinking. Set LLM_REASONING_EFFORT=low and/or raise LLM_MAX_TOKENS, "
                    "or pick a faster model with: python3 check_models.py")
        else:
            hint = "Try another model: python3 check_models.py"
        raise CoachError("The model '%s' returned an empty answer (finish_reason: %s). %s" % (model, choice.finish_reason, hint))
    return choice.message.content


def parse_json(raw):
    start, end = raw.find("{"), raw.rfind("}")
    if start == -1 or end == -1:
        raise ValueError("no JSON found")
    return json.loads(raw[start : end + 1])


def ask_json(client, model, system, user, max_tokens=6000):
    raw = ask(client, model, system, user, max_tokens)
    try:
        return parse_json(raw)
    except (ValueError, json.JSONDecodeError):
        raise CoachError("The model returned invalid JSON. Raw output:\n" + raw)


# ============================================================ data validation
def build_items(result):
    """What to fact-check: the rep's answers to customer questions, and the rep's claims."""
    items = []
    for q in result.get("customer_questions") or []:
        answered = bool(q.get("answered")) and bool(str(q.get("rep_answer", "")).strip())
        items.append({
            "type": "question",
            "question": str(q.get("question", "")),
            "answer": str(q.get("rep_answer", "")) if answered else "",
            "answered": answered,
        })
    for c in result.get("rep_claims") or []:
        if str(c.get("claim", "")).strip():
            items.append({"type": "claim", "claim": str(c["claim"])})
    return items[:MAX_ITEMS]


def run_validation(client, model, retriever, items):
    """Check each item against product information. Returns a list of result dicts."""
    if not items:
        return []
    queries = []
    for it in items:
        text = (it["question"] + " " + it["answer"]).strip() if it["type"] == "question" else it["claim"]
        queries.append(text or "question")
    evidence = [[retriever.chunks[i] for _, i in ranked] for ranked in retriever.search(queries, EVIDENCE_K)]

    blocks = []
    for n, (it, ev) in enumerate(zip(items, evidence), 1):
        if it["type"] == "question":
            head = "ITEM %d (customer question)\nCustomer asked: %s\nRep's answer: %s" % (
                n, it["question"], it["answer"] or "(no answer given)")
        else:
            head = "ITEM %d (statement made by the rep)\nStatement: %s" % (n, it["claim"])
        ev_text = "\n".join(
            "[%s | %s] %s" % (c["source"], c["heading"].split(" > ")[-1], c["text"]) for c in ev
        ) or "(no matching product information found)"
        blocks.append(head + "\nEVIDENCE:\n" + ev_text)

    data = ask_json(client, model, VALIDATION_SYSTEM, "\n\n".join(blocks) + "\n\n" + VALIDATION_SCHEMA, 5000)
    return data.get("results") or []


def validation_stats(items, results):
    """Pair each item with its verdict and compute the answer-quality numbers."""
    by_id = {}
    for r in results or []:
        try:
            by_id[int(r.get("id"))] = r
        except (TypeError, ValueError):
            continue
    paired, counts = [], Counter()
    q_total = q_answered = stmt_total = 0
    stmt_points = 0.0
    weights = {"accurate": 1.0, "unsupported": 0.5, "inaccurate": 0.0}
    for n, it in enumerate(items, 1):
        r = by_id.get(n, {})
        verdict = str(r.get("verdict", "unchecked")).strip().lower()
        if it["type"] == "question" and not it["answered"]:
            verdict = "not_answered"
        if verdict not in ("accurate", "inaccurate", "unsupported", "not_answered"):
            verdict = "unchecked"
        paired.append((it, dict(r, verdict=verdict)))
        counts[verdict] += 1
        if it["type"] == "question":
            q_total += 1
            if verdict != "not_answered":
                q_answered += 1
        if verdict in weights:
            stmt_total += 1
            stmt_points += weights[verdict]
    answered_rate = (q_answered / q_total) if q_total else 1.0
    accuracy_rate = (stmt_points / stmt_total) if stmt_total else 1.0
    return {
        "paired": paired, "counts": dict(counts),
        "q_total": q_total, "q_answered": q_answered, "stmt_total": stmt_total,
        "points": round(5 * answered_rate + 5 * accuracy_rate),
        "answered_rate": answered_rate, "accuracy_rate": accuracy_rate,
    }


# ============================================================ evidence check for quotes
def norm(text):
    text = str(text).lower().replace("&", " and ")
    return re.sub(r"[^a-z0-9]+", " ", text).strip()


def quote_found(quote, transcript_norm):
    """True/False if the quote appears in the transcript; None if there was nothing to check."""
    parts = [norm(p) for p in re.split(r"\.\.\.|\u2026", str(quote))]
    parts = [p for p in parts if len(p.split()) >= 3]
    if not parts:
        return None
    return all(p in transcript_norm for p in parts)


# ============================================================ scoring
def to_int(value, default=0):
    try:
        return int(round(float(value)))
    except (TypeError, ValueError):
        return default


def find_criterion(name, items):
    target = norm(name)
    for c in items:
        if norm(c.get("name", "")) == target:
            return c
    for c in items:
        n = norm(c.get("name", ""))
        if n and (n in target or target in n):
            return c
    return None


def row(name, score, maximum, by, evidence="", improvement=""):
    return {"name": name, "score": score, "max": maximum, "by": by,
            "evidence": evidence, "improvement": improvement}


def compute_scores(result, metrics, vstats, transcript):
    rows = []
    ai_items = result.get("criteria") or []
    by_ai = "AI judgement"
    for name, mx in AI_CRITERIA:
        c = find_criterion(name, ai_items)
        if c is None:
            rows.append(row(name, 0, mx, by_ai, "The model did not score this criterion."))
        else:
            rows.append(row(name, max(0, min(to_int(c.get("score")), mx)), mx, by_ai,
                            str(c.get("evidence", "")), str(c.get("improvement", ""))))

    # MEDDIC: 3 points for each element found
    meddic = result.get("meddic") or {}
    found = []
    parts = []
    for key, label in MEDDIC_KEYS:
        info = meddic.get(key) or {}
        covered = bool(info.get("covered"))
        if covered:
            found.append(key)
        parts.append("%s: %s%s" % (label, "found" if covered else "missing",
                                   (" (" + str(info.get("evidence")) + ")") if covered and info.get("evidence") else ""))
    meddic_points = round(MEDDIC_MAX * len(found) / len(MEDDIC_KEYS))
    missing_labels = [label for key, label in MEDDIC_KEYS if key not in found]
    rows.append(row("MEDDIC qualification", meddic_points, MEDDIC_MAX, "calculated",
                    "; ".join(parts),
                    ("Ask about: " + ", ".join(missing_labels)) if missing_labels else ""))

    # Next meeting booked
    level = str(result.get("next_step_level", "none")).strip().lower()
    if level not in NEXT_STEP_POINTS:
        level = "vague" if level else "none"
    rows.append(row("Next meeting booked", NEXT_STEP_POINTS[level], NEXT_STEP_MAX, "calculated",
                    "Level: %s. %s" % (level.replace("_", " "), str(result.get("next_step_evidence", ""))),
                    "" if level == "dated_with_owner_and_agenda"
                    else "Before ending, agree a date or time, who does what, and what the next meeting covers."))

    # Listening and talk balance
    listen_pts, listen_note = listening_score(metrics)
    rows.append(row("Listening and talk balance", listen_pts, LISTEN_MAX, "calculated", listen_note,
                    "" if listen_pts == LISTEN_MAX else "Aim for the rep to speak 35 to 50 percent, with short turns."))

    # Answers accurate and complete
    if vstats is None:
        rows.append(row("Answers accurate and complete", 5, ANSWERS_MAX, "calculated",
                        "The fact check could not run, so a neutral score was given."))
    elif vstats["q_total"] + vstats["stmt_total"] == 0:
        rows.append(row("Answers accurate and complete", 5, ANSWERS_MAX, "calculated",
                        "No customer questions or rep statements were found to check, so a neutral score was given."))
    else:
        rows.append(row(
            "Answers accurate and complete", min(vstats["points"], ANSWERS_MAX), ANSWERS_MAX, "calculated",
            "Questions answered: %d/%d. Statements checked: %d (accurate %d, inaccurate %d, not in playbook %d)." % (
                vstats["q_answered"], vstats["q_total"], vstats["stmt_total"],
                vstats["counts"].get("accurate", 0), vstats["counts"].get("inaccurate", 0),
                vstats["counts"].get("unsupported", 0)),
            "" if vstats["points"] >= ANSWERS_MAX else "Answer every question using only the products and FAQ files; say 'I will confirm' when unsure."))

    # Guardrails (with quote verification)
    t_norm = norm(transcript)
    flags = []
    serious = minor = 0
    for f in result.get("guardrail_flags") or []:
        sev = "serious" if str(f.get("severity", "")).strip().lower() == "serious" else "minor"
        serious += sev == "serious"
        minor += sev == "minor"
        flags.append(dict(f, severity=sev, verified=quote_found(f.get("evidence", ""), t_norm)))
    rows.append(row("Guardrail compliance", max(0, GUARDRAIL_MAX - 2 * serious - minor), GUARDRAIL_MAX, "calculated",
                    "%d serious and %d minor breaches flagged." % (serious, minor),
                    "" if not (serious or minor) else "Follow the must-not list."))

    raw_total = sum(r["score"] for r in rows)
    capped = serious > 0 and raw_total > CAP_WITH_SERIOUS_BREACH
    total = min(raw_total, CAP_WITH_SERIOUS_BREACH) if serious > 0 else raw_total
    return {"rows": rows, "raw_total": raw_total, "total": total, "capped": capped,
            "serious": serious, "minor": minor, "flags": flags, "meddic_found": found}


def band(score):
    if score >= 85:
        return "Excellent"
    if score >= 70:
        return "Good"
    if score >= 50:
        return "Needs improvement"
    return "Poor"


# ============================================================ the whole analysis
def analyze(transcript, client, model, retriever, always_on, rep=None):
    turns = parse_turns(transcript)
    speakers = list(dict.fromkeys(sp for sp, _ in turns))
    if rep not in speakers:
        rep = speakers[0] if speakers else "Rep"
    metrics = conversation_metrics(turns, rep)
    used = meeting_context(retriever, transcript)

    criteria_text = "\n".join("- %s (max %d)" % (n, m) for n, m in AI_CRITERIA)
    knowledge = "\n\n".join("[%s | %s]\n%s" % (c["source"], c["heading"], c["text"]) for c in used)
    user = (
        "PLAYBOOK, TECHNIQUES AND MUST/MUST-NOT RULES (always apply):\n" + always_on
        + "\n\nKNOWLEDGE EXCERPTS (retrieved for this meeting):\n" + knowledge
        + "\n\nTHE SALES REP IS: " + rep
        + "\nMEASURED FROM THE TRANSCRIPT (percent of words per speaker): " + json.dumps(metrics["share"])
        + "\n\nTRANSCRIPT:\n" + transcript
        + "\n\n" + ANALYSIS_SCHEMA % criteria_text
    )
    result = ask_json(client, model, ANALYSIS_SYSTEM, user, 6000)
    if not result.get("criteria"):
        raise CoachError("The model did not return a usable review (no scored criteria). Try running again or use another model.")

    items = build_items(result)
    vstats, validation_error = None, ""
    try:
        results = run_validation(client, model, retriever, items)
        vstats = validation_stats(items, results)
    except Exception as e:  # report is still useful without the fact check
        validation_error = "%s: %s" % (type(e).__name__, str(e)[:200])

    scores = compute_scores(result, metrics, vstats, transcript)
    return {"result": result, "metrics": metrics, "vstats": vstats, "validation_error": validation_error,
            "scores": scores, "used": used, "method": retriever.method}


# ============================================================ report
VERDICT_LABEL = {
    "accurate": "ACCURATE", "inaccurate": "INACCURATE", "unsupported": "NOT IN PLAYBOOK",
    "not_answered": "NOT ANSWERED", "unchecked": "NOT CHECKED",
}


def render_report(d):
    r, m, sc, vs = d["result"], d["metrics"], d["scores"], d["vstats"]
    L = ["# Meeting Coach Report (v3)\n"]
    L.append("## Overall: %d/100 - %s\n" % (sc["total"], band(sc["total"])))
    if sc["capped"]:
        L.append("Score capped at %d because of a serious guardrail breach (uncapped: %d).\n" % (
            CAP_WITH_SERIOUS_BREACH, sc["raw_total"]))
    L.append("Meeting type: %s | Sales rep: %s\n" % (r.get("meeting_type", "unknown"), m["rep"]))

    L.append("## Scorecard")
    for x in sc["rows"]:
        L.append("- **%s: %d/%d** (%s)" % (x["name"], x["score"], x["max"], x["by"]))
        if x["evidence"]:
            L.append("  - Evidence: %s" % x["evidence"])
        if x["improvement"]:
            L.append("  - To improve: %s" % x["improvement"])

    L.append("\n## Who talks and who listens (measured)")
    for name, pct in m["share"].items():
        tag = " (rep)" if name == m["rep"] else ""
        L.append("- %s%s: %d%% of the words, about %d questions asked, longest turn %d words" % (
            name, tag, pct, m["questions"].get(name, 0), m["longest_turn_words"].get(name, 0)))
    rep_share = m["share"].get(m["rep"])
    if rep_share is not None and len(m["share"]) > 1:
        L.append("- %s" % ("The rep spoke more than the customer."
                           if rep_share > 50 else "The customer spoke more than the rep, so the rep did more of the listening."))

    L.append("\n## MEDDIC check")
    meddic = r.get("meddic") or {}
    for key, label in MEDDIC_KEYS:
        info = meddic.get(key) or {}
        status = "FOUND" if info.get("covered") else "MISSING"
        extra = (" - " + str(info.get("evidence"))) if info.get("covered") and info.get("evidence") else ""
        L.append("- %s: %s%s" % (label, status, extra))

    L.append("\n## What went well")
    for s in r.get("strengths") or []:
        L.append("- %s" % s)

    L.append("\n## Objections")
    objections = r.get("objections") or []
    if not objections:
        L.append("- None raised.")
    for o in objections:
        L.append("- %s (%s)" % (o.get("objection", ""), "handled well" if o.get("handled_well") else "needs work"))
        L.append("  - What happened: %s" % o.get("what_happened", ""))
        if not o.get("handled_well") and o.get("better_response"):
            L.append("  - Better response: %s" % o.get("better_response"))

    L.append("\n## Data validation: answers checked against product information")
    if vs is None:
        L.append("- The fact check could not run (%s)." % (d["validation_error"] or "no details"))
    else:
        L.append("Questions answered: %d/%d. Statements checked: %d. Verdicts: %s." % (
            vs["q_answered"], vs["q_total"], vs["stmt_total"],
            ", ".join("%s %d" % (VERDICT_LABEL.get(k, k).lower(), v) for k, v in sorted(vs["counts"].items())) or "none"))
        for it, res in vs["paired"]:
            label = VERDICT_LABEL.get(res["verdict"], res["verdict"])
            if it["type"] == "question":
                L.append("- [%s] Customer asked: %s" % (label, it["question"]))
                L.append("  - Rep said: %s" % (it["answer"] or "(no answer)"))
            else:
                L.append("- [%s] Rep claimed: %s" % (label, it["claim"]))
            if res.get("reason"):
                L.append("  - Why: %s" % res["reason"])
            if res["verdict"] in ("inaccurate", "unsupported", "not_answered"):
                if res.get("correct_information"):
                    L.append("  - Approved information: %s" % res["correct_information"])
                if res.get("recommended_answer"):
                    L.append("  - Say instead: %s" % res["recommended_answer"])
            if res.get("source") and str(res["source"]).lower() != "none":
                L.append("  - Source: %s" % res["source"])

    L.append("\n## Guardrail flags")
    if not sc["flags"]:
        L.append("- None.")
    for f in sc["flags"]:
        ok = {True: "quote verified", False: "QUOTE NOT FOUND IN TRANSCRIPT, please check", None: "quote not checked"}[f["verified"]]
        L.append("- **%s** [%s]: \"%s\" (%s)" % (f.get("issue", ""), f["severity"], f.get("evidence", ""), ok))
        L.append("  - Say instead: %s" % f.get("fix", ""))

    L.append("\n## Coaching")
    for i, c in enumerate(r.get("coaching") or [], 1):
        L.append("%d. **%s** - %s" % (i, c.get("focus", ""), c.get("why", "")))
        L.append("   - Try: %s" % c.get("try_next_time", ""))
        L.append("   - Example: \"%s\"" % c.get("example_line", ""))

    L.append("\n## Checklist for the next meeting")
    for item in r.get("next_meeting_checklist") or []:
        L.append("- [ ] %s" % item)

    L.append("\n## Knowledge used (retrieved by %s)" % d["method"])
    for ch in d["used"]:
        L.append("- %s: %s (match %.2f)" % (ch["source"], ch["heading"], ch["score"]))

    L.append("\n*AI-generated review. A person should check it before acting on it.*")
    return "\n".join(L)


# ============================================================ main
def main():
    ap = argparse.ArgumentParser(description="Score a meeting against the playbook.")
    ap.add_argument("transcript", help="text file with lines written as 'Name: what they said'")
    ap.add_argument("--rep", help="the sales rep's name as written in the transcript (default: first speaker)")
    args = ap.parse_args()
    try:
        transcript = Path(args.transcript).read_text(encoding="utf-8")
        always_on, chunks = load_brain()
        client, model = make_client()
        retriever = Retriever(client, os.environ.get("EMBED_MODEL"), chunks)
        print("Brain loaded: %d searchable chunks. Search method: %s." % (len(chunks), retriever.method))
        print("Using model: %s\nAnalysing the meeting (two AI calls: review, then fact check)..." % model)
        data = analyze(transcript, client, model, retriever, always_on, args.rep)
    except CoachError as e:
        sys.exit(str(e))
    except FileNotFoundError as e:
        sys.exit("Cannot find file: %s" % e.filename)
    report = render_report(data)
    print("\n" + report)
    Path("coach_report.md").write_text(report, encoding="utf-8")
    print("\nSaved to coach_report.md")


if __name__ == "__main__":
    main()
