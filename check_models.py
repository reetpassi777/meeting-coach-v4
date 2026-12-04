"""Find out which models on YOUR account work for this project, and how fast.

For each chat model it sends a small JSON task and checks: did it answer, is the JSON valid,
how long did it take, and did it need reasoning_effort=low. For embedding models it checks
that queries and passages are accepted. At the end it prints the settings to use.

    export NVIDIA_API_KEY="your-key"
    python3 check_models.py                       # tests up to 8 chat models + the embedding models
    python3 check_models.py --max 14              # test more models
    python3 check_models.py --models vendor/a,vendor/b
"""
import argparse
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import meeting_coach_v3 as core

SKIP = ("embed", "guard", "safety", "retriev", "rerank", "translate", "parse", "vlm", "-vl-", "reward", "clip",
        "riva", "diffusion", "image", "topic", "whisper", "tts", "asr", "nv-")
PROMPT = ('Return ONLY valid JSON shaped like {"tasks":[{"task":"...","owner":"..."}]}. Meeting: '
          'Priya: Rahul, please update the API docs by Friday. Rahul: Sure, I will. '
          'Anita: I will share the timeline with the client on Wednesday.')


def get_client(timeout=90.0):
    key = os.environ.get("LLM_API_KEY") or os.environ.get("NVIDIA_API_KEY")
    if not key:
        sys.exit('Please set your key first, for example: export NVIDIA_API_KEY="your-key"')
    from openai import OpenAI

    return OpenAI(base_url=os.environ.get("LLM_BASE_URL", "https://integrate.api.nvidia.com/v1"),
                  api_key=key, timeout=timeout, max_retries=0)


def try_chat(client, model, effort):
    start = time.time()
    kwargs = {"extra_body": {"reasoning_effort": effort}} if effort else {}
    r = client.chat.completions.create(model=model, max_tokens=3000, temperature=0,
                                       messages=[{"role": "user", "content": PROMPT}], **kwargs)
    choice = r.choices[0]
    text = choice.message.content or ""
    details = getattr(getattr(r, "usage", None), "completion_tokens_details", None)
    ok = False
    try:
        data = core.parse_json(text)
        ok = isinstance(data.get("tasks"), list) and len(data["tasks"]) >= 2
    except Exception:
        pass
    return {"ok": ok, "seconds": round(time.time() - start, 1), "finish": choice.finish_reason,
            "empty": not text, "thinking_tokens": getattr(details, "reasoning_tokens", None)}


def check_chat(model):
    client = get_client()
    notes = []
    for effort in (None, "low"):
        try:
            res = try_chat(client, model, effort)
            if res["ok"]:
                return dict(res, model=model, effort=effort or "", error="", notes=notes)
            notes.append("%s: %s" % (effort or "default", "empty answer (%s)" % res["finish"] if res["empty"] else "invalid JSON"))
        except Exception as e:
            code = getattr(e, "status_code", "")
            notes.append("%s: %s %s" % (effort or "default", type(e).__name__, code))
            if code in (404, 410):  # not available or retired, no point trying again
                break
    return {"ok": False, "model": model, "seconds": None, "effort": "", "error": "; ".join(notes), "thinking_tokens": None}


def check_embed(model):
    client = get_client(60.0)
    start = time.time()
    try:
        q = core.embed_texts(client, model, ["How long does a pilot take?"], "query")
        p = core.embed_texts(client, model, ["A pilot takes six to eight weeks."], "passage")
        if q[0] is None or p[0] is None:
            raise RuntimeError("rejected by the content filter")
        return {"ok": True, "model": model, "seconds": round(time.time() - start, 1), "dim": len(q[0]), "error": ""}
    except Exception as e:
        return {"ok": False, "model": model, "seconds": None, "dim": None, "error": "%s %s" % (type(e).__name__, getattr(e, "status_code", ""))}


def main():
    ap = argparse.ArgumentParser(description="Test which models work on your account.")
    ap.add_argument("--max", type=int, default=8, help="how many chat models to test (default 8)")
    ap.add_argument("--models", help="comma-separated chat model names to test instead of auto-detecting")
    args = ap.parse_args()
    client = get_client()
    try:
        ids = [m.id for m in client.models.list().data]
    except Exception as e:
        sys.exit("Could not list models (%s). Check your key and network." % type(e).__name__)
    print("Your account lists %d models.\n" % len(ids))

    if args.models:
        chat = [m.strip() for m in args.models.split(",") if m.strip()]
    else:
        chat = [i for i in ids if not any(s in i.lower() for s in SKIP)][: args.max]
    embed = [i for i in ids if "embed" in i.lower() and not any(s in i.lower() for s in ("vlm", "retriev", "clip"))]

    print("Testing %d chat model(s) (each may take up to a minute or two, tested 4 at a time)..." % len(chat))
    with ThreadPoolExecutor(max_workers=4) as pool:
        chat_results = list(pool.map(check_chat, chat))
    print("Testing %d embedding model(s)..." % len(embed))
    with ThreadPoolExecutor(max_workers=4) as pool:
        embed_results = list(pool.map(check_embed, embed))

    chat_results.sort(key=lambda r: (not r["ok"], bool(r["effort"]), r["seconds"] or 9999))
    print("\nCHAT MODELS (best first)")
    for r in chat_results:
        if r["ok"]:
            print("  OK    %-48s %5.1fs%s%s" % (r["model"], r["seconds"],
                  "  needs LLM_REASONING_EFFORT=low" if r["effort"] else "",
                  "  (thinking tokens: %s)" % r["thinking_tokens"] if r["thinking_tokens"] else ""))
        else:
            print("  FAIL  %-48s %s" % (r["model"], r["error"][:90]))
    print("\nEMBEDDING MODELS")
    for r in sorted(embed_results, key=lambda r: (not r["ok"], r["seconds"] or 9999)):
        print("  %s %-48s %s" % ("OK  " if r["ok"] else "FAIL", r["model"],
                                ("%.1fs, %d numbers per text" % (r["seconds"], r["dim"])) if r["ok"] else r["error"][:60]))

    good = [r for r in chat_results if r["ok"]]
    print("\nSETTINGS TO USE (copy these into Terminal)")
    if good:
        best = good[0]
        print('  export LLM_MODEL="%s"' % best["model"])
        if best["effort"]:
            print('  export LLM_REASONING_EFFORT="%s"' % best["effort"])
        print('  export LLM_MAX_TOKENS="8000"      # room for thinking models')
        print('  export LLM_TIMEOUT="180"          # patience for slow models')
    else:
        print("  No chat model passed. Try: python3 check_models.py --max 20, or check your key and network.")
    ok_embed = [r for r in embed_results if r["ok"]]
    if ok_embed:
        print('  export EMBED_MODEL="%s"' % sorted(ok_embed, key=lambda r: r["seconds"])[0]["model"])
    print("\nTip: if a test meeting takes very long, run with fewer agents at once: --parallel 1")


if __name__ == "__main__":
    main()
