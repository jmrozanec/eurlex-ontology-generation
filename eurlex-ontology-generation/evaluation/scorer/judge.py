"""LLM judge for matched (model rule, gold rule) pairs: same rule? same actor? same object? constraints?

Mirrors the labelling brief used for the 165 hand labels it was calibrated on (93% agreement with the matcher).
Backend: DeepSeek API (OpenAI-compatible), thinking disabled, temperature 0. Key from the environment
(DEEPSEEK_API_KEY) or from the file named by DEEPSEEK_ENV_FILE (never printed). Every verdict is cached in
judge_cache.jsonl by a hash of (model, prompt version, pair text), so reruns cost nothing.

Usage: judge.py pairs.jsonl verdicts.jsonl [--model deepseek-v4-pro] [--workers 6]
pairs.jsonl rows: {"pid", "gold": {...gold fields}, "model": {...model rule fields}}
"""
import argparse
import hashlib
import json
import os
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from paths import SECRETS

PROMPT_VERSION = "j1"
CACHE = Path(__file__).with_name("judge_cache.jsonl")

SYSTEM = """You are a careful EU-law annotator. An LLM pipeline extracted ODRL-style rules (permission / prohibition / duty) from EU legal acts. You compare ONE extracted model rule with ONE hand-checked gold rule. Model fields use CamelCase/underscore identifiers; read them as phrases. Be literal and consistent. Answer only with a JSON object.

Decide:
- "same_rule": "yes" if the model rule expresses this gold rule: the same legal provision and essentially the same action on the same object, EVEN IF its type, actor or constraints are wrong. "no" if it is a different provision or a different action/object that merely shares words.
- "actor": does the model party denote the same party as the gold assignee? "same" (same entity or role, including synonyms, acronyms, singular/plural, one member of a listed group of addressees), "different", or "na" if the gold assignee is "unspecified" or empty.
- "object": do the model action + object/asset convey the gold action + target? "yes", "partial" (right object but an essential element missing or too generic), or "no" (a different object). Look across fields: the gold may put the object inside its action, the model inside asset.
- "constraints": are the essential conditions/dates/amounts of the gold constraints present in the model rule? "yes", "partial", "no", or "na" if the gold has none.
- "note": one short sentence on the main problem, or "" if none.
Judge "actor", "object" and "constraints" even when same_rule is "no".
Output: {"same_rule": ..., "actor": ..., "object": ..., "constraints": ..., "note": ...}"""

GOLD_F = ["article", "rule_type", "assignee", "action", "target", "constraints", "quote"]
MODEL_F = ["rule_type", "party", "action", "action_label", "action_object", "asset", "constraints"]
ALLOWED = {"same_rule": {"yes", "no"}, "actor": {"same", "partial", "different", "na"},  # partial: subset of listed addressees (counted as OK, like the labels)
           "object": {"yes", "partial", "no"}, "constraints": {"yes", "partial", "no", "na"}}


def user_msg(p):
    g = "\n".join(f"  {k}: {p['gold'].get(k, '')}" for k in GOLD_F)
    m = "\n".join(f"  {k}: {p['model'].get(k, '')}" for k in MODEL_F)
    return f"GOLD RULE\n{g}\n\nMODEL RULE\n{m}"


def key(model, p):
    return hashlib.sha256(f"{model}|{PROMPT_VERSION}|{SYSTEM}|{user_msg(p)}".encode()).hexdigest()


def load_key():
    if not os.environ.get("DEEPSEEK_API_KEY") and SECRETS and SECRETS.exists():
        for line in SECRETS.read_text(encoding="utf-8").splitlines():
            if "=" in line and not line.lstrip().startswith("#"):
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip().strip('"'))
    if not os.environ.get("DEEPSEEK_API_KEY"):
        raise SystemExit("judge: pairs not in judge_cache.jsonl need DEEPSEEK_API_KEY (or DEEPSEEK_ENV_FILE)")
    return os.environ["DEEPSEEK_API_KEY"]


def call(model, p, api_key):
    body = {"model": model, "temperature": 0, "max_tokens": 400, "response_format": {"type": "json_object"},
            "thinking": {"type": "disabled"},
            "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user_msg(p)}]}
    req = urllib.request.Request("https://api.deepseek.com/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"})
    for attempt in range(4):
        try:
            r = json.load(urllib.request.urlopen(req, timeout=120))
            v = json.loads(r["choices"][0]["message"]["content"])
            v = {k: str(v.get(k, "")).strip().lower() if k != "note" else str(v.get(k, "")) for k in list(ALLOWED) + ["note"]}
            bad = [k for k, a in ALLOWED.items() if v[k] not in a]
            if bad:
                raise ValueError(f"invalid values {bad}: {v}")
            u = r.get("usage", {})
            return {**v, "in_tok": u.get("prompt_tokens", 0), "out_tok": u.get("completion_tokens", 0)}
        except Exception as e:  # noqa: BLE001 - retry network and format errors, then record the failure
            err = repr(e)[:200]
            time.sleep(2 * (attempt + 1))
    return {"error": err}


def judge_pairs(pairs, model="deepseek-v4-pro", workers=6):
    """Return {pid: verdict} for all pairs; calls the API only for pairs not in the cache."""
    cache = {}
    if CACHE.exists():
        for l in open(CACHE, encoding="utf-8"):
            d = json.loads(l); cache[d["key"]] = d["verdict"]
    todo = [p for p in pairs if key(model, p) not in cache]
    print(f"judge: {len(pairs)} pairs, {len(pairs) - len(todo)} cached, {len(todo)} to call ({model})", flush=True)
    if todo:
        api_key = load_key()
        with ThreadPoolExecutor(workers) as ex, open(CACHE, "a", encoding="utf-8") as fc:
            for i, (p, v) in enumerate(zip(todo, ex.map(lambda p: call(model, p, api_key), todo)), 1):
                if "error" not in v:
                    cache[key(model, p)] = v
                    fc.write(json.dumps({"key": key(model, p), "verdict": v}) + "\n"); fc.flush()
                else:
                    print("FAILED", p["pid"], v["error"], flush=True)
                if i % 50 == 0:
                    print(f"  {i}/{len(todo)}", flush=True)
    out = {p["pid"]: cache.get(key(model, p), {"error": "missing"}) for p in pairs}
    tok = [v for v in out.values() if "error" not in v]
    print(f"judge: {len(tok)}/{len(pairs)} verdicts; tokens in {sum(t['in_tok'] for t in tok)}, out {sum(t['out_tok'] for t in tok)}", flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pairs"); ap.add_argument("out")
    ap.add_argument("--model", default="deepseek-v4-pro"); ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    pairs = [json.loads(l) for l in open(a.pairs, encoding="utf-8")]
    verdicts = judge_pairs(pairs, a.model, a.workers)
    with open(a.out, "w", encoding="utf-8") as fo:
        for p in pairs:
            fo.write(json.dumps({"pid": p["pid"], **verdicts[p["pid"]]}, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
