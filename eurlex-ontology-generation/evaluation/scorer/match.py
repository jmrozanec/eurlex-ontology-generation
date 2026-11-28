"""Match model rules to gold rules (T3).

Chunk level: a model rule from chunk c is compared with gold rows whose quote lies in c (locate.py).
Act level: a model rule of act A is compared with all gold rows of A.
Similarity: TF-IDF (word 1-2 grams + char 3-5 grams) cosine on normalised text, separately for
content (action + object/target + constraints) and actor (party vs assignee).
v2 (2026-11-10, opt-in with env EVAL_MATCHER=v2; default stays v1 so T4 before/after scores remain comparable): plural stemming, acronym expansion from the source acts, target coverage check (wrong_object).
A model rule matches the gold row with the highest content similarity if it is >= T_MATCH.
Error class per model rule: correct | wrong_<type|actor|object joined by +> | unmatched (= hallucinated or
out of scope; recital rules are reported separately). Per gold row: found | missing.
"""
import os
import re
import sys
import unicodedata

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion

from acronyms import table as acronym_table

V2 = os.environ.get("EVAL_MATCHER", "v1") == "v2"
T_MATCH = 0.35 if V2 else 0.25   # v2: calibrate_v2.py optimum (93.3% agreement); v1: calibrate.py (92.7%)
T_ACTOR = 0.25
TIE = 0.03       # content-similarity margin within which the actor decides between gold rows
STOP = {"the", "of", "a", "an", "to", "and", "or", "in", "for", "on", "by", "with", "this", "that", "be",
        "shall", "is", "are", "its", "their", "any", "such", "which", "as", "from", "at", "eq", "lteq", "gteq",
        "lt", "gt", "isa", "isanyof", "condition"}
SYN = [(r"\bmember states?\b", "memberstate"), (r"\bcommission\b", "commission"),
       (r"\bcompetent authorit(y|ies)\b", "competentauthority"), (r"\bunspecified\b", "")]


T_OBJ = 0.0      # v2: string target-coverage check OFF as a class (calibrate_v2.py: any threshold > 0 lowers agreement; no "object wrong" labels to tune on). target_cov is still reported; the judge decides object.
NO_STEM = {"means", "basis", "analysis", "status", "access", "business", "process", "series", "species", "class",
           "gas", "less", "unless", "us", "this", "has", "was", "its", "always", "across"}
ACR = acronym_table()


def split_ident(s: str) -> str:
    s = re.sub(r"([a-z])([A-Z])", r"\1 \2", s or "")
    if V2:
        s = re.sub(r"([A-Z]+)([A-Z][a-z]{2,})", r"\1 \2", s)   # ESMAGuidelines -> ESMA Guidelines
    return s.replace("_", " ")


def expand_acronyms(s: str) -> str:
    """Append the long form after each upper-case acronym defined in the source acts (v2)."""
    return re.sub(r"\b([A-Z]{2,8})s?\b", lambda m: f"{m.group(0)} {ACR[m.group(1)]}" if m.group(1) in ACR else m.group(0), s)


def stem(w: str) -> str:
    """Plural -> singular only (v2): authorities -> authority, exporters -> exporter."""
    if w in NO_STEM or len(w) <= 3 or w.isdigit():
        return w
    if w.endswith("ies") and len(w) > 4:
        return w[:-3] + "y"
    if w.endswith(("sses", "xes", "ches", "shes")):
        return w[:-2]
    if w.endswith("s") and not w.endswith(("ss", "us", "is")):
        return w[:-1]
    return w


def norm(s: str) -> str:
    s = split_ident(s)
    s = unicodedata.normalize("NFKC", expand_acronyms(s) if V2 else s).lower()
    for a, b in SYN:
        s = re.sub(a, b, s)
    s = re.sub(r"[^a-z0-9% ]+", " ", s)
    return " ".join(stem(w) if V2 else w for w in s.split() if w not in STOP)


def coverage(target: str, rule: str) -> float:
    """Share of the gold target's content words (5-char prefixes) that occur anywhere in the model rule.
    Cross-field on purpose: gold often puts the object in `action`, the model in `asset` (v2)."""
    t = {w[:5] for w in norm(target).split() if len(w) > 2}
    if not t:
        return 1.0
    r = {w[:5] for w in norm(rule).split()}
    return len(t & r) / len(t)


def model_text(r) -> tuple[str, str]:
    act = r.action_label if r.action_label and r.action_label != r.action else r.action
    content = " ".join([r.action, act, r.action_object, r.asset, r.constraints])
    return norm(content), norm(r.party)


def gold_text(r) -> tuple[str, str]:
    return norm(" ".join([r.action, r.target, r.constraints])), norm(r.assignee)


def vectorizer(corpus):
    v = FeatureUnion([("w", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)),
                      ("c", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True))])
    v.fit(corpus)
    return v


def cos(v, a, b):
    if not len(a) or not len(b):
        return np.zeros((len(a), len(b)))
    A, B = v.transform(a), v.transform(b)
    na = np.sqrt(A.multiply(A).sum(1)); nb = np.sqrt(B.multiply(B).sum(1))
    return np.asarray((A @ B.T).todense()) / np.maximum(np.asarray(na) @ np.asarray(nb).T, 1e-9)


def score(model: pd.DataFrame, gold: pd.DataFrame, loc: pd.DataFrame, level: str,
          t_match: float = T_MATCH, t_actor: float = T_ACTOR, t_obj: float = T_OBJ):
    """Return (model rows with match + class, gold rows with found flag)."""
    gold = gold.merge(loc[["gold_id", "chunks", "match"]], on="gold_id", how="left").fillna({"chunks": "", "match": "none"})
    gt = [gold_text(r) for r in gold.itertuples()]
    mt = [model_text(r) for r in model.itertuples()]
    vec = vectorizer([x[0] for x in gt] + [x[0] for x in mt] + [x[1] for x in gt] + [x[1] for x in mt])
    gold_chunks = [set(c.split(";")) - {""} for c in gold.chunks]
    out = []
    for celex, m in model.groupby("CELEX"):
        gi = np.where(gold.CELEX.values == celex)[0]
        mi = m.index.values
        if not len(gi):
            for i in mi:
                out.append((i, "", 0.0, 0.0))
            continue
        S = cos(vec, [mt[i][0] for i in mi], [gt[j][0] for j in gi])
        A = cos(vec, [mt[i][1] for i in mi], [gt[j][1] for j in gi])
        for k, i in enumerate(mi):
            s = S[k].copy()
            if level == "chunk":
                cid = model.at[i, "chunk_id"]
                s = np.where([cid in gold_chunks[j] for j in gi], s, -1)
            # near-ties in content (e.g. same duty for the Commission and for the Member States):
            # pick the gold row whose actor fits best (an unspecified gold actor counts as a neutral 0.3)
            near = np.where(s >= s.max() - TIE)[0]
            act = np.array([A[k, n] if gt[gi[n]][1] else 0.3 for n in near])
            j = int(near[np.argmax(act)])
            out.append((i, gold.gold_id.iat[gi[j]] if s[j] >= t_match else "", float(max(s[j], 0)), float(A[k, j])))
    res = pd.DataFrame(out, columns=["idx", "gold_id", "sim", "actor_sim"]).set_index("idx")
    model = model.join(res)
    g = gold.set_index("gold_id")
    def obj_cov(r):
        if not r.gold_id:
            return float("nan")
        return coverage(g.at[r.gold_id, "target"], " ".join([r.action, r.action_label, r.action_object, r.asset, r.constraints]))
    model["target_cov"] = model.apply(obj_cov, axis=1)

    def cls(r):
        if not r.gold_id:
            return "unmatched"
        gr = g.loc[r.gold_id]
        bad = [n for n, b in (("type", gr.rule_type != r.rule_type),
                              ("actor", (norm(gr.assignee) != "") and r.actor_sim < t_actor),
                              ("object", r.target_cov < t_obj)) if b]
        return "wrong_" + "+".join(bad) if bad else "correct"
    model["cls"] = model.apply(cls, axis=1)
    found = set(model.gold_id) - {""}
    gold["found"] = gold.gold_id.isin(found)
    gold["in_input"] = gold.match != "none"
    return model, gold


def summary(model, gold):
    rec = gold[gold.in_input]
    eo = rec[rec["flags"].str.contains("exception|nested_condition|sanction|amendment|validity")]
    n = len(model)
    s = {"model_rules": n, "recital_rules": int((model.provision == "recital").sum()),
         "precision_match": round((model.gold_id != "").mean(), 3) if n else 0,
         "precision_correct": round((model.cls == "correct").mean(), 3) if n else 0,
         "gold_in_input": len(rec), "recall_found": round(rec.found.mean(), 3),
         "recall_eo_flagged": round(eo.found.mean(), 3) if len(eo) else None,
         **{f"n_{k}": int(v) for k, v in model.cls.value_counts().items()}}
    return s


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
