"""P2: group cases into clusters, one proposal card per cluster.

Grouping (plan §2.2): first by gap category, then inside a category by text similarity of
cue phrase + explanation + model wording + quote. Similarity is TF-IDF cosine here, a $0
stand-in for the all-minilm embedding the plan names (that one runs on local Ollama, which
is allowed only at night); ``similarity_matrix`` is the one place to swap it.
Average-linkage agglomerative clustering with a similarity threshold keeps it deterministic.

Support is counted in distinct acts, not cases: one act repeating a formula 20 times is one
drafting habit.
"""
from __future__ import annotations

import collections
import json
import math
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from .cases import CATEGORY_ORDER, Case

_TOKEN = re.compile(r"[a-z][a-z]{2,}")
_STOP = set("""the and for that this with from which shall such are has have been not any all its their
other may into under where when than these those also only each upon within without between whether
article paragraph point regulation decision directive member states state union commission council""".split())


def tokens(text: str) -> list[str]:
    return [t for t in _TOKEN.findall((text or "").lower()) if t not in _STOP]


def case_doc(c: Case) -> list[str]:
    """Bag of words for one case: the cue counts three times, the model's explanations twice."""
    cue = ["cue_" + t for t in tokens(c.cue)] or (["cue_none"] if c.category != "nested_condition" else ["cue_nested"])
    return cue * 3 + tokens(" ".join(c.whys + c.texts)) * 2 + tokens(c.quote)


def tfidf(docs: list[list[str]]) -> np.ndarray:
    vocab = {t: i for i, t in enumerate(sorted({t for d in docs for t in d}))}
    if not vocab:
        return np.zeros((len(docs), 1))
    df = collections.Counter(t for d in docs for t in set(d))
    n = len(docs)
    m = np.zeros((n, len(vocab)))
    for i, d in enumerate(docs):
        for t, k in collections.Counter(d).items():
            m[i, vocab[t]] = (1 + math.log(k)) * (math.log((1 + n) / (1 + df[t])) + 1)
    norms = np.linalg.norm(m, axis=1, keepdims=True)
    return m / np.where(norms == 0, 1, norms)


def similarity_matrix(texts: list[list[str]]) -> np.ndarray:
    v = tfidf(texts)
    return v @ v.T


def agglomerate(sim: np.ndarray, threshold: float) -> list[list[int]]:
    """Average-linkage clustering: merge the most similar pair of groups while their mean similarity >= threshold."""
    groups = [[i] for i in range(sim.shape[0])]
    while len(groups) > 1:
        best, pair = -1.0, None
        for a in range(len(groups)):
            for b in range(a + 1, len(groups)):
                s = float(sim[np.ix_(groups[a], groups[b])].mean())
                if s > best:
                    best, pair = s, (a, b)
        if best < threshold or pair is None:
            break
        a, b = pair
        groups[a] = sorted(groups[a] + groups[b])
        del groups[b]
    return sorted(groups, key=lambda g: g[0])


@dataclass
class Cluster:
    cluster_id: str
    category: str
    case_ids: list[str]
    acts: list[str]
    cues: dict = field(default_factory=dict)
    top_terms: list[str] = field(default_factory=list)
    nested: bool = False

    @property
    def support_acts(self) -> int:
        return len(self.acts)

    @property
    def support_cases(self) -> int:
        return len(self.case_ids)


def cluster_cases(cases: list[Case], threshold: float = 0.3) -> list[Cluster]:
    """Cluster the cases that are not excluded; ids are '<category>-NN', ranked by acts then cases."""
    kept = [c for c in cases if not c.excluded]
    out: list[Cluster] = []
    for cat in CATEGORY_ORDER:
        members = [c for c in kept if c.category == cat]
        if not members:
            continue
        docs = [case_doc(c) for c in members]
        groups = agglomerate(similarity_matrix(docs), threshold)
        for g in groups:
            cs = [members[i] for i in g]
            words = collections.Counter(t for i in g for t in set(docs[i]) if not t.startswith("cue_"))
            out.append(Cluster(
                cluster_id="", category=cat, case_ids=[c.case_id for c in cs],
                acts=sorted({c.CELEX for c in cs}),
                cues=dict(collections.Counter(c.cue for c in cs if c.cue).most_common()),
                top_terms=[w for w, _ in words.most_common(8)],
                nested=any(c.nested for c in cs) and cat == "nested_condition",
            ))
    out.sort(key=lambda k: (CATEGORY_ORDER.index(k.category), -k.support_acts, -k.support_cases))
    seen = collections.Counter()
    for k in out:
        seen[k.category] += 1
        k.cluster_id = f"{k.category}-{seen[k.category]:02d}"
    out.sort(key=lambda k: (-k.support_acts, -k.support_cases, k.cluster_id))
    return out


def write_clusters(clusters: list[Cluster], path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps([asdict(k) for k in clusters], ensure_ascii=False, indent=1),
                          encoding="utf-8", newline="\n")


def read_clusters(path: str | Path) -> list[Cluster]:
    return [Cluster(**d) for d in json.loads(Path(path).read_text(encoding="utf-8"))]
