"""Map each gold row to the chunk(s) whose text contains its quote."""
import glob, re, sys, unicodedata
import pandas as pd
from paths import GOLD
def norm(s):
    s = unicodedata.normalize("NFKC", s).lower()
    s = re.sub(r"[‘’'`´]", "'", s); s = re.sub(r"[“”\"]", '"', s)
    s = re.sub(r"[^a-z0-9%]+", " ", s)
    return re.sub(r"\s+", " ", s).strip()
def load_chunks(run):
    fs = glob.glob(f"{run}/data/04_feature/ontology_reviews/part_*.csv")
    r = pd.concat([pd.read_csv(f, dtype=str) for f in fs]).fillna("")
    return r.drop_duplicates("chunk_id")[["chunk_id", "CELEX", "text"]]
def locate(run):
    ch = load_chunks(run); ch["n"] = ch.text.map(norm)
    g = pd.concat([pd.read_csv(f, dtype=str) for f in sorted(glob.glob(GOLD + "/3*.csv"))]).fillna("")
    out = []
    for r in g.itertuples():
        q = norm(r.quote); cands = ch[ch.CELEX == r.CELEX]
        hits = [c.chunk_id for c in cands.itertuples() if q in c.n]
        how = "full"
        if not hits:  # quote split across chunk boundary or slight differences: try halves
            w = q.split(); a, b = " ".join(w[: max(6, len(w)//2)]), " ".join(w[-max(6, len(w)//2):])
            hits = [c.chunk_id for c in cands.itertuples() if (len(w) >= 6 and (a in c.n or b in c.n))]
            how = "partial" if hits else "none"
        out.append({"gold_id": r.gold_id, "CELEX": r.CELEX, "chunks": ";".join(hits), "match": how})
    return pd.DataFrame(out)
if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    d = locate(sys.argv[1]); print(d.match.value_counts().to_dict()); print(d.groupby("CELEX").match.value_counts().unstack(fill_value=0))
    print(d[d.match=="none"].gold_id.tolist())
