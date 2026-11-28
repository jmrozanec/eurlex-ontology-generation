"""Frozen scoring setup: FROZEN.json holds the SHA-256 of every file that affects scores (code, gold v3 CSVs,
source texts for the acronym table). score_run.py calls verify() and stops if anything differs, so two runs
scored with the same setup are comparable. After a deliberate change to the scorer or the gold, re-freeze with
`freeze.py write` and rescore every run you want to compare.
Paths in FROZEN.json are relative to evaluation/, so the check works on any machine.
Usage: freeze.py write | freeze.py check"""
import glob, hashlib, json, sys
from datetime import date
from pathlib import Path
from paths import GOLD, HERE, ROOT
CODE = ["score_run.py", "match.py", "acronyms.py", "judge.py", "extract.py", "locate.py", "gold_rules.py", "paths.py"]
SETTINGS = {"gold": "v3 (283 rows)", "matcher": "v2, candidates TF-IDF >= 0.20", "judge_model": "deepseek-v4-pro",
            "judge_prompt": "j1, temperature 0, thinking disabled", "level": "chunk"}
def files():
    return [HERE / f for f in CODE] + [Path(f) for f in sorted(glob.glob(GOLD + "/3*.csv")) + sorted(glob.glob(GOLD + "/source/*.txt"))]
def rel(f):
    f = Path(f).resolve()
    return f.relative_to(ROOT).as_posix() if f.is_relative_to(ROOT) else f.as_posix()
def digest(f):
    return hashlib.sha256(Path(f).read_bytes()).hexdigest()
def write(when=None):
    when = when or date.today().isoformat()
    d = {"frozen": when, "settings": SETTINGS, "files": {rel(f): digest(f) for f in files()}}
    (HERE / "FROZEN.json").write_text(json.dumps(d, indent=1) + "\n", encoding="utf-8")
    print(f"frozen {len(d['files'])} files")
def verify():
    d = json.loads((HERE / "FROZEN.json").read_text(encoding="utf-8"))
    now = {rel(f): digest(f) for f in files()}
    bad = sorted(set(now) ^ set(d["files"])) + [f for f in now if f in d["files"] and now[f] != d["files"][f]]
    if bad:
        raise SystemExit("scoring setup differs from FROZEN.json (re-freeze deliberately with `freeze.py write`): " + ", ".join(bad))
    return d
if __name__ == "__main__":
    write() if sys.argv[1:] == ["write"] else print("OK, frozen", verify()["frozen"])
