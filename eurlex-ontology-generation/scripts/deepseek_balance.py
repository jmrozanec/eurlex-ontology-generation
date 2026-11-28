"""Print the DeepSeek account balance (USD); exit 2 if it is below the given floor.

Usage: uv run --no-sync python scripts/deepseek_balance.py [floor_usd]
Key from DEEPSEEK_API_KEY, or from the KEY=value file named by DEEPSEEK_ENV_FILE (never printed).
"""
import json
import os
import sys
import urllib.request
from pathlib import Path

f = Path(os.environ["DEEPSEEK_ENV_FILE"]) if os.environ.get("DEEPSEEK_ENV_FILE") else None
if not os.environ.get("DEEPSEEK_API_KEY") and f and f.exists():
    for line in f.read_text(encoding="utf-8").splitlines():
        if "=" in line and not line.lstrip().startswith("#"):
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip().strip('"'))
if not os.environ.get("DEEPSEEK_API_KEY"):
    raise SystemExit("DEEPSEEK_API_KEY is not set (or set DEEPSEEK_ENV_FILE)")
req = urllib.request.Request("https://api.deepseek.com/user/balance",
                             headers={"Authorization": "Bearer " + os.environ["DEEPSEEK_API_KEY"]})
info = json.load(urllib.request.urlopen(req, timeout=30))
usd = sum(float(b["total_balance"]) for b in info.get("balance_infos", []) if b.get("currency") == "USD")
print(f"{usd:.4f}")
sys.exit(2 if len(sys.argv) > 1 and usd < float(sys.argv[1]) else 0)
