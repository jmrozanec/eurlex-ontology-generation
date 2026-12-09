"""Load gold v3: one CSV per act in the gold folder (columns: see ../gold/GOLD_GUIDE.md)."""
import glob

import pandas as pd

from paths import GOLD


def gold():
    return pd.concat([pd.read_csv(f, dtype=str) for f in sorted(glob.glob(GOLD + "/3*.csv"))]).fillna("").reset_index(drop=True)
