"""COCO-2014 prompt pools, disjoint by construction.

Order = Chameleon's: all val2014 captions, `random.seed(42); random.shuffle`. Then
  evaluation : [0, 24576)                 (identical to Chameleon's 24,576-prompt protocol)
  measurement: [100000, 100000 + 128)     (A2 sweeps up to 128)
  search     : [100128, 100160)           (32 held-out prompts for DiffPro/TMPQ-style search)
  validate   : [100160, 100224)           (M2 / S4 theory checks)
Seed of a prompt = its index in this global order (as in Chameleon's generators).
"""
from __future__ import annotations

import json
import os
import random
from functools import lru_cache

COCO_CAPTIONS = os.environ.get("COCO_CAPTIONS", "data/coco/annotations/captions_val2014.json")
POOLS = {"eval": (0, 24576), "measure": (100000, 100128), "search": (100128, 100160),
         "validate": (100160, 100224)}


@lru_cache(maxsize=1)
def _all_captions(path=COCO_CAPTIONS):
    with open(path) as f:
        data = json.load(f)
    caps = [a["caption"].strip() for a in data["annotations"]]
    random.seed(42)
    random.shuffle(caps)
    return tuple(caps)


def pool(name: str, n: int | None = None, offset: int = 0):
    """[(global_index, caption)] for the first n prompts of a pool (after `offset`)."""
    lo, hi = POOLS[name]
    lo += offset
    hi = hi if n is None else min(hi, lo + n)
    caps = _all_captions()
    return [(i, caps[i]) for i in range(lo, hi)]
