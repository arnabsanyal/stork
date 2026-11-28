"""Shared utilities: the single inner product, seeding, provenance and JSONL logging.

Every norm and inner product in the project goes through `inner` so a temporal
weight W (P2, video) can be added later without touching call sites.
"""
from __future__ import annotations

import hashlib
import json
import os
import random
import subprocess
import time
from typing import Any, Iterable

import numpy as np

try:
    import torch
except ImportError:  # numpy-only use (tests of dp/cost)
    torch = None


def flat(u):
    """Flatten to (batch, d). Works for image (B,C,H,W) and video (B,C,T,H,W) latents."""
    return u.reshape(u.shape[0], -1)


def inner(u, v, W=None):
    """Per-sample inner product <u, v>_W over all non-batch dims; returns shape (batch,).

    W is None (Euclidean) or a callable applying a PSD operator to a (batch, ...) tensor.
    """
    if W is not None:
        v = W(v)
    uf, vf = flat(u), flat(v)
    if torch is not None and isinstance(uf, torch.Tensor):
        return (uf.double() * vf.double()).sum(dim=1)
    return np.einsum("bd,bd->b", np.asarray(uf, dtype=np.float64), np.asarray(vf, dtype=np.float64))


def sqnorm(u, W=None):
    return inner(u, u, W)


def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed % (2**32))
    if torch is not None:
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)


def git_commit(repo: str | None = None) -> str:
    repo = repo or os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    try:
        c = subprocess.check_output(["git", "-C", repo, "rev-parse", "--short", "HEAD"], text=True).strip()
        dirty = subprocess.call(["git", "-C", repo, "diff", "--quiet", "HEAD"]) != 0
        return c + ("-dirty" if dirty else "")
    except Exception:
        return "unknown"


def config_hash(cfg: dict) -> str:
    s = json.dumps(cfg, sort_keys=True, default=str)
    return hashlib.sha1(s.encode()).hexdigest()[:12]


KEY_FIELDS = ("config_hash", "seed", "git_commit", "backbone", "experiment_id",
              "quantizer", "wbits", "budget", "solver")


class JsonlLogger:
    """Append-only JSONL writer. Every row carries the key fields."""

    def __init__(self, path: str, base: dict):
        self.path = path
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        self.base = {k: base.get(k) for k in KEY_FIELDS}
        self.base.update({k: v for k, v in base.items() if k not in self.base})
        if not self.base.get("git_commit"):
            self.base["git_commit"] = git_commit()
        self.base["gpu"] = os.environ.get("CUDA_VISIBLE_DEVICES", "cpu")

    def log(self, **row: Any):
        rec = dict(self.base)
        rec.update(row)
        rec["time"] = time.time()
        with open(self.path, "a") as f:
            f.write(json.dumps(rec, default=_json_default) + "\n")
        return rec


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)


def completed_keys(path: str, key_fields: Iterable[str]) -> set:
    """Keys of rows already in a JSONL file, so scripts resume from the last completed row."""
    done = set()
    if not os.path.exists(path):
        return done
    with open(path) as f:
        for line in f:
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue  # torn last line from a killed job
            done.add(tuple(r.get(k) for k in key_fields))
    return done
