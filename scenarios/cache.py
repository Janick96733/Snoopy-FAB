"""
cache - pre-built scenarios in one SQLite file, so training does not rebuild them (D60).

Building a stage_b scenario takes ~180 ms, most of it the solvability check (D12, default
solver on a copy). A cached scenario loads in ~1 ms. The cache stores the exact Scenario
object the generator returns for (kind, seed), compressed; ScenarioManager.load uses it
when given a cache and falls back to building when a seed is missing.

The cache is keyed by a fingerprint of core/ + scenarios/ sources and the map file: if
either changes, the cache is ignored (stale) until rebuilt with tools/build_scenario_cache.py.
Read-only during training (many processes may read the same file).
"""

import hashlib
import os
import pickle
import sqlite3
import zlib
from typing import Iterable, Optional

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
_SOURCE_DIRS = ("core", "scenarios")


def fingerprint(map_path: str) -> str:
    """Hash of the code that builds scenarios + the map file (cache.py itself excluded)."""
    h = hashlib.sha256()
    for d in _SOURCE_DIRS:
        for dirpath, _, files in sorted(os.walk(os.path.join(ROOT, d))):
            if "__pycache__" in dirpath:
                continue
            for f in sorted(files):
                if f.endswith(".py") and not (d == "scenarios" and f == "cache.py"):
                    p = os.path.join(dirpath, f)
                    h.update(os.path.relpath(p, ROOT).replace(os.sep, "/").encode())
                    with open(p, "rb") as fh:
                        h.update(fh.read().replace(b"\r\n", b"\n"))
    with open(os.path.join(ROOT, map_path) if not os.path.isabs(map_path) else map_path, "rb") as fh:
        h.update(fh.read())
    return h.hexdigest()[:16]


class ScenarioCache:
    def __init__(self, path: str, map_path: str, write: bool = False):
        self.path = path if os.path.isabs(path) else os.path.join(ROOT, path)
        self.key = fingerprint(map_path)
        self.valid = False
        self._db = None
        if write:
            os.makedirs(os.path.dirname(self.path), exist_ok=True)
            self._db = sqlite3.connect(self.path)
            self._db.execute("CREATE TABLE IF NOT EXISTS meta (k TEXT PRIMARY KEY, v TEXT)")
            self._db.execute("CREATE TABLE IF NOT EXISTS scen (kind TEXT, seed INTEGER, blob BLOB, "
                             "PRIMARY KEY (kind, seed))")
            old = self._db.execute("SELECT v FROM meta WHERE k='fingerprint'").fetchone()
            if old is not None and old[0] != self.key:
                self._db.execute("DELETE FROM scen")             # stale: start over
            self._db.execute("INSERT OR REPLACE INTO meta VALUES ('fingerprint', ?)", (self.key,))
            self._db.commit()
            self.valid = True
        elif os.path.exists(self.path):
            self._db = sqlite3.connect(f"file:{self.path}?mode=ro", uri=True, check_same_thread=False)
            row = self._db.execute("SELECT v FROM meta WHERE k='fingerprint'").fetchone()
            self.valid = row is not None and row[0] == self.key

    def get(self, kind: str, seed: int):
        if not self.valid:
            return None
        row = self._db.execute("SELECT blob FROM scen WHERE kind=? AND seed=?", (kind, int(seed))).fetchone()
        return pickle.loads(zlib.decompress(row[0])) if row else None

    def put(self, kind: str, seed: int, scenario) -> None:
        self._db.execute("INSERT OR REPLACE INTO scen VALUES (?, ?, ?)",
                         (kind, int(seed), zlib.compress(pickle.dumps(scenario), 6)))

    def commit(self) -> None:
        self._db.commit()

    def seeds(self, kind: str) -> set:
        if not self.valid:
            return set()
        return {s for (s,) in self._db.execute("SELECT seed FROM scen WHERE kind=?", (kind,))}

    def count(self, kind: str, seeds: Iterable[int]) -> int:
        have = self.seeds(kind)
        return sum(1 for s in seeds if s in have)

    def close(self) -> None:
        if self._db is not None:
            self._db.close()
            self._db = None


def open_cache(path: Optional[str], map_path: str) -> Optional[ScenarioCache]:
    """Read-only cache, or None if no path, missing file or stale fingerprint."""
    if not path:
        return None
    c = ScenarioCache(path, map_path)
    return c if c.valid else None
