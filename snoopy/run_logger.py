"""
run_logger - one folder per run, so trial-and-error results stay comparable (D31).

runs/<date>_<name>/
  meta.json        run id, time, code hash, git commit (if any), package versions, seeds, config
  code/            copy of core/, scenarios/, snoopy/ (*.py)
  decisions.jsonl  one line per decision (master, Decision log line)
  episodes.jsonl   one line per episode (master, Episode result line)
Works without git; with git the commit id and an uncommitted-changes flag are added.
"""

import datetime as _dt
import hashlib
import json
import os
import platform
import shutil
import subprocess
from importlib import metadata

from snoopy import config as C

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
CODE_DIRS = ("core", "scenarios", "snoopy")
PACKAGES = ("flatland-rl", "numpy", "gymnasium", "stable-baselines3", "sb3-contrib", "torch")
SCHEMA = 1


def _source_files():
    for d in CODE_DIRS:
        for dirpath, _, files in os.walk(os.path.join(ROOT, d)):
            if "__pycache__" in dirpath:
                continue
            for f in sorted(files):
                if f.endswith(".py"):
                    yield os.path.join(dirpath, f)


def code_hash() -> str:
    h = hashlib.sha256()
    for path in sorted(_source_files()):
        h.update(os.path.relpath(path, ROOT).replace(os.sep, "/").encode())
        with open(path, "rb") as f:
            h.update(f.read())
    return h.hexdigest()[:16]


def _git():
    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True,
                                text=True, timeout=5)
        if commit.returncode != 0:
            return None, None
        dirty = subprocess.run(["git", "status", "--porcelain"], cwd=ROOT, capture_output=True,
                               text=True, timeout=5).stdout.strip() != ""
        return commit.stdout.strip(), dirty
    except Exception:  # noqa: BLE001 - git not installed
        return None, None


def _versions():
    out = {"python": platform.python_version()}
    for p in PACKAGES:
        try:
            out[p] = metadata.version(p)
        except metadata.PackageNotFoundError:
            out[p] = None
    return out


def _config_dict():
    return {k: v for k, v in vars(C).items() if k.isupper()}


class RunLogger:
    def __init__(self, name: str, extra: dict = None, base_dir: str = None, copy_code: bool = True):
        base = os.path.join(ROOT, base_dir or C.RUNS_DIR)
        stamp = _dt.datetime.now().strftime("%Y-%m-%d_%H%M%S")
        self.run_id = f"{stamp}_{name}"
        self.dir = os.path.join(base, self.run_id)
        os.makedirs(self.dir, exist_ok=False)
        commit, dirty = _git()
        meta = dict(schema=SCHEMA, run_id=self.run_id, created=_dt.datetime.now().isoformat(timespec="seconds"),
                    code_hash=code_hash(), git_commit=commit, git_dirty=dirty, versions=_versions(),
                    config=_config_dict(), extra=extra or {})
        with open(os.path.join(self.dir, "meta.json"), "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=1, default=str)
        if copy_code:
            for path in _source_files():
                dst = os.path.join(self.dir, "code", os.path.relpath(path, ROOT))
                os.makedirs(os.path.dirname(dst), exist_ok=True)
                shutil.copy2(path, dst)
        self._dec = open(os.path.join(self.dir, "decisions.jsonl"), "a", encoding="utf-8") if C.LOG_DECISIONS else None
        self._ep = open(os.path.join(self.dir, "episodes.jsonl"), "a", encoding="utf-8")

    def decision(self, **fields):
        if self._dec is not None:
            self._dec.write(json.dumps(dict(schema=SCHEMA, run_id=self.run_id, **fields), default=_json) + "\n")

    def episode(self, **fields):
        self._ep.write(json.dumps(dict(schema=SCHEMA, run_id=self.run_id, **fields), default=_json) + "\n")

    def close(self):
        for f in (self._dec, self._ep):
            if f is not None:
                f.close()


def _json(o):
    try:
        import numpy as np
        if isinstance(o, np.ndarray):
            return [round(float(x), 5) for x in o]
        if isinstance(o, (np.floating, np.integer)):
            return o.item()
    except ImportError:
        pass
    return str(o)
