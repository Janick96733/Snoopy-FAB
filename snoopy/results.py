"""
results - one folder per evaluation run (D79): raw data, report and plots together, so tests and plots can be
recomputed later without simulating again.

    results/<YYYY-MM-DD>_<name>/
      meta.json        date, code version (git commit if available + fingerprint of the code), configuration,
                       toggles of the evaluation, models (run folders + their model_meta.json)
      episodes.csv     one row per scenario x goal x policy
      decisions.pkl    one record per decision (probes; RQ2: per simulated dispatcher)
      training/        val.csv + model_meta.json of every evaluated model
      report.md
      plots/           PNG + PDF (tools/plot_rq1.py, tools/plot_rq2.py)
"""

import hashlib
import json
import os
import pickle
import shutil
import subprocess
import time
from typing import Dict, Iterable, Optional

from snoopy import config as C

CODE_DIRS = ("snoopy", "core", "scenarios", "tools")
CONFIG_KEYS = ("GOAL_PRESETS", "METRIC_SCALES", "SEED_SPLITS", "PPO", "STYLE_PPO", "STYLE", "TOTAL_STEPS",
               "OBS_VARIANT", "BEST_RULE", "DISRUPTIONS", "UNSOLVABLE_PENALTY", "RQ1_VAL_RATIOS", "PRESET_PROB",
               "TUNED_HEURISTIC_FILE")


def results_dir(name: str, base: str = "results", reuse: Optional[str] = None) -> str:
    """reuse: an existing folder (its data are reused / extended); else base/<today>_<name>."""
    d = reuse or os.path.join(base, f"{time.strftime('%Y-%m-%d')}_{name}")
    os.makedirs(os.path.join(d, "plots"), exist_ok=True)
    os.makedirs(os.path.join(d, "training"), exist_ok=True)
    return d


def code_version(root: str = ".") -> Dict:
    commit = None
    try:
        commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=root, capture_output=True, text=True,
                                timeout=10).stdout.strip() or None
    except Exception:
        pass
    h = hashlib.sha1()
    for d in CODE_DIRS:
        for dirpath, _, files in sorted(os.walk(os.path.join(root, d))):
            if "__pycache__" in dirpath:
                continue
            for f in sorted(files):
                if f.endswith(".py"):
                    h.update(f.encode())
                    h.update(open(os.path.join(dirpath, f), "rb").read())
    return dict(git_commit=commit, code_fingerprint=h.hexdigest()[:12])


def _jsonable(v):
    try:
        json.dumps(v)
        return v
    except TypeError:
        return repr(v)


def config_snapshot() -> Dict:
    snap = {k: _jsonable(getattr(C, k)) for k in CONFIG_KEYS if hasattr(C, k)}
    f = getattr(C, "TUNED_HEURISTIC_FILE", None)
    if f and os.path.exists(f):
        snap["B9_weights"] = json.load(open(f, encoding="utf-8"))
    return snap


def write_meta(d: str, kind: str, toggles: Dict, models: Iterable[str] = (), extra: Dict = None) -> Dict:
    models = list(models)
    meta = dict(kind=kind, created=time.strftime("%Y-%m-%d %H:%M:%S"), **code_version(),
                config=config_snapshot(), toggles={k: _jsonable(v) for k, v in toggles.items()},
                models={os.path.basename(os.path.normpath(r)): _model_meta(r) for r in models}, **(extra or {}))
    json.dump(meta, open(os.path.join(d, "meta.json"), "w", encoding="utf-8"), indent=1)
    return meta


def _model_meta(run_dir: str) -> Dict:
    p = os.path.join(run_dir, "model_meta.json")
    return json.load(open(p, encoding="utf-8")) if os.path.exists(p) else {}


def copy_training(d: str, runs: Iterable[str]) -> None:
    """val.csv + model_meta.json (+ progress.csv) of every model into d/training/<run>/."""
    for r in runs:
        dst = os.path.join(d, "training", os.path.basename(os.path.normpath(r)))
        os.makedirs(dst, exist_ok=True)
        for f in ("val.csv", "model_meta.json", "progress.csv"):
            if os.path.exists(os.path.join(r, f)):
                shutil.copy2(os.path.join(r, f), os.path.join(dst, f))


def save_pickle(path: str, obj) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(obj, f)


def load_pickle(path: str):
    with open(path, "rb") as f:
        return pickle.load(f)


def latest(kind_prefix: str, base: str = "results") -> Optional[str]:
    """Newest results folder whose name ends with _<kind_prefix> (plot scripts: RESULTS = None)."""
    if not os.path.isdir(base):
        return None
    ds = [os.path.join(base, d) for d in sorted(os.listdir(base))
          if d.split("_", 1)[-1] == kind_prefix and os.path.isdir(os.path.join(base, d))]
    return ds[-1] if ds else None
