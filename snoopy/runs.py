"""
runs - find trained models in config.RUNS_DIR (each run folder has model_meta.json + checkpoints).
"""

import json
import os
from typing import Optional

from snoopy import config as C


def find_run(spec: Optional[str] = None, purpose: str = "final", checkpoint: str = "best_model.zip") -> str:
    """Run folder of a model. spec: None = latest run with `purpose`; a run folder (full path or name
    under runs/); a path to the checkpoint .zip; or a purpose ("final", "style", ...) = latest run with
    that purpose. Raises FileNotFoundError if nothing matches."""
    if spec:
        spec = str(spec).rstrip("/\\")
        if spec.endswith(".zip"):
            spec = os.path.dirname(spec) or "."
        for d in (spec, os.path.join(C.RUNS_DIR, spec)):
            if os.path.exists(os.path.join(d, checkpoint)):
                return d
        purpose = spec
    runs = []
    if os.path.isdir(C.RUNS_DIR):
        for d in sorted(os.listdir(C.RUNS_DIR)):
            meta = os.path.join(C.RUNS_DIR, d, "model_meta.json")
            if os.path.exists(meta) and os.path.exists(os.path.join(C.RUNS_DIR, d, checkpoint)):
                if json.load(open(meta, encoding="utf-8")).get("purpose") == purpose:
                    runs.append(os.path.join(C.RUNS_DIR, d))
    if not runs:
        raise FileNotFoundError(f'model "{spec or purpose}" not found: use None (latest "{purpose}" run), a '
                                f'purpose, or a folder in {C.RUNS_DIR}/ that contains {checkpoint}')
    return runs[-1]
