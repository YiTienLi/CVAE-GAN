# Author: Yi-Tien Li
# Revised: 2026-12-18
# https://hub.tmu.edu.tw/en/persons/yi-tien-li/
# Copyright (c) 2026. All rights reserved. See RIGHTS.md for applicable rights and terms.

"""Resolve model checkpoint paths relative to the checkpoint configuration."""
import json
from pathlib import Path

MODELS = ("M0", "M1", "M2", "M3", "Oracle")
BRIDGE_META = Path("Output_model_Diff_ShallowUncond_BridgeCalibratedFinal/meta/run_result.json")

def load_config(path):
    path = Path(path).resolve()
    cfg = json.loads(path.read_text())
    def absolute(value):
        return str((path.parent / value).resolve()) if value else None
    for key in ("tpm", "M1_generator", "bridge_metadata"):
        cfg[key] = absolute(cfg.get(key))
    for key, value in cfg.get("bridge_files", {}).items():
        cfg["bridge_files"][key] = absolute(value)
    for model, record in cfg["models"].items():
        for key in ("predictor", "scale"):
            if key in record:
                record[key] = absolute(record[key])
    return cfg
