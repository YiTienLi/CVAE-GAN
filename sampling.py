# Author: Yi-Tien Li
# Revised: 2026-12-18
# https://hub.tmu.edu.tw/en/persons/yi-tien-li/
# Copyright (c) 2026. All rights reserved. See RIGHTS.md for applicable rights and terms.

"""Sampling settings and online sample moments."""
import re
import numpy as np

DEFAULT_SAMPLES = 8

def check_samples(n):
    if isinstance(n, bool) or int(n) != n or not 2 <= int(n) <= 99:
        raise ValueError("Sampling draws must be an integer from 2 to 99")
    return int(n)

def route(n):
    n = check_samples(n)
    return "mean%d_sd%d" % (n, n - 1)

def route_samples(value):
    match = re.fullmatch(r"mean([0-9]+)_sd([0-9]+)", str(value))
    if not match:
        raise ValueError("Invalid mean/SD sampling route")
    n = check_samples(int(match.group(1)))
    if int(match.group(2)) != n-1:
        raise ValueError("Sample SD requires N-1 degrees of freedom")
    return n

def scale_info(path, config=None):
    config = config or {}
    with np.load(path, allow_pickle=False) as data:
        scale = np.asarray(data["scale"], np.float32)
        saved = []
        if "samples" in data:
            saved.append(check_samples(data["samples"].item()))
        if "route" in data:
            saved.append(route_samples(data["route"].item()))
    if config.get("samples") is not None:
        saved.append(check_samples(config["samples"]))
    if config.get("route") is not None:
        saved.append(route_samples(config["route"]))
    if not saved:
        raise ValueError("Specify the M3 training sampling count or route in scale.npz or checkpoints.json")
    if len(set(saved)) != 1:
        raise ValueError("M3 scale and checkpoint sampling metadata disagree")
    if scale.shape != (2,) or not np.isfinite(scale).all() or np.any(scale <= 0):
        raise ValueError("Two positive finite training SD scales required")
    return scale, saved[0]

def resolve_samples(requested, trained=None, allow_override=False):
    n = check_samples(requested if requested is not None else (trained if trained is not None else DEFAULT_SAMPLES))
    if trained is not None and n != trained and not allow_override:
        raise ValueError("M3 sampling count differs from training; use --allow-sampling-override for a sensitivity run")
    return n

def moments(draws, samples=DEFAULT_SAMPLES):
    samples = check_samples(samples)
    mean = None
    count = 0
    for count, value in enumerate(draws, 1):
        if mean is None:
            mean = np.array(value, copy=True)
            ss = np.zeros_like(mean)
        else:
            delta = value - mean
            mean += delta / count
            ss += delta * (value - mean)
    if mean is None or count != samples:
        raise ValueError("Unexpected number of stochastic draws")
    return mean, np.sqrt(np.maximum(ss / (samples-1), 0))
