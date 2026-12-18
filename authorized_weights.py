# Author: Yi-Tien Li
# Revised: 2026-12-18
# https://hub.tmu.edu.tw/en/persons/yi-tien-li/
# Copyright (c) 2026. All rights reserved. See RIGHTS.md for applicable rights and terms.

"""Create or verify a portable, authorized inference checkpoint bundle."""
import argparse
import hashlib
import json
import os
import shutil
import stat
import zipfile
import numpy as np
from pathlib import Path
from checkpoint_io import BRIDGE_META, MODELS, load_config
from sampling import scale_info, route

ROOT = Path(__file__).resolve().parent

def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1024*1024), b""):
            h.update(chunk)
    return h.hexdigest()

def make(root, config, destination, models):
    root, config, destination = Path(root).resolve(), Path(config).resolve(), Path(destination).resolve()
    if destination.exists() or ROOT == destination or ROOT in destination.parents:
        raise ValueError("Choose a new bundle directory outside the repository")
    cfg = load_config(config)
    records = {"tpm": None, "models": {}}
    sources = {}
    def add(source, target):
        if not source:
            raise ValueError("Missing selected file for " + target)
        source = Path(source).resolve()
        if not source.is_file():
            raise FileNotFoundError(source)
        sources[target] = source
        return target
    if cfg.get("tpm"):
        records["tpm"] = add(cfg["tpm"], "weights/TPM1_3.npy")
    bridge = any(m in ("M2", "M3") for m in models)
    if bridge:
        meta_path = Path(cfg.get("bridge_metadata") or root / BRIDGE_META)
        meta = json.loads(meta_path.read_text())
        fields = ("timesteps", "bridge_sample_steps", "bridge_max_var")
        clean = {k: meta[k] for k in fields}
        if meta.get("model_type", "bridge") != "bridge":
            raise ValueError("Expected Brownian-bridge metadata")
        clean["model_type"] = "bridge"
        for key, target in (("M1_base_generator", "weights/bridge_generator.h5"),
                            ("common_adapter", "weights/decoder_adapter.h5"),
                            ("selected_checkpoint", "weights/denoiser.h5"),
                            ("latent_normalization", "weights/latent_normalization.npz")):
            source = Path(cfg.get("bridge_files", {}).get(key) or meta[key])
            if not source.is_absolute():
                candidates = {p.resolve() for p in (root/source, meta_path.parent/source) if p.is_file()}
                if len(candidates) != 1:
                    raise ValueError("Resolve the bridge dependency explicitly: " + key)
                source = candidates.pop()
            clean[key] = add(source, target)
        with np.load(sources[clean["latent_normalization"]], allow_pickle=False) as data:
            mean = np.asarray(data["common_mean"])
            std = np.asarray(data["common_std"])
            if mean.shape != (64,) or std.shape != (64,) or not np.isfinite(mean).all() or not np.isfinite(std).all() or np.any(std <= 0):
                raise ValueError("Expected 64 finite latent means and positive standard deviations")
        if not 2 <= int(clean["bridge_sample_steps"]) <= int(clean["timesteps"]) or not np.isfinite(float(clean["bridge_max_var"])) or float(clean["bridge_max_var"]) <= 0:
            raise ValueError("Invalid bridge sampling metadata")
    if "M1" in models:
        records["M1_generator"] = add(cfg["M1_generator"], "weights/M1_generator.h5")
    for model in models:
        r = cfg["models"][model]
        if r.get("threshold") is None:
            raise ValueError("Missing validation threshold: " + model)
        threshold = float(r["threshold"])
        if not 0 <= threshold <= 1:
            raise ValueError("Invalid validation threshold: " + model)
        rec = {"predictor": add(r["predictor"], "weights/"+model+"/predictor.h5"), "threshold": threshold}
        if model == "M3":
            _, n = scale_info(r["scale"], r)
            rec.update(scale=add(r["scale"], "weights/M3/scale.npz"), samples=n, route=route(n))
        records["models"][model] = rec
    destination.mkdir(parents=True, mode=0o700)
    for rel, src in sources.items():
        target = destination / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, target)
    if bridge:
        target = destination / BRIDGE_META
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(clean, indent=2)+"\n")
    (destination/"checkpoints.json").write_text(json.dumps(records,indent=2)+"\n")
    inventory = {str(f.relative_to(destination)).replace(os.sep,"/"): sha256(f) for f in sorted(destination.rglob("*")) if f.is_file()}
    (destination/"SHA256SUMS.json").write_text(json.dumps(inventory,indent=2)+"\n")
    return destination

def verify(directory):
    directory = Path(directory).resolve()
    sums = json.loads((directory/"SHA256SUMS.json").read_text())
    actual = {str(f.relative_to(directory)).replace(os.sep,"/") for f in directory.rglob("*") if f.is_file()}
    if actual != set(sums) | {"SHA256SUMS.json"}:
        raise ValueError("Bundle file inventory differs")
    for rel, digest in sums.items():
        entry = directory/rel
        file = entry.resolve()
        if directory not in file.parents or entry.is_symlink() or sha256(file) != digest:
            raise ValueError("Bundle checksum mismatch: "+rel)
    cfg = load_config(directory/"checkpoints.json")
    def require_bundle_file(value):
        if not value:
            raise ValueError("Missing checkpoint dependency")
        path = Path(value).resolve()
        if directory not in path.parents or not path.is_file():
            raise ValueError("Checkpoint dependency must be inside the bundle")
    if not cfg["models"] or any(x not in MODELS for x in cfg["models"]):
        raise ValueError("Invalid model list")
    if cfg.get("tpm"):
        require_bundle_file(cfg["tpm"])
    if "M1" in cfg["models"]:
        require_bundle_file(cfg["M1_generator"])
    for model, record in cfg["models"].items():
        require_bundle_file(record["predictor"])
        if not 0 <= float(record["threshold"]) <= 1:
            raise ValueError("Invalid validation threshold: " + model)
        if model == "M3":
            require_bundle_file(record["scale"])
            scale_info(record["scale"], record)
    if any(m in cfg["models"] for m in ("M2", "M3")):
        meta = json.loads((directory/BRIDGE_META).read_text())
        for key in ("M1_base_generator", "common_adapter", "selected_checkpoint", "latent_normalization"):
            require_bundle_file(directory/meta[key])
    return cfg

def archive(directory, target):
    directory, target = Path(directory).resolve(), Path(target).resolve()
    if target.exists() or ROOT in target.parents or directory in target.parents:
        raise ValueError("Choose a new archive outside the repository and bundle")
    verify(directory)
    with zipfile.ZipFile(target,"x",compression=zipfile.ZIP_DEFLATED,allowZip64=True) as z:
        for file in sorted(directory.rglob("*")):
            if file.is_file(): z.write(file,file.relative_to(directory))
    return sha256(target)

def extract(archive_path, destination, expected):
    archive_path, destination = Path(archive_path), Path(destination).resolve()
    if sha256(archive_path).lower() != expected.lower():
        raise ValueError("Archive checksum mismatch")
    destination.mkdir(parents=True,exist_ok=False,mode=0o700)
    with zipfile.ZipFile(archive_path) as z:
        seen=set()
        for item in z.infolist():
            target=(destination/item.filename).resolve()
            if destination not in target.parents or item.filename in seen or stat.S_ISLNK(item.external_attr >> 16):
                raise ValueError("Invalid bundle archive member")
            seen.add(item.filename)
            if item.is_dir(): continue
            target.parent.mkdir(parents=True,exist_ok=True)
            with z.open(item) as src, target.open("xb") as dst: shutil.copyfileobj(src,dst)
    return verify(destination)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest="command",required=True)
    m=sub.add_parser("make");m.add_argument("--weights-root",type=Path,required=True);m.add_argument("--config",type=Path,required=True);m.add_argument("--out",type=Path,required=True);m.add_argument("--models",nargs="+",choices=MODELS,default=list(MODELS));m.add_argument("--zip",type=Path);m.add_argument("--confirm-local-authorized-use",action="store_true",required=True)
    v=sub.add_parser("verify");v.add_argument("directory",type=Path)
    a=p.parse_args()
    if a.command=="verify":
        cfg=verify(a.directory); print("Verified checkpoint files:",", ".join(cfg["models"]))
    else:
        if len(set(a.models))!=len(a.models):p.error("Duplicate model names")
        os.umask(0o077)
        directory=make(a.weights_root,a.config,a.out,a.models)
        print("Checkpoint bundle:",directory)
        if a.zip:print("Archive SHA256:",archive(directory,a.zip))
if __name__=="__main__":main()
