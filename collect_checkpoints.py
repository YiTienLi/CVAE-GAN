# Author: Yi-Tien Li
# Revised: 2026-12-18
# https://hub.tmu.edu.tw/en/persons/yi-tien-li/
# Copyright (c) 2026. All rights reserved. See RIGHTS.md for applicable rights and terms.

"""Discover trained model files and export an explicit checkpoint configuration."""
import argparse
import csv
import json
import math
import os
import re
from pathlib import Path
from checkpoint_io import MODELS, BRIDGE_META

ROOT = Path(__file__).resolve().parent


def resolve(root, value):
    return (root / value).resolve() if value else None


def h5_candidates(directory, generator=False):
    if not directory or not directory.is_dir():
        return []
    files = [p.resolve() for p in directory.rglob('*') if p.is_file() and p.suffix.lower() in ('.h5', '.hdf5')]
    if not generator:
        files = [p for p in files if not re.search(r'calibrat|discriminator|optimizer|brain.age', p.name, re.I)]
    return sorted(set(files))


def threshold_records(directory, keys, root, explicit_files):
    paths = set(resolve(root, x) for x in explicit_files)
    for d in directory:
        if d and d.is_dir():
            paths.update(p.resolve() for p in d.rglob('*.csv') if 'cutoff' in p.name.lower() or 'validation_selection' in p.name.lower())
    result = []
    for path in sorted(paths):
        if not path.is_file():
            continue
        with path.open(encoding='utf-8-sig', newline='') as f:
            reader = csv.DictReader(f)
            for row in reader:
                key = row.get('Model_Key') or row.get('Model') or ''
                if key.lower() not in keys or row.get('Prediction_Type', 'Raw').lower() != 'raw':
                    continue
                v = row.get('Validation_Selected_Cutoff') or row.get('Validation_Selected_Raw_Cutoff')
                ckpt = row.get('Predictor_Checkpoint') or row.get('predictor')
                try:
                    t = float(v)
                except (TypeError, ValueError):
                    continue
                if not math.isfinite(t) or not 0 <= t <= 1:
                    continue
                result.append(dict(file=str(path), predictor=ckpt or None, threshold=t, epoch=row.get('Global_Epoch'), scale=row.get('SD_Scale_Path') or None))
    return result


def unique(values):
    values = list(dict.fromkeys(values))
    return values[0] if len(values) == 1 else None


def choose_predictor(files, records, root, directory):
    candidates = {str(p) for p in files}
    matched = []
    for rec in records:
        path = rec['predictor']
        if not path:
            continue
        possible = {str(resolve(root, path)), str(resolve(directory, path))} & candidates
        if len(possible) == 1:
            matched.append((possible.pop(), rec['threshold'], rec.get('scale')))
    if matched:
        chosen = unique([m[0] for m in matched])
        t = unique([m[1] for m in matched if m[0] == chosen])
        scale = unique([m[2] for m in matched if m[0] == chosen and m[2]])
        return chosen, t, scale
    # Explicit canonical names are valid for a training directory produced by this repository.
    canon = directory / 'predictor.h5' if directory else None
    if canon and canon.is_file():
        threshold = directory / 'threshold.txt'
        return str(canon.resolve()), float(threshold.read_text()) if threshold.is_file() else None, None
    # List FINAL candidates in the inventory; never choose among multiple epochs by timestamp.
    finals = [str(x) for x in files if '_FINAL' in x.name.upper()]
    return unique(finals) or (str(files[0]) if len(files) == 1 else None), None, None


def scan(root, layout, destination):
    root = root.resolve(); destination = destination.resolve()
    if not root.is_dir():
        raise FileNotFoundError(root)
    if destination.exists() or ROOT == destination or ROOT in destination.parents:
        raise ValueError('Use a new inventory directory outside the repository')
    destination.mkdir(parents=True, mode=0o700)
    config = {'tpm': None, 'M1_generator': None, 'bridge_metadata': None, 'models': {}}
    inventory = {'root': str(root), 'models': {}, 'bridge': {}, 'M1_generators': []}
    dirs = [resolve(root, x) for x in layout.get('threshold_directories', [])]
    for m, spec in layout['models'].items():
        if m not in MODELS:
            raise ValueError('Unknown model: '+m)
        directory = resolve(root, spec['directory'])
        files = h5_candidates(directory)
        records = threshold_records(dirs + [directory], {x.lower() for x in spec.get('keys', [m])}, root, spec.get('threshold_files', []))
        chosen, threshold, saved_scale = choose_predictor(files, records, root, directory)
        record = {'predictor': chosen, 'threshold': threshold}
        entry = {'directory': str(directory), 'checkpoint_candidates': [str(x) for x in files], 'validation_records': records}
        if m == 'M3':
            scale_paths = set(directory.rglob('*.npz')) if directory.is_dir() else set()
            for d in spec.get('scale_directories', []):
                path = resolve(root, d)
                if path.is_dir():
                    scale_paths.update(path.rglob('*.npz'))
            scale_paths = sorted(str(p.resolve()) for p in scale_paths if 'scale' in p.name.lower())
            saved = resolve(root, saved_scale)
            record['scale'] = str(saved) if saved and saved.is_file() else unique(scale_paths)
            record['samples'] = spec.get('samples', 8)
            record['route'] = 'mean%d_sd%d' % (record['samples'], record['samples']-1)
            entry['scale_candidates'] = scale_paths
        config['models'][m] = record
        inventory['models'][m] = entry
    meta = resolve(root, layout.get('bridge_metadata', str(BRIDGE_META)))
    if meta.is_file():
        config['bridge_metadata'] = str(meta)
        raw = json.loads(meta.read_text())
        for k in ('M1_base_generator', 'common_adapter', 'selected_checkpoint', 'latent_normalization'):
            value = raw.get(k)
            p = resolve(root, value)
            alt = resolve(meta.parent, value)
            valid = sorted(set(str(x) for x in (p, alt) if x and x.is_file()))
            inventory['bridge'][k] = {'recorded_path': value, 'resolved_candidates': valid}
            config.setdefault('bridge_files', {})[k] = unique(valid)
        for k in ('timesteps', 'bridge_sample_steps', 'bridge_max_var'):
            inventory['bridge'][k] = raw.get(k)
    g = h5_candidates(resolve(root, layout.get('generator_directory')), generator=True)
    inventory['M1_generators'] = [str(x) for x in g]
    # The selected bridge backbone identifies the shared CVAE–GAN generator.
    # A different M1 generator may be specified explicitly.
    shared = config.get('bridge_files', {}).get('M1_base_generator')
    config['M1_generator'] = shared if shared else (str(g[0]) if len(g) == 1 else None)
    (destination/'checkpoint_candidates.json').write_text(json.dumps(inventory, indent=2)+'\n')
    (destination/'checkpoints.json').write_text(json.dumps(config, indent=2)+'\n')
    lines = ['Checkpoint inventory', 'Root: '+str(root), '', 'M1 generator: '+str(config['M1_generator']), 'Bridge metadata: '+str(config['bridge_metadata'])]
    for m, rec in config['models'].items():
        lines += ['', m+':', '  predictor: '+str(rec['predictor']), '  validation threshold: '+str(rec['threshold']), '  candidate files: '+str(len(inventory['models'][m]['checkpoint_candidates']))]
        if m == 'M3': lines += ['  SD scale: '+str(rec['scale']), '  sampling route: '+rec['route']]
    lines += ['', 'Open checkpoints.json and confirm the selected files and validation thresholds.', 'Use checkpoint_candidates.json to resolve empty or ambiguous fields.']
    (destination/'selection_summary.txt').write_text('\n'.join(lines)+'\n')
    print('\n'.join(lines))
    return config


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--layout', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    os.umask(0o077)
    scan(a.root, json.loads(a.layout.read_text()), a.out)


if __name__ == '__main__':
    main()
