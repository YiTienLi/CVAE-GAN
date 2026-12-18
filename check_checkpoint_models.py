# Author: Yi-Tien Li
# Revised: 2026-12-18
# https://hub.tmu.edu.tw/en/persons/yi-tien-li/
# Copyright (c) 2026. All rights reserved. See RIGHTS.md for applicable rights and terms.

"""Validate the supplied checkpoint tensors against the inference network architectures."""
import argparse
import json
from pathlib import Path
from authorized_weights import verify
from checkpoint_io import MODELS
from sampling import scale_info


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('bundle', type=Path)
    p.add_argument('--models', nargs='+', choices=MODELS)
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    if a.out.exists():
        p.error('Use a new validation report path')
    cfg = verify(a.bundle)
    import infer as m
    models = a.models or list(cfg['models'])
    records = []
    for name in models:
        m.tf.keras.backend.clear_session()
        if name == 'M1':
            m.initialize(a.bundle.resolve(), name, generator=cfg['M1_generator'])
        elif name in ('M2', 'M3'):
            m.initialize(a.bundle.resolve(), name)
        rec = cfg['models'][name]
        classifier = m.build_progression_predictor(m.CHANNELS[name], 9, name)
        classifier.load_weights(rec['predictor'])
        result = {'model': name, 'channels': m.CHANNELS[name], 'classifier_parameters': int(classifier.count_params()), 'weights_loaded': True}
        if name == 'M3':
            result['samples'] = scale_info(rec['scale'], rec)[1]
        records.append(result)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps({'models': records}, indent=2)+'\n')
    print('Checkpoint loading report:', a.out)


if __name__ == '__main__':
    main()
