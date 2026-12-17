# Author: Yi-Tien Li
# Revised: 2026-12-17
# https://hub.tmu.edu.tw/en/persons/yi-tien-li/
# Copyright (c) 2026. All rights reserved. See RIGHTS.md for applicable rights and terms.

"""Convert anatomical NIfTI templates to the common model-array coordinate system."""
import argparse, hashlib, json
from pathlib import Path
import numpy as np
import nibabel as nib
ROOT = Path(__file__).resolve().parent
GRID = (121, 145, 121)
AFFINE = np.array([[-1.5,0,0,90],[0,1.5,0,-126],[0,0,1.5,-72],[0,0,0,1]], dtype=float)

def convert(templates, out):
    templates, out = Path(templates), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    meta = {}
    for stem, shape in [('TPM1_3', GRID+(3,)), ('Brain_Labels', GRID)]:
        path = templates/(stem+'.nii')
        img = nib.load(str(path))
        a = np.squeeze(img.get_fdata(dtype=np.float32))
        if a.shape != shape or not np.allclose(img.affine, AFFINE, atol=1e-4) or not np.isfinite(a).all():
            raise ValueError('Invalid template grid: '+str(path))
        if stem=='Brain_Labels':
            if not np.array_equal(a, np.rint(a)) or a.min()<0 or a.max()>116 or len(np.unique(a))<2:
                raise ValueError('Expected AAL integer labels 0–116')
            a = a.astype(np.uint8)
        elif a.min()<0 or a.max()>1 or not all(np.any(a[...,i]>=.5) for i in (0,2)):
            raise ValueError('Invalid tissue probabilities')
        array = np.flip(a.swapaxes(0,1),0).copy()
        if stem == 'Brain_Labels':
            # One binary mask per anatomical region; background has no channel.
            lookup = np.eye(117, dtype=np.uint8)[:, 1:]
            masks = np.lib.format.open_memmap(out/(stem+'.npy'), mode='w+', dtype=np.uint8, shape=array.shape+(116,))
            for start in range(0, array.shape[0], 8):
                masks[start:start+8] = lookup[array[start:start+8]]
            masks.flush()
            output_shape = masks.shape
            cropped_shape = masks[7:135,12:108,:112].shape
            del masks
        else:
            np.save(out/(stem+'.npy'),array,allow_pickle=False)
            output_shape = array.shape
            cropped_shape = array[7:135,12:108,:112].shape
        meta[stem] = dict(input_shape=list(a.shape), array_shape=list(output_shape), model_shape=list(cropped_shape), sha256=hashlib.sha256(path.read_bytes()).hexdigest())
        if stem == 'Brain_Labels':
            meta[stem]['channels'] = list(range(1,117))
            meta[stem]['encoding'] = 'one-hot binary masks (background excluded)'
    (out/'template_metadata.json').write_text(json.dumps(meta,indent=2)+'\n')
    return meta

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--templates',type=Path,default=ROOT/'templates');p.add_argument('--out',type=Path,required=True);a=p.parse_args();print(json.dumps(convert(a.templates,a.out),indent=2))
if __name__=='__main__':main()
