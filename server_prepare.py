# Author: Yi-Tien Li
# Revised: 2026-12-17
# https://hub.tmu.edu.tw/en/persons/yi-tien-li/
# Copyright (c) 2026. All rights reserved. See RIGHTS.md for applicable rights and terms.

"""Import preprocessed VBM maps and construct longitudinal pair arrays."""
import argparse, json, os, shutil, tempfile, zipfile
from pathlib import Path
import numpy as np
import pandas as pd
from build_pairs import rebuild, enumerate_pairs, validate_visits
from prepare import prepare, FIELDS, STANDARD

ROOT=Path(__file__).resolve().parent
TISSUES=('GM','WM','CSF')


def outside(path):
    p=Path(path).resolve()
    if p==ROOT or ROOT in p.parents:raise ValueError('Use private storage outside repository')
    return p


def nii(path):
    import nibabel as nib
    img = nib.load(str(path))
    raw_shape = tuple(img.shape)
    zooms = tuple(float(z) for z in img.header.get_zooms())
    data = np.asarray(img.get_fdata(dtype=np.float32), dtype=np.float32)
    data = np.squeeze(data)
    affine = np.asarray(img.affine, dtype=np.float64)
    if affine.shape != (4, 4) or not np.isfinite(affine).all():
        raise ValueError('Invalid VBM affine: {} | shape={} | header_zooms={}'.format(path, raw_shape, zooms))
    spacing = np.linalg.norm(affine[:3, :3], axis=0)
    details = '{} | original_shape={} | squeezed_shape={} | header_zooms={} | affine_voxel_sizes={}'.format(path, raw_shape, data.shape, zooms, tuple(spacing.tolist()))
    if raw_shape[:3] != (121, 145, 121) or any(n != 1 for n in raw_shape[3:]) or data.shape != (121, 145, 121):
        raise ValueError('Unexpected VBM dimensions: ' + details)
    if not np.isfinite(data).all():
        raise ValueError('Nonfinite VBM values ({} voxels): {}'.format(int(np.count_nonzero(~np.isfinite(data))), details))
    if not np.allclose(spacing, 1.5, rtol=0, atol=1e-3) or abs(np.linalg.det(affine[:3, :3])) < 1e-8:
        raise ValueError('Unexpected VBM spatial grid: ' + details)
    return data, affine


def save_map(a,aff,path):
    import nibabel as nib
    x=nib.Nifti1Image(a.astype(np.float32),aff);x.set_qform(aff,code=1);x.set_sform(aff,code=1);x.header.set_xyzt_units('mm');nib.save(x,str(path))


def import_data(src,work,cfg):
    v=pd.read_csv(src/'visit_info.csv',dtype={'visit':str,'Group':str});validate_visits(v)
    if 'ICV_reprocessed' in v: v['ICV']=v.ICV_reprocessed
    folder=work/'reprocessed';folder.mkdir(parents=True,exist_ok=False)
    affine=None
    for r in v.itertuples(index=False):
        dest=folder/r.visit;dest.mkdir(parents=True)
        volume=pd.read_csv(src/r.visit/'volumes.csv')
        if len(volume)!=1 or not np.isclose(float(volume.ICV.iloc[0]),float(r.ICV),atol=.5):raise ValueError('Inconsistent ICV: '+r.visit)
        for t in TISSUES:
            a,aff=nii(src/r.visit/f'vbm_{t}.nii')
            if affine is None:affine=aff
            if not np.allclose(affine,aff,atol=1e-5):raise ValueError('Inconsistent VBM grid')
            save_map(a,aff,dest/f'vbm_{t}.nii')
        shutil.copyfile(src/r.visit/'volumes.csv',dest/'volumes.csv')
    v.to_csv(folder/'visits.csv',index=False)
    if (src/'pair_plan.csv').is_file():d=rebuild(v,pd.read_csv(src/'pair_plan.csv',dtype={'Group':str}))
    else:
        d,audit=enumerate_pairs(v,json.loads(Path(cfg['pairing_rules']).read_text()));audit.to_csv(work/'pair_eligibility.csv',index=False)
    d.to_csv(folder/'pairs.csv',index=False)
    for n in ('preprocess_metadata.json','preprocess_timing.csv','environment.txt'):
        if (src/n).is_file():shutil.copyfile(src/n,work/n)
    print('Imported {} visits and {} pairs'.format(len(v),len(d)))

def safe_extract(z,temp):
    for entry in z.infolist():
        name=entry.filename;p=Path(name)
        if p.is_absolute() or '..' in p.parts or '\\' in name or ':' in name:raise ValueError('Unsafe archive member')
        if entry.is_dir():continue
        if p.name=='T1.nii':raise ValueError('Unexpected raw T1 in VBM transfer')
    z.extractall(temp)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('config',type=Path);p.add_argument('--stage',choices=['import','arrays','all'],default='all');p.add_argument('--confirm-local-authorized-use',action='store_true',required=True);a=p.parse_args();cfg=json.loads(a.config.read_text());work=outside(cfg['work']);os.umask(0o077)
    if a.stage in ('import','all'):
        work.mkdir(parents=True,exist_ok=False)
        with tempfile.TemporaryDirectory(prefix='transfer_',dir=work.parent) as d,zipfile.ZipFile(cfg['staged']) as z:
            safe_extract(z,Path(d));import_data(Path(d),work,cfg)
    if a.stage in ('arrays','all'):
        for n in ('reprocessed',):
            folder=work/n
            if folder.is_dir():prepare(folder/'pairs.csv',work/f'{n}_arrays')
        print('NPY conversion complete')

if __name__=='__main__':main()
