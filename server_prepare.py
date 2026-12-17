"""Import Windows VBM transfer, construct pairs, and verify archived input convention.
MATLAB and raw T1 are neither needed nor accessed on this server.
"""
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


def archive_refs(v,plan,index,study):
    d=rebuild(v,plan); refs={}; cache={};info={}
    if len(index)!=len(d) or not np.array_equal(index.local_row.to_numpy(),np.arange(len(d))) or not np.array_equal(index.case,d.case):raise ValueError('Archived pair order mismatch')
    if index.duplicated(['source_split','source_row']).any():raise ValueError('Duplicate archive pair')
    for r,i in zip(d.itertuples(index=False),index.itertuples(index=False)):
        tag=f'{int(i.source_split):02d}'; j=int(i.source_row)
        if tag not in info:info[tag]=np.load(study/f'patient_info_testing_{tag}.npy',mmap_mode='r')
        z=np.asarray(info[tag][j,1:],float); expected=np.array([getattr(r,k) for k in FIELDS],float)
        if z.shape!=(9,) or not np.all(np.abs(z-expected)<=np.array([1e-4,1e-4,0,0,0,0,.5,.5,0])):raise ValueError('Archived metadata mismatch for '+r.case)
        for side in ('X','Y'):
            key=(side,tag); visit=getattr(r,side);icv=float(z[FIELDS.index('ICV_'+side)])
            if key not in cache:
                folder='current_data' if side=='X' else 'future_data';cache[key]=np.load(study/folder/'testing'/f'patient_img_testing_{side}_{tag}.npy',mmap_mode='r')
            arr=cache[key][j]
            if arr.shape!=(145,121,121,3):raise ValueError('Unexpected archived array shape')
            if visit in refs and (not np.array_equal(refs[visit][0],arr) or refs[visit][1]!=icv):raise ValueError('Repeated visit differs in archive')
            refs[visit]=(arr,icv)
    return refs


def choose_convention(old,nas,icv):
    factor=icv/STANDARD; options=[]
    for a,b in zip(old,nas):
        tol=max(1e-6,1e-4*float(np.sqrt(np.mean(a*a,dtype=np.float64))))
        e0=float(np.sqrt(np.mean((a-b)**2,dtype=np.float64)));e1=float(np.sqrt(np.mean((a-b*factor)**2,dtype=np.float64)));options.append((e0<=tol,e1<=tol,e0,e1))
    norm=all(x[0] for x in options); unscaled=all(x[1] for x in options)
    if norm==unscaled:raise ValueError('Cannot uniquely establish archived ICV convention: ICV={}, factor={}, RMSE_NAS={}, RMSE_NAS_times_factor={}'.format(icv, factor, [x[2] for x in options], [x[3] for x in options]))
    return ('nas_normalized' if norm else 'unscaled'),max(x[2] for x in options),max(x[3] for x in options)


def import_data(src,work,cfg):
    v=pd.read_csv(src/'visit_info.csv',dtype={'visit':str,'Group':str});validate_visits(v)
    if v.ICV_reprocessed.isna().any() or (v.ICV_reprocessed<=0).any():raise ValueError('Invalid reprocessed ICV')
    plan=pd.read_csv(src/'pair_plan.csv',dtype={'Group':str}) if (src/'pair_plan.csv').is_file() else None
    index=pd.read_csv(src/'case_index.csv') if (src/'case_index.csv').is_file() else None
    archive=index is not None
    if archive and (plan is None or not v.has_reference.eq(1).all()):raise ValueError('Archived review requires the original pair plan and reference maps')
    refs=archive_refs(v,plan,index,Path(cfg['study_root'])) if archive else {}
    if not archive and cfg.get('input_convention') != 'unscaled':raise ValueError('For new training/evaluation, explicitly set the input convention consistent with the checkpoint')
    oldroot=work/'original';newroot=work/'reprocessed';newroot.mkdir(parents=True,exist_ok=False)
    if archive:oldroot.mkdir()
    comparison=[];conv=[]
    for i,r in enumerate(v.itertuples(index=False)):
        s=src/r.visit;new=newroot/r.visit;new.mkdir(parents=True);raw=[];affs=[]
        for t in TISSUES:
            a,aff=nii(s/f'vbm_{t}.nii');raw.append(a);affs.append(aff)
        if not all(np.allclose(affs[0],a,atol=1e-5) for a in affs):raise ValueError('Tissue affine mismatch')
        reicv=float(r.ICV_reprocessed);volume=pd.read_csv(s/'volumes.csv')
        if len(volume)!=1 or not np.isclose(volume.ICV.iloc[0],reicv,atol=.5):raise ValueError('Visit ICV and MATLAB output differ')
        if archive:
            arr,icv=refs[r.visit];v.loc[i,'ICV']=icv
            old=[np.flip(arr[...,j],0).swapaxes(0,1) for j in range(3)];nas=[];naffs=[]
            for t in TISSUES:
                a,aff=nii(s/f'nas_{t}.nii');nas.append(a);naffs.append(aff)
            if not all(np.allclose(naffs[0],a,atol=1e-5) for a in naffs):raise ValueError('NAS tissue affine mismatch')
            convention,e0,e1=choose_convention(old,nas,icv);folder=oldroot/r.visit;folder.mkdir(parents=True)
            for j,t in enumerate(TISSUES):
                if convention=='nas_normalized':old[j]=old[j]*(icv/STANDARD)
                save_map(old[j],naffs[j],folder/f'vbm_{t}.nii')
        else: convention=cfg['input_convention'];icv=float(r.ICV);e0=e1=np.nan
        conv.append(dict(visit=r.visit,convention=convention,ICV_original=icv,ICV_reprocessed=reicv,NAS_RMSE=e0,NAS_times_ICV_RMSE=e1))
        for j,t in enumerate(TISSUES):
            a=raw[j];save_map(a,affs[j],new/f'vbm_{t}.nii')
            if archive:
                same=np.allclose(affs[j],naffs[j],atol=1e-5);diff=a-old[j] if same else None
                comparison.append(dict(visit=r.visit,tissue=t,grid_match=same,RMSE=float(np.sqrt(np.mean(diff**2,dtype=np.float64))) if same else np.nan,MAE=float(np.mean(abs(diff),dtype=np.float64)) if same else np.nan))
        shutil.copyfile(s/'volumes.csv',new/'volumes.csv')
    pd.DataFrame(conv).to_csv(work/'input_convention.csv',index=False)
    if archive:
        if len(set(x['convention'] for x in conv))!=1:raise ValueError('Mixed archived input conventions; resolve before inference')
        pd.DataFrame(comparison).to_csv(work/'preprocessing_comparison.csv',index=False)
        rebuild(v,plan).to_csv(oldroot/'pairs.csv',index=False)
    newv=v.copy();newv['ICV']=newv.ICV_reprocessed
    if plan is not None:d=rebuild(newv,plan)
    else:
        d,audit=enumerate_pairs(newv,json.loads(Path(cfg['pairing_rules']).read_text()));audit.to_csv(work/'pair_eligibility.csv',index=False)
    d.to_csv(newroot/'pairs.csv',index=False)
    if not archive:
        for part, q in d.groupby('Partition',sort=False):
            q=q.copy(); q['Row_Index']=q.groupby('Split_Index',sort=False).cumcount(); q[['Split_Index','Row_Index','case']].to_csv(work/f'{part.lower()}_index.csv',index=False)
    for name in ('case_index.csv','archived_reference_PRIVATE.csv','selection.json','DATA_NOTICE.txt','preprocess_metadata.json','preprocess_timing.csv','environment.txt'):
        if (src/name).is_file():shutil.copyfile(src/name,work/name)
    (work/'import_summary.json').write_text(json.dumps(dict(archived_review=archive,visits=len(v),pairs=len(d),participants=int(d.Group.nunique()),input_conventions=sorted(set(x['convention'] for x in conv))),indent=2)+'\n')
    print('Imported VBM and created pair manifests:',work)


def safe_extract(z,temp):
    for entry in z.infolist():
        name=entry.filename;p=Path(name)
        if p.is_absolute() or '..' in p.parts or '\\' in name or ':' in name:raise ValueError('Unsafe archive member')
        if entry.is_dir():continue
        if p.name=='T1.nii' or p.name.endswith('PRIVATE.csv') and p.name!='archived_reference_PRIVATE.csv':raise ValueError('Unexpected raw or source-identifying file in VBM transfer')
    z.extractall(temp)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('config',type=Path);p.add_argument('--stage',choices=['import','arrays','all'],default='all');p.add_argument('--confirm-local-authorized-use',action='store_true',required=True);a=p.parse_args();cfg=json.loads(a.config.read_text());work=outside(cfg['work']);os.umask(0o077)
    if a.stage in ('import','all'):
        work.mkdir(parents=True,exist_ok=False)
        with tempfile.TemporaryDirectory(prefix='transfer_',dir=work.parent) as d,zipfile.ZipFile(cfg['staged']) as z:
            safe_extract(z,Path(d));import_data(Path(d),work,cfg)
    if a.stage in ('arrays','all'):
        for n in ('original','reprocessed'):
            folder=work/n
            if folder.is_dir():prepare(folder/'pairs.csv',work/f'{n}_arrays')
        print('NPY conversion complete')

if __name__=='__main__':main()
