# Author: Yi-Tien Li
# Revised: 2026-12-18
# https://hub.tmu.edu.tw/en/persons/yi-tien-li/
# Copyright (c) 2026. All rights reserved. See RIGHTS.md for applicable rights and terms.

"""Export individual NIfTI results, group contrasts and participant-cluster voxel tests."""
import argparse, itertools, tempfile
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import t as t_dist
from statsmodels.stats.multitest import multipletests
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from study_eval import fidelity
from plot_utils import axial_slice


def bh(p):
    a=p.ravel(); valid=np.isfinite(a); q=np.full_like(a,np.nan); q[valid]=multipletests(a[valid],method='fdr_bh')[1]; return q.reshape(p.shape)


def ttest_voxels(a):
    n=len(a); mu=a.mean(0,dtype=np.float64); var=a.var(0,ddof=1,dtype=np.float64) if n>1 else np.full(a.shape[1:],np.nan); se=np.sqrt(var/n); t=np.divide(mu,se,out=np.full(mu.shape,np.nan),where=se>0); return mu,t,2*t_dist.sf(abs(t),n-1)


def cluster_group(a,b,ids_a,ids_b):
    """Difference of participant-averaged group means, OLS cluster sandwich (CR1)."""
    n0,n1=len(a),len(b); m0=a.mean(0,dtype=np.float64); m1=b.mean(0,dtype=np.float64); delta=m1-m0
    ids=sorted(set(ids_a)|set(ids_b)); ix0={x:i for i,x in enumerate(ids_a)};ix1={x:i for i,x in enumerate(ids_b)}; ss=np.zeros_like(delta)
    for pid in ids:
        u=np.zeros_like(delta)
        if pid in ix0: u-=(a[ix0[pid]]-m0)/n0
        if pid in ix1: u+=(b[ix1[pid]]-m1)/n1
        ss+=u*u
    G=len(ids); N=n0+n1
    if G<2 or N<=2: return delta,np.full_like(delta,np.nan),np.full_like(delta,np.nan)
    se=np.sqrt(ss*(G/(G-1))*((N-1)/(N-2))); t=np.divide(delta,se,out=np.full_like(delta,np.nan),where=se>0);return delta,t,2*t_dist.sf(abs(t),G-1)


def save_maps(out,prefix,a,aff):
    import nibabel as nib
    for i,t in enumerate(('GM','CSF')): nib.save(nib.Nifti1Image(a[...,i].astype(np.float32),aff),out/f'{prefix}_{t}.nii.gz')


def panel(arrays, labels, out, kind, aff):
    tissues = ['GM', 'CSF']
    fig, axs = plt.subplots(2, len(arrays), figsize=(2.65 * len(arrays), 5.6), squeeze=False, constrained_layout=True)
    def quantity(label):
        if kind == 'contrast' or 'delta' in label.lower():
            return 'delta'
        if 'sd' in label.lower():
            return 'sd'
        if 'error' in label.lower() or kind == 'error':
            return 'error'
        return 'anatomy'
    quantities = [quantity(label) for label in labels]
    for i, tissue in enumerate(tissues):
        limits = {key: max(max(float(np.nanpercentile(np.abs(a[..., i]), 99)) for a, q in zip(arrays, quantities) if q == key), 1e-8) for key in set(quantities)}
        for j, (a, label, key) in enumerate(zip(arrays, labels, quantities)):
            ax = axs[i, j]
            img = axial_slice(a[..., i], aff)
            vmax = limits[key]
            signed = key == 'delta'
            im = ax.imshow(img, origin='lower', cmap='RdBu_r' if signed else 'gray', vmin=-vmax if signed else 0, vmax=vmax)
            ax.set_title(f'{tissue} | {label}', fontsize=8)
            ax.axis('off')
            fig.colorbar(im, ax=ax, fraction=.046, shrink=.70, pad=.04)
    fig.savefig(out, dpi=200)
    plt.close(fig)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('results',type=Path);p.add_argument('output',type=Path);p.add_argument('--affine',type=Path,help='Actual cropped affine as 4x4 NPY (required if absent from inference output)');p.add_argument('--examples',type=int,default=2);p.add_argument('--voxel-tests',action='store_true');p.add_argument('--individual-only',action='store_true',help='Export individual maps only; use for curated examples');p.add_argument('--figures-only',action='store_true',help='Redraw individual figures without exporting NIfTI files');a=p.parse_args()
    if a.figures_only and not a.individual_only: p.error('--figures-only requires --individual-only')
    d=pd.read_csv(a.results/'cases.csv'); out=a.output;out.mkdir(parents=True,exist_ok=False);aff=np.load(a.affine or a.results/'cropped_affine.npy'); assert aff.shape==(4,4) and abs(np.linalg.det(aff[:3,:3]))>0
    root=a.results/'maps'; mods=[m for m in ('M1','M2','M3','M2FT','M3FT') if (root/d.case.iloc[0]/f'{m}.npz').is_file()]; names=['observed']+mods
    if not mods: raise ValueError('Missing --maps inference outputs')
    # Pre-specified first observed case per outcome, not chosen by model performance.
    for case in d.sort_values('case').groupby('target').head(a.examples).case:
        dest=out/'individual'/case;dest.mkdir(parents=True); b=root/case
        with np.load(b/'observed.npz') as z: obs={k:z[k] for k in z.files}
        if not a.figures_only:
            for k,v in obs.items(): save_maps(dest,k,v,aff)
        vals=[obs['followup'],obs['delta']];labels=['Observed follow-up','Observed delta'];err=[];el=[]
        for m in mods:
            with np.load(b/f'{m}.npz') as z:
                if not a.figures_only:
                    for k in z.files: save_maps(dest,m+'_'+k,z[k],aff)
                vals.append(z['delta']);labels.append(m+' delta');err.append(z['absolute_error']);el.append(m+' error')
                if 'sd' in z: vals.append(z['sd']);labels.append(m+' SD')
        panel(vals,labels,dest/'longitudinal_maps.png','individual',aff);panel(err,el,dest/'absolute_error.png','error',aff)
    # For every model, participant means are calculated separately in each outcome group.
    # Disk-backed arrays avoid holding the entire cohort's individual maps in RAM.
    if a.individual_only or d.target.nunique()!=2: return
    contrasts={};records=[]
    for m in names:
        with tempfile.TemporaryDirectory(dir=out) as tmp:
            grp={}; ids={}
            for target in (0,1):
                gs=list(d[d.target.eq(target)].groupby('Group',sort=True)); ids[target]=[pid for pid,_ in gs]; shape=(len(gs),128,96,112,2); mm=np.lib.format.open_memmap(Path(tmp)/f'g{target}.npy',mode='w+',dtype=np.float32,shape=shape)
                for i,(_,q) in enumerate(gs):
                    total=np.zeros(shape[1:],dtype=np.float64)
                    for case in q.case:
                        with np.load(root/case/f'{m}.npz') as z: total+=z['delta']
                    mm[i]=total/len(q)
                mm.flush();grp[target]=mm
            # Process along the first spatial axis to bound memory, then FDR jointly over tissues.
            shp=shape[1:]; delta=np.zeros(shp,np.float32); pval=np.full(shp,np.nan,np.float32); tval=np.full(shp,np.nan,np.float32); means={k:np.zeros(shp,np.float32) for k in (0,1)}; pg={k:np.full(shp,np.nan,np.float32) for k in (0,1)}; tg={k:np.full(shp,np.nan,np.float32) for k in (0,1)}
            for start in range(0,128,4):
                sl=slice(start,start+4); n0=grp[0][:,sl];n1=grp[1][:,sl]
                for k,v in [(0,n0),(1,n1)]:
                    means[k][sl]=v.mean(0,dtype=np.float64)
                    if a.voxel_tests: _,tg[k][sl],pg[k][sl]=ttest_voxels(v)
                delta[sl]=means[1][sl]-means[0][sl]
                if a.voxel_tests: _,tval[sl],pval[sl]=cluster_group(n0,n1,ids[0],ids[1])
            for k in (0,1):
                save_maps(out,f'{m}_group{k}_mean',means[k],aff)
                if a.voxel_tests: save_maps(out,f'{m}_group{k}_t',tg[k],aff);save_maps(out,f'{m}_group{k}_q',bh(pg[k]),aff)
            save_maps(out,m+'_progressive_minus_nonprogressive',delta,aff);contrasts[m]=delta
            if a.voxel_tests: save_maps(out,m+'_contrast_t',tval,aff);save_maps(out,m+'_contrast_q',bh(pval),aff)
            if m!='observed':
                for i,t in enumerate(('GM','CSF')): records.append(dict(model=m,tissue=t,**fidelity(delta[...,i],contrasts['observed'][...,i])))
            del grp
    panel(list(contrasts.values()),list(contrasts),out/'group_contrasts.png','contrast',aff);pd.DataFrame(records).to_csv(out/'group_contrast_fidelity.csv',index=False)
    # Cohort-average sampling SD and reconstruction error (spatial mean maps).
    for m in [v for v in mods if v in ('M3','M3FT')]:
        accum={k:np.zeros((128,96,112,2),dtype=np.float64) for k in ('sd','absolute_error')}
        for case in d.case:
            with np.load(root/case/f'{m}.npz') as z:
                for k in accum: accum[k]+=z[k]
        for k,v in accum.items(): save_maps(out,m+'_mean_'+k,v/len(d),aff)
        panel([v/len(d) for v in accum.values()],list(accum),out/f'{m}_SD_error.png','error',aff)
    print('Spatial maps and figures:',out)
if __name__=='__main__':main()
