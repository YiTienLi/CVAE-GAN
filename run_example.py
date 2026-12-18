# Author: Yi-Tien Li
# Revised: 2026-12-18
# https://hub.tmu.edu.tw/en/persons/yi-tien-li/
# Copyright (c) 2026. All rights reserved. See RIGHTS.md for applicable rights and terms.

"""Prepare example MRI pairs and generate tables and figures from evaluation data."""
import argparse, json, subprocess, sys, shutil, os
from pathlib import Path
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parent


def run(name,*args):
    subprocess.run([sys.executable,str(ROOT/name),*map(str,args)],check=True,cwd=ROOT)


def report(source,out,B):
    from study_statistics import joined_cases, COLORS
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    d,clinical,image=joined_cases(source)
    out.mkdir(parents=True,exist_ok=False)
    if d.target.nunique()!=2: raise ValueError('Both outcome classes are required')
    records=[]
    for model in clinical:
        p=d[model+'_probability']; y=d.target
        records.append({'model':model,'Brier':float(((p-y)**2).mean()),'correct':int((d[model+'_prediction']==y).sum()),'pairs':len(d),'participants':d.Group.nunique()})
    pd.DataFrame(records).to_csv(out/'example_clinical_summary.csv',index=False)
    metrics=['GM_RMSE','CSF_RMSE','GM_MAE','CSF_MAE']
    if image:
        pd.DataFrame([dict(model=m,**{k:float(d[m+'_'+k].mean()) for k in metrics}) for m in image]).to_csv(out/'example_morphometry_summary.csv',index=False)
    fig,axs=plt.subplots(2,2,figsize=(10,8),constrained_layout=True); x=np.arange(len(d)); width=.8/max(1,len(clinical))
    for j,m in enumerate(clinical):
        axs[0,0].bar(x+(j-(len(clinical)-1)/2)*width,d[m+'_probability'],width,label=m,color=COLORS[m])
        axs[0,1].bar(x+(j-(len(clinical)-1)/2)*width,(d[m+'_probability']-d.target)**2,width,label=m,color=COLORS[m])
    axs[0,0].set_ylim(-.03,1.05);axs[0,0].scatter(x,d.target,marker='_',c='black',s=140,label='Observed outcome');axs[0,0].set_ylabel('Progression probability');axs[0,1].set_ylabel('Squared probability error')
    image_width=.8/max(1,len(image))
    for ax,k in zip(axs[1],metrics[:2]):
        for j,m in enumerate(image):ax.bar(x+(j-(len(image)-1)/2)*image_width,d[m+'_'+k],image_width,label='Observed latent reference' if m=='ObservedReference' else m,color=COLORS.get(m,'#777777'))
        ax.set_ylabel(k.replace('_',' '))
    for ax in axs.ravel():
        ax.set_xticks(x);ax.set_xticklabels(d.case,rotation=30,ha='right')
        if ax.get_legend_handles_labels()[0]: ax.legend(fontsize=7,loc='lower center',bbox_to_anchor=(.5,1.02),ncol=3,frameon=False)
    fig.savefig(out/'example_predictions.png',dpi=200);plt.close(fig)
    run('study_statistics.py',source,out/'statistics','--bootstrap',B,'--skip-rolling','--skip-variability')
    run('export_tables.py',out/'statistics',out/'example_statistics.xlsx')
    (out/'summary.json').write_text(json.dumps(dict(participants=int(d.Group.nunique()),pairs=len(d),progressive_pairs=int(d.target.sum()),bootstrap=B),indent=2)+'\n')



def observed_panels(work,qc,write_nifti=True):
    import nibabel as nib
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from plot_utils import axial_slice
    pairs=pd.read_csv(work/'pairs.csv'); qc.mkdir(parents=True,exist_ok=False)
    for r in pairs.itertuples(index=False):
        fig,axs=plt.subplots(2,3,figsize=(9,5),constrained_layout=True)
        for i,t in enumerate(('GM','CSF')):
            maps=[];aff=None
            for side in ('X','Y'):
                folder=work/getattr(r,side);paths=list(folder.glob('vbm_'+t+'.nii*'));img=nib.load(str(paths[0]));v=img.get_fdata(dtype=np.float32)/(getattr(r,'ICV_'+side)/1494388.967);maps.append(v);aff=img.affine
            for j,(v,label) in enumerate(zip([*maps,maps[1]-maps[0]],['Baseline','Follow-up','Change'])):
                if write_nifti: nib.save(nib.Nifti1Image(v,aff),str(qc/(r.case+'_'+t+'_'+label.lower()+'.nii.gz')))
                ax=axs[i,j];im=axial_slice(v,aff)
                if j==2:
                    mx=max(float(np.max(abs(im))),1e-6);ax.imshow(im,origin='lower',cmap='RdBu_r',vmin=-mx,vmax=mx)
                else:ax.imshow(im,origin='lower',cmap='gray')
                ax.set_title(t+' '+label);ax.axis('off')
        fig.savefig(qc/(r.case+'.png'),dpi=150);plt.close(fig)


def replot(prior,out,B):
    source=prior / "evaluation"
    work=prior / "input"
    pairs=pd.read_csv(work / "pairs.csv")
    cases=pd.read_csv(source / "cases.csv")
    if set(pairs.case)!=set(cases.case): raise ValueError("Evaluation case identifiers differ from example pairs")
    out.mkdir(parents=True,exist_ok=False)
    observed_panels(work,out / "observed",write_nifti=False)
    if any((source / "maps").glob("*/M[123]*.npz")):
        run("study_spatial.py",source,out / "spatial","--examples",len(pairs),"--individual-only","--figures-only")
    report(source,out / "results",B)
    (out / "execution.json").write_text(json.dumps(dict(mode="replot",prediction_source="existing evaluation CSV and maps",model_training=False,model_inference=False,bootstrap=B,repository_commit=os.environ.get("GITHUB_SHA")),indent=2)+"\n")

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--example',type=Path,default=ROOT/'example');p.add_argument('--out',type=Path,required=True);p.add_argument('--mode',choices=['reference','inference','prepare','tables','replot'],default='reference');p.add_argument('--inference-dir',type=Path,help='Existing inference output for replot mode');p.add_argument('--weights-root',type=Path);p.add_argument('--checkpoints',type=Path);p.add_argument('--models',nargs='+',choices=['M0','M1','M2','M3','Oracle']);p.add_argument('--samples',type=int);p.add_argument('--allow-sampling-override',action='store_true');p.add_argument('--bootstrap',type=int,default=5000);p.add_argument('--confirm-local-authorized-use',action='store_true');a=p.parse_args()
    ex=a.example.resolve();out=a.out.resolve()
    if out.exists():p.error('Use a new output directory')
    if a.mode=='replot':
        if not a.inference_dir: p.error('--mode replot requires --inference-dir')
        replot(a.inference_dir.resolve(),out,a.bootstrap)
        return
    if a.mode=='tables':
        report(ex/'reference',out,a.bootstrap)
        (out/'execution.json').write_text(json.dumps({'mode':'tables','prediction_source':'reference CSV','model_training':False,'model_inference':False,'bootstrap':a.bootstrap,'repository_commit':os.environ.get('GITHUB_SHA')},indent=2)+'\n')
        return
    if not (ex/'visits.csv').is_file() or not (ex/'pair_plan.csv').is_file():p.error('Provide the example visit and pair manifests')
    out.mkdir(parents=True);work=out/'input';work.mkdir();shutil.copyfile(ex/'visits.csv',work/'visits.csv');shutil.copyfile(ex/'pair_plan.csv',work/'pair_plan.csv')
    # Keep the relative visit paths alongside the generated pair table.
    for visit in pd.read_csv(ex/'visits.csv').visit:
        src=ex/visit;dst=work/visit;dst.mkdir(parents=True)
        for t in ('GM','WM','CSF'):
            matches=[src/('vbm_'+t+s) for s in ('.nii','.nii.gz') if (src/('vbm_'+t+s)).is_file()]
            if len(matches)!=1:raise FileNotFoundError(str(src/'vbm_'+t))
            shutil.copyfile(matches[0],dst/matches[0].name)
    run('build_pairs.py',work/'visits.csv',work/'pairs.csv','--plan',work/'pair_plan.csv')
    run('prepare.py',work/'pairs.csv',out/'arrays')
    observed_panels(work,out/'observed')
    pairs=pd.read_csv(work/'pairs.csv')
    if a.mode=='prepare':
        (out/'execution.json').write_text(json.dumps({'mode':'prepare','model_training':False,'model_inference':False,'repository_commit':os.environ.get('GITHUB_SHA')},indent=2)+'\n')
        return
    if a.mode=='reference':source=ex/'reference'
    else:
        if not a.checkpoints or not a.confirm_local_authorized_use:p.error('Inference requires checkpoint configuration and authorized weights')
        from checkpoint_io import load_config
        config=a.checkpoints.resolve(); weights_root=a.weights_root.resolve() if a.weights_root else config.parent
        cfg=load_config(config)
        models=a.models or [m for m in ('M0','M1','M2','M3','Oracle') if m in cfg['models']]
        if not models:p.error('Specify at least one configured model')
        source=out/'evaluation'
        args=['--arrays',out/'arrays','--weights-root',weights_root,'--config',config,'--index',out/'arrays/testing_index.csv','--out',source,'--manifest',work/'pairs.csv','--maps','--models',*models,'--confirm-local-authorized-use']
        if a.samples is not None: args+=['--samples',a.samples]
        if a.allow_sampling_override: args+=['--allow-sampling-override']
        run('study_eval.py',*args)
        if any(m in ('M1','M2','M3') for m in models):
            run('study_spatial.py',source,out/'spatial','--examples',len(pairs),'--individual-only')
    expected=set(pairs.case); observed=pd.read_csv(source/'cases.csv');
    if set(observed.case)!=expected:raise ValueError('Evaluation case identifiers differ from example pairs')
    joined=pairs.merge(observed,on='case',suffixes=('_pair','_eval'),validate='one_to_one')
    for k in ('AGE_X','AGE_Y','CDR_X','CDR_Y','ICV_X','ICV_Y'):
        if not np.allclose(joined[k+'_pair'],joined[k+'_eval'],rtol=0,atol=.5 if k.startswith('ICV') else 1e-4):raise ValueError('Evaluation metadata differs: '+k)
    report(source,out/'results',a.bootstrap)
    provenance={'mode':a.mode,'prediction_source':'reference CSV' if a.mode=='reference' else 'supplied checkpoint inference','model_training':False,'model_inference':a.mode=='inference','bootstrap':a.bootstrap,'repository_commit':os.environ.get('GITHUB_SHA')}
    if a.mode=='inference':
        provenance.update(models=models,requested_samples=a.samples,sampling_override=a.allow_sampling_override)
    (out/'execution.json').write_text(json.dumps(provenance,indent=2)+'\n')

if __name__=='__main__':main()
