# Author: Yi-Tien Li
# Revised: 2026-12-18
# https://hub.tmu.edu.tw/en/persons/yi-tien-li/
# Copyright (c) 2026. All rights reserved. See RIGHTS.md for applicable rights and terms.

"""Evaluate model checkpoints and export per-pair maps and fidelity metrics."""
import argparse, json, os, hashlib
from pathlib import Path
import numpy as np
import pandas as pd
from checkpoint_io import load_config, BRIDGE_META
from sampling import scale_info, resolve_samples

FIELDS='Group AGE_X AGE_Y GENDER APOE CDR_X CDR_Y ICV_X ICV_Y RACE'.split()
ROOT=Path(__file__).resolve().parent
MODELS=('M0','M1','M2','M3','Oracle')


def fidelity(pred, observed):
    pred=np.asarray(pred,dtype=np.float64).ravel(); observed=np.asarray(observed,dtype=np.float64).ravel()
    d=pred-observed; rmse=np.sqrt(np.mean(d*d)); a=pred-pred.mean(); b=observed-observed.mean(); den=np.sqrt(np.dot(a,a)*np.dot(b,b))
    return {'RMSE':float(rmse),'MAE':float(np.mean(abs(d))),'PCC':float(np.dot(a,b)/den) if den>0 else np.nan,'PSNR':float(20*np.log10(max(np.ptp(observed),1e-8)/max(rmse,1e-8)))}


def image_metrics(pred,y,masks):
    out={}
    for i,t in enumerate(('GM','CSF')):
        for k,v in fidelity(pred[...,i][masks[...,i]],y[...,i][masks[...,i]]).items(): out[t+'_'+k]=v
    both=fidelity(pred[masks],y[masks])
    for k in ('RMSE','MAE'): out[k]=both[k]
    for k in ('PCC','PSNR'): out[k]=(out['GM_'+k]+out['CSF_'+k])/2
    return out


def read_index(arrays,mode,index):
    records=[]
    for f in sorted(arrays.glob(f'patient_info_{mode}_??.npy')):
        s=int(f.stem[-2:]); z=np.load(f)
        if z.ndim!=2 or z.shape[1]!=10: raise ValueError('Invalid study metadata')
        d=pd.DataFrame(z,columns=FIELDS); d['split']=s; d['row']=np.arange(len(d)); records.append(d)
    if not records: raise FileNotFoundError('No study metadata blocks')
    d=pd.concat(records,ignore_index=True)
    d['source_split']=d.split; d['source_row']=d.row
    if index:
        q=pd.read_csv(index)
        if 'local_row' in q:
            q['split']=0; q['row']=q.local_row
        else:
            q=q.rename(columns={'Split_Index':'split','Row_Index':'row'}); q['source_split']=q.split; q['source_row']=q.row
        columns=['split','row','source_split','source_row']+(['case'] if 'case' in q else [])+(['Patient_ID'] if 'Patient_ID' in q else [])
        d=d.drop(columns=['source_split','source_row']).merge(q[columns],on=['split','row'],validate='one_to_one')
        if len(d)!=len(q): raise ValueError('Some requested pairs absent from array files')
        if 'Patient_ID' in d: d['Group']=pd.factorize(d.pop('Patient_ID'))[0]+1
    if 'case' not in d: d['case']=[f'case-{i+1:05d}' for i in range(len(d))]
    if d.case.duplicated().any() or not np.isfinite(d[FIELDS].to_numpy()).all(): raise ValueError('Invalid evaluation metadata')
    return d


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--arrays',type=Path,required=True); p.add_argument('--weights-root',type=Path,required=True); p.add_argument('--config',type=Path,required=True)
    p.add_argument('--index',type=Path); p.add_argument('--out',type=Path,required=True); p.add_argument('--mode',choices=['testing','validating'],default='testing')
    p.add_argument('--samples',type=int,help='M3 draws (default: 8 or training metadata)'); p.add_argument('--allow-sampling-override',action='store_true'); p.add_argument('--models',nargs='+',choices=MODELS+('M2FT','M3FT'),default=list(MODELS)); p.add_argument('--maps',action='store_true'); p.add_argument('--select-thresholds',action='store_true'); p.add_argument('--phase1-only',action='store_true'); p.add_argument('--manifest',type=Path,help='Local pairs.csv for NIfTI coordinate reference'); p.add_argument('--adapted',type=Path); p.add_argument('--confirm-local-authorized-use',action='store_true',required=True)
    a=p.parse_args(); import infer as m
    from scipy.stats import spearmanr
    arrays=a.arrays.resolve(); wr=a.weights_root.resolve(); out=a.out.resolve()
    if out==ROOT or ROOT in out.parents: p.error('Keep participant results outside the repository')
    cfg=load_config(a.config)
    if len(set(a.models))!=len(a.models): p.error('Choose each model once')
    trained_samples=None; m3_scale=None
    if 'M3' in a.models and not a.phase1_only:
        m3_scale,trained_samples=scale_info(cfg['models']['M3']['scale'],cfg['models']['M3'])
    m.M3_SD_SAMPLES=resolve_samples(a.samples,trained_samples,a.allow_sampling_override)
    if a.select_thresholds and (a.mode!='validating' or a.phase1_only): p.error('Threshold selection requires a validation partition')
    d=read_index(arrays,a.mode,a.index)
    cond,target=m.build_cond_and_target_from_z(d[FIELDS].to_numpy(dtype=float)); d['target']=target.astype(int); d['interval']=d.AGE_Y-d.AGE_X
    d['Group']=pd.factorize(d.Group)[0]+1
    if cfg.get('tpm'):
        template=np.squeeze(np.load(Path(cfg['tpm']),allow_pickle=False))
    else:
        import nibabel as nib
        template=np.flip(nib.load(str(ROOT/'templates/TPM1_3.nii')).get_fdata(dtype=np.float32).swapaxes(0,1),0)
    tpm=template[7:135,12:108,:112,:][...,[0,2]]; masks=tpm>=.5
    if masks.shape!=(128,96,112,2) or not masks[...,0].any() or not masks[...,1].any(): raise ValueError('Incorrect TPM grid')
    phase_models=[x for x in a.models if x not in ('M0','Oracle')]
    if a.phase1_only and len(phase_models)!=len(a.models): p.error('--phase1-only requires M1/M2/M3/M2FT/M3FT')
    paths={}
    for model in a.models:
        if model in ('M2FT','M3FT'):
            if not a.adapted or not a.adapted.is_file(): p.error('Adapted checkpoint required')
            continue
        if a.phase1_only: continue
        c=cfg['models'][model]; paths[model]=Path(c['predictor']); t=0.5 if a.select_thresholds else float(c['threshold'])
        if not paths[model].is_file() or not 0<=t<=1: raise ValueError(f'Invalid {model} weights or threshold')
    for path in [Path(cfg['models']['M3']['scale'])] if 'M3' in a.models and not a.phase1_only else []:
        if not path.is_file(): raise FileNotFoundError(path)
    out.mkdir(parents=True,exist_ok=False); d.to_csv(out/'cases.csv',index=False)
    if a.maps: (out/'maps').mkdir()
    reference_rows = []
    has_bridge=(wr/BRIDGE_META).is_file()
    if any(model in ('M2','M3','M2FT','M3FT') for model in a.models) and not has_bridge:
        raise FileNotFoundError(wr/BRIDGE_META)
    # Process models sequentially to limit GPU memory.
    for model in a.models:
        base=model[:-2] if model.endswith('FT') else model; adapted=model.endswith('FT'); clinical=not adapted and not a.phase1_only
        m.tf.keras.backend.clear_session()
        if model in phase_models and has_bridge: m.initialize(wr,'M2',adapted=str(a.adapted) if adapted else None)
        m1_components=None
        if model=='M1':
            generator=cfg.get('M1_generator')
            if not generator or not Path(generator).is_file(): raise ValueError('Set M1_generator to the validation-selected CVAE-GAN checkpoint')
            if has_bridge:
                m1_components=m._build_and_load_m1_backbone(generator)[:2]
            else:
                m.initialize(wr,'M1',generator)
        if clinical:
            clf=m.build_progression_predictor(m.CHANNELS[base],9,base); clf.load_weights(str(paths[model])); cutoff=0.5 if a.select_thresholds else float(cfg['models'][model]['threshold'])
        # For cross-stage tests, evaluate the same M2 classifier with M1/M2 maps.
        fixed=None
        if clinical and not a.select_thresholds and model in ('M1','M2') and 'M2' in a.models:
            fixed=m.build_progression_predictor(4,9,'M2'); fixed.load_weights(str(cfg['models']['M2']['predictor']))
        scale=m3_scale if model=='M3' and clinical else None
        predrows=[]; metricrows=[]; latentrows=[]
        for s,g in d.groupby('split',sort=True):
            tag=f'{int(s):02d}'; z=np.load(arrays/f'patient_info_{a.mode}_{tag}.npy')
            X=np.load(arrays/'current_data'/a.mode/f'patient_img_{a.mode}_X_{tag}.npy',mmap_mode='r'); Y=np.load(arrays/'future_data'/a.mode/f'patient_img_{a.mode}_Y_{tag}.npy',mmap_mode='r')
            if len(X)!=len(z) or X.shape!=Y.shape: raise ValueError('Inconsistent pair arrays')
            for r in g.itertuples():
                j=int(r.row); zz=z[j:j+1]; x=m.crop(X[j:j+1],zz,7); y=m.crop(Y[j:j+1],zz,8); c,label=m.build_cond_and_target_from_z(zz)
                if m1_components is not None:
                    bridge_components=(m.encoder_stage1,m.decoder_stage1)
                    m.encoder_stage1,m.decoder_stage1=m1_components
                    try: maps=m.maps_for(base,x,c,a.mode,int(r.source_split),int(r.source_row),return_code=True)
                    finally: m.encoder_stage1,m.decoder_stage1=bridge_components
                else:
                    maps=m.maps_for(base,x,c,a.mode,int(r.source_split),int(r.source_row),adapted=adapted,return_code=base in ('M1','M2','M3'))
                rec=dict(case=r.case,model=model,Group=r.Group,interval=r.interval,target=int(label[0]))
                if clinical:
                    inp=m.compose(base,x,maps,scale,y if base=='Oracle' else None); prob=float(clf([inp,c],training=False).numpy().ravel()[0]); predrows.append({**rec,'probability':prob,'threshold':cutoff,'prediction':int(prob>=cutoff)})
                if model in phase_models:
                    future=maps['mean' if base=='M3' else 'future'][0]; yy=y[0]; xx=x[0]
                    values=image_metrics(future,yy,masks)
                    lat={}
                    if has_bridge:
                        mu,_,_=m.encoder_stage1([y,c],training=False); target_code=m.adapter_stage1(mu,training=False)
                        ref=m.decoder_stage1([m._repeat_decoder_code(target_code),c,x],training=False).numpy()[0]
                        diff=(maps['decoder_code'][0]-target_code.numpy()[0])/m.MU_COMMON_STD.numpy()
                        lat={'latent_RMSE':float(np.sqrt(np.mean(diff**2))),'latent_MAE':float(np.mean(abs(diff)))}
                        if model == phase_models[0]:
                            reference_rows.append({**rec,'model':'ObservedReference',**image_metrics(ref,yy,masks)})
                    if fixed is not None: values['fixed_M2_probability']=float(fixed([np.concatenate([x,future[None]],axis=-1),c],training=False).numpy().ravel()[0]); values['fixed_M2_threshold']=float(cfg['models']['M2']['threshold'])
                    if base=='M3':
                        sd=maps['sd'][0]; values['latent_SD']=float(maps['latent_sd'][0]);
                        for i,t in enumerate(('GM','CSF')):
                            values[t+'_SD']=float(sd[...,i].mean(dtype=np.float64)); values[t+'_spatial_SD_error_r']=float(spearmanr(sd[...,i][masks[...,i]],abs(future[...,i]-yy[...,i])[masks[...,i]])[0])
                    metricrows.append({**rec,**values,**lat})
                    if a.maps:
                        dest=out/'maps'/r.case; dest.mkdir(exist_ok=True)
                        payload={'future':future,'delta':future-xx,'absolute_error':abs(future-yy)}
                        if base=='M3': payload['sd']=maps['sd'][0]
                        np.savez_compressed(dest/f'{model}.npz',**payload)
                        if not (dest/'observed.npz').exists(): np.savez_compressed(dest/'observed.npz',baseline=xx,followup=yy,delta=yy-xx)
                print(f'{model} {r.case}',flush=True)
        if predrows:
            table=pd.DataFrame(predrows)
            if a.select_thresholds:
                cutoff, f1=m.get_best_f1_cutoff(table.target,table.probability)
                if not np.isfinite(cutoff): raise ValueError('Validation requires both outcome classes')
                table['threshold']=cutoff;table['prediction']=(table.probability>=cutoff).astype(int);cfg['models'][model]['threshold']=cutoff
            table.to_csv(out/f'predictions_{model}.csv',index=False)
        if metricrows: pd.DataFrame(metricrows).to_csv(out/f'morphometry_{model}.csv',index=False)
    if reference_rows: pd.DataFrame(reference_rows).to_csv(out/'morphometry_ObservedReference.csv',index=False)
    if a.select_thresholds: (out/'checkpoints.json').write_text(json.dumps(cfg,indent=2)+'\n')
    (out/'run_info.json').write_text(json.dumps({'models':a.models,'mode':a.mode,'n_pairs':len(d),'n_participants':int(d.Group.nunique()),'threshold_source':'validation' if a.select_thresholds else 'configuration','grid':[128,96,112],'ICV_normalized':True,'M3_samples':m.M3_SD_SAMPLES if any(x in ('M3','M3FT') for x in a.models) else None,'M3_training_samples':trained_samples},indent=2)+'\n')
    if a.manifest and a.maps:
        import nibabel as nib
        mf=pd.read_csv(a.manifest); path=a.manifest.parent/mf.X.iloc[0]/'vbm_GM.nii'; img=nib.load(str(path if path.is_file() else Path(str(path)+'.gz')))
        aff=img.affine@np.array([[0,1,0,12],[-1,0,0,137],[0,0,1,0],[0,0,0,1]],float)
        np.save(out/'cropped_affine.npy',aff)
    print('Inference and metrics complete:',out)

if __name__=='__main__': main()
