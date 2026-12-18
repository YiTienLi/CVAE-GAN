# Author: Yi-Tien Li
# Revised: 2026-12-18
# https://hub.tmu.edu.tw/en/persons/yi-tien-li/
# Copyright (c) 2026. All rights reserved. See RIGHTS.md for applicable rights and terms.

"""Run the portable research training implementation on authorized development arrays in a NEW run root.
Training and validation use participant-disjoint development partitions.
"""
import argparse,json,os,subprocess,sys
from pathlib import Path
from prepare_templates import convert
from sampling import DEFAULT_SAMPLES, check_samples, route
ROOT=Path(__file__).resolve().parent

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--source-arrays',type=Path,required=True);p.add_argument('--run-root',type=Path,required=True);p.add_argument('--assets',type=Path,help='Directory containing authorized brain_age.npy (use with --use-brain-age)');p.add_argument('--use-brain-age',action='store_true');p.add_argument('--brain-age-weights',type=Path,help='Enables brain-age consistency and specifies the authorized NPY file');p.add_argument('--samples',type=int,default=DEFAULT_SAMPLES);p.add_argument('--templates',type=Path,default=ROOT/'templates');p.add_argument('--stage',choices=['cvae','bridge','progression'],required=True);p.add_argument('--generator-split',type=int);p.add_argument('--generator-epoch',type=int);p.add_argument('--epochs',type=int,default=5);p.add_argument('--confirm-local-authorized-use',action='store_true',required=True);a=p.parse_args(); src=a.source_arrays.resolve(); dst=a.run_root.resolve()
    if src==dst or dst==ROOT or ROOT in dst.parents: p.error('Use a new private run root outside source and Git directories')
    os.umask(0o077); os.environ.setdefault('TF_USE_LEGACY_KERAS','1');os.environ.setdefault('TF_FORCE_GPU_ALLOW_GROWTH','true');os.environ['CVAE_ROOT']=str(dst)
    def run(name,*args):subprocess.run([sys.executable,str(ROOT/name),*map(str,args)],cwd=ROOT,check=True)
    check_samples(a.samples)
    if a.epochs < 1: p.error('Epochs must be positive')
    ba = a.brain_age_weights.resolve() if a.brain_age_weights else ((a.assets.resolve() if a.assets else src)/'brain_age.npy' if a.use_brain_age else None)
    if a.stage!='cvae' and ba is not None: p.error('Brain-age weights are only used in the CVAE stage')
    if a.stage=='cvae':
        if ba is not None and not ba.is_file(): raise FileNotFoundError(ba)
        dst.mkdir(parents=True,exist_ok=False)
        convert(a.templates,dst)
        for file in [src/'current_data',src/'future_data']+sorted(src.glob('patient_info_*.npy')):
            if not file.exists(): raise FileNotFoundError(file)
            (dst/file.name).symlink_to(file,target_is_directory=file.is_dir())
    if not dst.is_dir(): raise FileNotFoundError(dst)
    tr=sorted(dst.glob('patient_info_training_??.npy'));va=sorted(dst.glob('patient_info_validating_??.npy'))
    if not tr or len(tr)!=len(va) or [int(x.stem[-2:]) for x in tr]!=list(range(len(tr))) or [int(x.stem[-2:]) for x in va]!=list(range(len(va))):raise ValueError('Training and validation splits must be nonempty, consecutive and matched')
    import numpy as np
    ids_train=np.unique(np.concatenate([np.load(x)[:,0] for x in tr])); ids_val=np.unique(np.concatenate([np.load(x)[:,0] for x in va]))
    if len(ids_train)<2 or len(ids_val)<2 or np.intersect1d(ids_train,ids_val).size: raise ValueError('Verify participant IDs in training/validation metadata before training')
    os.environ['N_SPLITS']=str(len(tr))
    if a.stage=='cvae':
        (dst/'cvae_training_settings.json').write_text(json.dumps(dict(brain_age_consistency=ba is not None, epochs=a.epochs),indent=2)+'\n')
        run('cvae.py','--epochs',a.epochs,*(['--brain-age-weights',ba] if ba is not None else []))
    elif a.stage=='bridge':
        if a.generator_split is None or a.generator_epoch is None:p.error('Provide the validation-selected generator split and epoch')
        run('bridge.py',a.generator_split,a.generator_epoch)
    else:
        meta=json.loads((dst/'Output_model_Diff_ShallowUncond_BridgeCalibratedFinal/meta/run_result.json').read_text()); gen=dst/meta['M1_base_generator']; cfg={'tpm':str(dst/'TPM1_3.npy'),'M1_generator':str(gen),'models':{}}
        for model in ('M0','M1','M2','M3','Oracle'):
            out=dst/'classifiers'/model; cmd=[dst,model,'--out',out,'--epochs',a.epochs,'--samples',a.samples]
            if model=='M1':cmd+=['--generator',gen]
            run('progression.py',*cmd); rec={'predictor':str(out/'predictor.h5'),'threshold':float((out/'threshold.txt').read_text())}
            if model=='M3':rec.update(scale=str(out/'scale.npz'),route=route(a.samples),samples=a.samples)
            cfg['models'][model]=rec
        (dst/'checkpoints.json').write_text(json.dumps(cfg,indent=2)+'\n')
    print('Training stage complete:',a.stage)
if __name__=='__main__':main()
