# Author: Yi-Tien Li
# Revised: 2026-12-18
# https://hub.tmu.edu.tw/en/persons/yi-tien-li/
# Copyright (c) 2026. All rights reserved. See RIGHTS.md for applicable rights and terms.

"""Train and evaluate example models on participant-disjoint example partitions."""
import argparse, json, subprocess, sys
from pathlib import Path
import pandas as pd
from build_pairs import rebuild
ROOT=Path(__file__).resolve().parent

def run(name,*args):
    subprocess.run([sys.executable,str(ROOT/name),*map(str,args)],cwd=ROOT,check=True)

def make_manifest(example,out):
    v=pd.read_csv(example/'visits.csv',dtype={'Group':str});plan=pd.read_csv(example/'pair_plan.csv',dtype={'Group':str});pairs=rebuild(v,plan)
    classes=[.5,3,4.5,9.5,16]
    import numpy as np
    pairs['target']=(np.searchsorted(classes,pairs.CDR_Y,side='right')>np.searchsorted(classes,pairs.CDR_X,side='right')).astype(int)
    summary=pairs.groupby('Group').target.max();assignment={}
    for outcome in (0,1):
        groups=sorted(summary[summary==outcome].index)
        if len(groups)<2:raise ValueError('At least two participants per outcome are required')
        for i,group in enumerate(groups):
            assignment[group]='Training' if i%2==0 else 'Validating'
    pairs['Partition']=pairs.Group.map(assignment);pairs['Split_Index']=0
    for part in ('Training','Validating'):
        if pairs.loc[pairs.Partition==part,'target'].nunique()!=2:raise ValueError('Both classes required in each example partition')
    for k in ('X','Y'):pairs[k]=pairs[k].map(lambda p:str((example/p).resolve()))
    pairs.drop(columns='target').to_csv(out/'pairs.csv',index=False)
    pd.DataFrame(list(assignment.items()),columns=['Group','Partition']).to_csv(out/'partitions.csv',index=False)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--example',type=Path,default=ROOT/'example');p.add_argument('--out',type=Path,required=True);p.add_argument('--mode',choices=['prepare','baseline'],default='baseline');p.add_argument('--epochs',type=int,default=1);a=p.parse_args();out=a.out.resolve()
    if out==ROOT or ROOT in out.parents: p.error('Choose an output directory outside the repository')
    out.mkdir(parents=True,exist_ok=False);make_manifest(a.example.resolve(),out);run('prepare.py',out/'pairs.csv',out/'arrays');run('prepare_templates.py','--out',out/'assets')
    if a.mode=='prepare':return
    cfg={'tpm':str(out/'assets'/'TPM1_3.npy'),'models':{}}
    for model in ('M0','Oracle'):
        dest=out/model;run('progression.py',out/'arrays',model,'--out',dest,'--epochs',a.epochs)
        cfg['models'][model]={'predictor':str(dest/'predictor.h5'),'threshold':float((dest/'threshold.txt').read_text())}
    (out/'checkpoints.json').write_text(json.dumps(cfg,indent=2)+'\n')
    run('study_eval.py','--arrays',out/'arrays','--weights-root',out,'--config',out/'checkpoints.json','--index',out/'arrays'/'validating_index.csv','--out',out/'evaluation','--mode','validating','--models','M0','Oracle','--confirm-local-authorized-use')
if __name__=='__main__':main()
