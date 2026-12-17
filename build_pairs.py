# Author: Yi-Tien Li
# Revised: 2026-12-17
# https://hub.tmu.edu.tw/en/persons/yi-tien-li/
# Copyright (c) 2026. All rights reserved. See RIGHTS.md for applicable rights and terms.

"""Construct longitudinal pairs on the server from visit-level metadata.
Use a specified pair plan or enumerate eligible pairs.
"""
import argparse, json
from pathlib import Path
from itertools import combinations
import numpy as np
import pandas as pd

FIELDS = ['AGE_X','AGE_Y','GENDER','APOE','CDR_X','CDR_Y','ICV_X','ICV_Y','RACE']
KEYS = ['case','Partition','Split_Index','Group','X','Y']
VISIT_FIELDS = ['visit','Group','Partition','AGE','GENDER','APOE','CDR','ICV','RACE']


def validate_visits(v):
    if v.empty or v[VISIT_FIELDS].isna().any().any() or v.visit.duplicated().any(): raise ValueError('Missing or duplicate visit metadata')
    if not v.visit.str.fullmatch(r'visits/[A-Za-z0-9_-]+').all():raise ValueError('Use generic relative visit paths')
    if not v.Partition.isin(['Training','Validating','Testing']).all() or v.groupby('Group').Partition.nunique().max()!=1:raise ValueError('Partition leakage')
    if not np.isfinite(v[['AGE','GENDER','APOE','CDR','ICV','RACE']].to_numpy(float)).all() or (v.ICV<=0).any():raise ValueError('Invalid clinical metadata')
    if not v.GENDER.isin([0,1]).all() or not v.APOE.isin([0,1,2]).all() or not v.RACE.isin([1,2,3]).all():raise ValueError('Invalid categorical coding')
    if not v.CDR.isin(np.arange(0,18.5,.5)).all():raise ValueError('Expected CDR-SB values')
    for k in ('GENDER','APOE','RACE'):
        if v.groupby('Group')[k].nunique().max()!=1:raise ValueError('Inconsistent participant variable: '+k)


def pair_record(x,y,case,partition,split):
    return dict(case=case,Partition=partition,Split_Index=int(split),Group=x.Group,X=x.visit,Y=y.visit,AGE_X=float(x.AGE),AGE_Y=float(y.AGE),GENDER=int(x.GENDER),APOE=int(x.APOE),CDR_X=float(x.CDR),CDR_Y=float(y.CDR),ICV_X=float(x.ICV),ICV_Y=float(y.ICV),RACE=int(x.RACE))


def rebuild(v,plan):
    validate_visits(v);q=v.set_index('visit',drop=False);result=[]
    if plan[KEYS].isna().any().any() or plan.case.duplicated().any() or plan.duplicated(['X','Y']).any():raise ValueError('Invalid pair plan')
    for r in plan.itertuples(index=False):
        x,y=q.loc[r.X],q.loc[r.Y]
        if x.Group!=r.Group or y.Group!=r.Group or x.Partition!=r.Partition or y.Partition!=r.Partition or x.AGE>=y.AGE or not 0<=x.CDR<4.5:raise ValueError('Pair plan conflicts with visit data')
        result.append(pair_record(x,y,r.case,r.Partition,r.Split_Index))
    return pd.DataFrame(result,columns=KEYS+FIELDS)


def eligible(x,y,c):
    if not y.AGE>x.AGE: return 'interval'
    if not 0<=x.CDR<4.5 or not 0<=y.CDR<=18: return 'CDR'
    return 'included'


def enumerate_pairs(v,c):
    validate_visits(v)
    result=[];audit=[]
    for group,q in v.groupby('Group',sort=True):
        for x,y in combinations(q.sort_values(['AGE','visit']).itertuples(index=False),2):
            reason=eligible(x,y,c);audit.append(dict(Group=group,X=x.visit,Y=y.visit,status=reason))
            if reason=='included':result.append(pair_record(x,y,f'case-{len(result)+1:07d}',x.Partition,0))
    if not result:raise ValueError('No eligible pairs')
    d=pd.DataFrame(result,columns=KEYS+FIELDS); rng=np.random.default_rng(int(c['seed'])); blocks=[]
    for partition,q in d.groupby('Partition',sort=False):
        n=int(c['splits'][partition]);
        if n<1 or n>20 or len(q)<n:raise ValueError('Invalid split count for '+partition)
        q=q.iloc[rng.permutation(len(q))].copy()
        for i,indices in enumerate(np.array_split(np.arange(len(q)),n)):
            block=q.iloc[indices].copy();block['Split_Index']=i;blocks.append(block)
    return pd.concat(blocks,ignore_index=True),pd.DataFrame(audit)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('visits',type=Path);p.add_argument('out',type=Path);g=p.add_mutually_exclusive_group(required=True);g.add_argument('--plan',type=Path);g.add_argument('--rules',type=Path);p.add_argument('--icv-column',default='ICV');a=p.parse_args()
    v=pd.read_csv(a.visits,dtype={'Group':str,'visit':str});v['ICV']=v[a.icv_column]
    if a.plan:d=rebuild(v,pd.read_csv(a.plan,dtype={'Group':str}));audit=None
    else:d,audit=enumerate_pairs(v,json.loads(a.rules.read_text()))
    a.out.parent.mkdir(parents=True,exist_ok=True)
    if a.out.exists():raise FileExistsError(a.out)
    d.to_csv(a.out,index=False)
    if audit is not None:audit.to_csv(a.out.with_name('pair_eligibility.csv'),index=False)
    print(f'Created {len(d)} pairs for {d.Group.nunique()} participants; counts: {d.Partition.value_counts().to_dict()}')

if __name__=='__main__':main()
