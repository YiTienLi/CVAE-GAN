# Author: Yi-Tien Li
# Revised: 2026-12-17
# https://hub.tmu.edu.tw/en/persons/yi-tien-li/
# Copyright (c) 2026. All rights reserved. See RIGHTS.md for applicable rights and terms.

"""Convert matched evaluation exports into standard analysis tables."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
FIELDS=['AGE_X','AGE_Y','GENDER','APOE','CDR_X','CDR_Y','ICV_X','ICV_Y','RACE']
KEYS=['Patient_ID','Split_Index','Row_Index']

def cdr_class(v):
    return np.searchsorted([.5,3.,4.5,9.5,16.],v,side='right')

def convert(keys,summary,extra,clinical,morphometry,out):
    k=pd.read_csv(keys,dtype={'Patient_ID':str}); tables=[pd.read_csv(summary,dtype={'Patient_ID':str})]+[pd.read_csv(x,dtype={'Patient_ID':str}) for x in extra]; tabs=[]
    for d in tables:
        if 'Dataset' in d:d=d[d.Dataset.eq('Testing')].copy()
        if 'Row_Index' not in d:d['Row_Index']=d.groupby('Split_Index',sort=False).cumcount()
        tabs.append(d)
    raw=pd.concat(tabs,ignore_index=True)
    if k.duplicated(KEYS).any() or raw.duplicated(KEYS).any():raise ValueError('Duplicate evaluation keys')
    z=k.merge(raw[KEYS+FIELDS],on=KEYS,how='left',validate='one_to_one',sort=False)
    if z[FIELDS].isna().any().any():raise ValueError('Missing paired metadata')
    z['interval']=z.AGE_Y-z.AGE_X; z['target']=(cdr_class(z.CDR_Y)>cdr_class(z.CDR_X)).astype(int)
    z['Group']=pd.factorize(z.Patient_ID)[0]+1;z['case']=['case-%05d'%(i+1) for i in range(len(z))]
    out.mkdir(parents=True,exist_ok=False);z[['case','Group']+FIELDS+['interval','target']].to_csv(out/'cases.csv',index=False)
    for model,filename in clinical:
        d=pd.read_csv(filename,dtype={'Patient_ID':str})
        if len(d)!=len(z) or not np.array_equal(d.Patient_ID,z.Patient_ID):raise ValueError('Prediction participant/order mismatch: '+model)
        for name,ref,tol in [('FollowUp_Yr',z.interval,1e-4),('Base_Age',z.AGE_X,1e-4),('True_Converter',z.target,0),('Gender',z.GENDER,0),('APOE',z.APOE,0),('Race',z.RACE,0),('Base_CDR_Class',cdr_class(z.CDR_X),0)]:
            if name in d and not np.allclose(d[name],ref,atol=tol,rtol=0):raise ValueError('Prediction metadata mismatch: '+model+' '+name)
        p=d.Pred_Progression_Prob.to_numpy(float);t=d.Validation_Selected_Raw_Cutoff.to_numpy(float)
        if not np.isfinite(p).all() or not ((p>=0)&(p<=1)).all() or len(np.unique(t))!=1 or not 0<=t[0]<=1:raise ValueError('Invalid probabilities or cutoff: '+model)
        q=z[['case','Group','interval','target']].copy();q['model']=model;q['probability']=p;q['threshold']=t;q['prediction']=(p>=t).astype(int);q.to_csv(out/f'predictions_{model}.csv',index=False)
    for model,filename in morphometry:
        d=pd.read_csv(filename,dtype={'Patient_ID':str});d=z[KEYS+['case','Group','interval','target','AGE_X']].merge(d,on=KEYS,how='left',validate='one_to_one',sort=False)
        if not np.allclose(d.FollowUp_Yr,d.interval,atol=1e-4,rtol=0) or not np.allclose(d.Base_Age,d.AGE_X,atol=1e-4,rtol=0) or not np.array_equal(d.True_Converter,d.target):raise ValueError('Morphometry key mismatch: '+model)
        d=d.rename(columns={'Tissue_RMSE':'RMSE','Tissue_MAE':'MAE','Mean_Tissue_PCC':'PCC','Mean_Tissue_PSNR':'PSNR','Mean_SD_Ch0':'GM_SD','Mean_SD_Ch1':'CSF_SD'})
        cols=['case','Group','interval','target','RMSE','MAE','PCC','PSNR']+[t+'_'+m for t in ('GM','CSF') for m in ('RMSE','MAE','PCC','PSNR')]+[c for c in ('GM_SD','CSF_SD') if c in d]
        q=d[cols].copy();q['model']=model;q.to_csv(out/f'morphometry_{model}.csv',index=False)
    print('Matched evaluation:',len(z),'pairs;',z.Group.nunique(),'participants;',z.target.sum(),'events')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--keys',type=Path,required=True);p.add_argument('--summary',type=Path,required=True);p.add_argument('--extra',type=Path,nargs='*',default=[]);p.add_argument('--clinical',nargs=2,action='append',default=[]);p.add_argument('--morphometry',nargs=2,action='append',default=[]);p.add_argument('--out',type=Path,required=True);a=p.parse_args();convert(a.keys,a.summary,a.extra,a.clinical,a.morphometry,a.out)
