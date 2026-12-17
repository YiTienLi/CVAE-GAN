# Author: Yi-Tien Li
# Revised: 2026-12-17
# https://hub.tmu.edu.tw/en/persons/yi-tien-li/
# Copyright (c) 2026. All rights reserved. See RIGHTS.md for applicable rights and terms.

"""Match each MRI examination to its nearest CDR-SB assessment within three months."""
import argparse
from pathlib import Path
import pandas as pd

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('examinations',type=Path);p.add_argument('assessments',type=Path);p.add_argument('output',type=Path);a=p.parse_args()
    m=pd.read_csv(a.examinations,dtype={'participant':str,'scan_id':str});c=pd.read_csv(a.assessments,dtype={'participant':str});m['scan_date']=pd.to_datetime(m.scan_date);c['assessment_date']=pd.to_datetime(c.assessment_date);c=c.dropna(subset=['assessment_date','CDR']);c=c[c.CDR.isin([x/2 for x in range(37)])]
    if m.scan_id.duplicated().any() or m.groupby('participant').Partition.nunique().max()>1:raise ValueError('Duplicate MRI or participant partition overlap')
    rows=[];groups={}
    for r in m.itertuples(index=False):
        q=c[(c.participant==r.participant)&c.assessment_date.between(r.scan_date-pd.DateOffset(months=3),r.scan_date+pd.DateOffset(months=3))].copy();q['distance']=(q.assessment_date-r.scan_date).abs()
        if q.empty or any(pd.isna(getattr(r,k)) for k in ('AGE','GENDER','APOE','RACE','T1_path','Partition')):continue
        q=q.sort_values(['distance','assessment_date'],kind='mergesort');g=groups.setdefault(r.participant,'sub-%05d'%(len(groups)+1));rows.append(dict(visit='visits/visit-%06d'%(len(rows)+1),Group=g,Partition=r.Partition,AGE=r.AGE,GENDER=r.GENDER,APOE=r.APOE,CDR=q.CDR.iloc[0],ICV=getattr(r,'ICV',''),RACE=r.RACE,T1_path=r.T1_path))
    if not rows:raise ValueError('No matched examinations')
    a.output.parent.mkdir(parents=True,exist_ok=True);pd.DataFrame(rows).to_csv(a.output,index=False)
if __name__=='__main__':main()
