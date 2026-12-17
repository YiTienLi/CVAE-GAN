# Author: Yi-Tien Li
# Revised: 2026-12-17
# https://hub.tmu.edu.tw/en/persons/yi-tien-li/
# Copyright (c) 2026. All rights reserved. See RIGHTS.md for applicable rights and terms.

"""Create a standardized visit manifest from matched clinical and MRI records."""
import argparse
from pathlib import Path
import pandas as pd
import numpy as np

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('input',type=Path);p.add_argument('output',type=Path);a=p.parse_args()
    m=pd.read_csv(a.input,dtype={'participant':str,'scan_id':str}); required=['participant','scan_id','Partition','AGE','GENDER','APOE','CDR','RACE','T1_path']
    m=m.dropna(subset=required).copy()
    if m.empty or m.scan_id.duplicated().any() or m.groupby('participant').Partition.nunique().max()!=1:raise ValueError('Invalid examination or participant identifiers')
    m=m[m.GENDER.isin([0,1])&m.APOE.isin([0,1,2])&m.RACE.isin([1,2,3])&m.CDR.isin(np.arange(0,18.5,.5))&m.AGE.gt(0)]
    if m.empty:raise ValueError('No eligible examinations')
    m['visit']=['visits/visit-%06d'%(i+1) for i in range(len(m))];m['Group']=['sub-%05d'%(x+1) for x in pd.factorize(m.participant)[0]]
    if 'ICV' not in m:m['ICV']=''
    fields=['visit','Group','Partition','AGE','GENDER','APOE','CDR','ICV','RACE','T1_path'];a.output.parent.mkdir(parents=True,exist_ok=True);m[fields].to_csv(a.output,index=False)
if __name__=='__main__':main()
