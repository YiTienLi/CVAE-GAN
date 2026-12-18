# Author: Yi-Tien Li
# Revised: 2026-12-18
# https://hub.tmu.edu.tw/en/persons/yi-tien-li/
# Copyright (c) 2026. All rights reserved. See RIGHTS.md for applicable rights and terms.

"""Export aggregate statistical CSV tables to an Excel workbook."""
import argparse
from pathlib import Path
import pandas as pd

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('directory',type=Path);p.add_argument('output',type=Path);a=p.parse_args()
    tables=sorted(a.directory.glob('*.csv'))
    if not tables: raise ValueError('No aggregate CSV tables')
    with pd.ExcelWriter(a.output,engine='openpyxl') as writer:
        names=[]
        for i,f in enumerate(tables,1):
            name=('%02d_'%i+f.stem)[:31]
            try: frame=pd.read_csv(f)
            except pd.errors.EmptyDataError: continue
            frame.to_excel(writer,sheet_name=name,index=False);names.append((name,f.name))
        pd.DataFrame(names,columns=['Worksheet','Source']).to_excel(writer,sheet_name='Contents',index=False)
if __name__=='__main__':main()
