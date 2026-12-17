"""Create a private visit manifest from the study master list and participant partitions.
Run on Windows before MATLAB. Only approved study records are included.
"""
import argparse, math, secrets
from pathlib import Path
from stage_nas_windows import records, nas_dir, unique_t1, nii_file
from windows_preprocess import write_csv, outside


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--master',type=Path,required=True);p.add_argument('--partitions',type=Path,required=True,help='Private CSV: Patient_ID,Partition (Training/Validating/Testing)');p.add_argument('--nas-root',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--raw-map',type=Path,help='Private CSV: No,T1_path');p.add_argument('--include-reference-maps',action='store_true');p.add_argument('--confirm-local-authorized-use',action='store_true',required=True);a=p.parse_args()
    out=outside(a.output);out.mkdir(parents=True,exist_ok=False);groups={};part={};overrides={r['No']:r['T1_path'] for r in records(a.raw_map)} if a.raw_map else {}
    for r in records(a.partitions):
        pid=r['Patient_ID'];val=r['Partition'];
        if val not in ('Training','Validating','Testing') or (pid in part and part[pid]!=val):raise ValueError('Invalid participant partition')
        part[pid]=val
    rows=[];mapping=[];issues=[];seen=set();excluded=[]
    for r in records(a.master):
        pid=r['PTID'];no=r['No'];
        if pid not in part:continue
        if no in seen:raise ValueError('Duplicate acquisition key')
        seen.add(no)
        try:
            age,sex,apoe,cdr,race=[float(r[k]) for k in ('AGE','GENDER','APOE4','CDRSB','RACE')]
            if not all(math.isfinite(x) for x in (age,sex,apoe,cdr,race)) or age<0 or sex not in (0,1) or apoe not in (0,1,2) or race not in (1,2,3) or not 0<=cdr<=18 or cdr*2!=round(cdr*2):raise ValueError('Invalid/missing age, sex, APOE, CDR-SB or race')
            icv=float(r['ICV']) if r['ICV'] else None
            if icv is not None and (not math.isfinite(icv) or icv<=0):raise ValueError('Invalid recorded ICV')
        except Exception as e:excluded.append(dict(No=no,Patient_ID=pid,reason=str(e)));continue
        try:
            folder=nas_dir(r['loc'],a.nas_root);raw=unique_t1(folder,overrides.get(no));refs={f'reference_{t}':str(nii_file(folder,'smwm'+t)) if a.include_reference_maps else '' for t in ('GM','WM','CSF')}
            group=groups.setdefault(pid,'sub-'+secrets.token_hex(8));visit='visits/visit-'+secrets.token_hex(8);rows.append(dict(visit=visit,Group=group,Partition=part[pid],AGE=age,GENDER=sex,APOE=apoe,CDR=cdr,ICV=icv if icv else '',RACE=race,T1_path=str(raw),**refs));mapping.append(dict(visit=visit,Group=group,source_No=no,source_participant=pid,source_database=r['Data_base'],source_folder=r['loc']))
        except Exception as e:issues.append(dict(No=no,Patient_ID=pid,source_folder=r['loc'],reason=str(e)))
    if excluded:write_csv(out/'excluded_visits_PRIVATE.csv',excluded)
    if issues:write_csv(out/'missing_or_ambiguous_PRIVATE.csv',issues);raise SystemExit('Resolve source files and rerun in a new output directory. No manifest generated.')
    if not rows:raise ValueError('No eligible visits')
    write_csv(out/'visits.csv',rows);write_csv(out/'private_provenance.csv',mapping)
    print(f'Prepared {len(rows)} visits from {len(groups)} participants; {len(excluded)} invalid records listed separately. Keep all files private.')
if __name__=='__main__':main()
