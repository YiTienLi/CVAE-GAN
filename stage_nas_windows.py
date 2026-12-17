"""Stage a private, authorized MRI subset from a Windows UNC share.
Python standard library only. The staged ZIP must never be committed to Git.
"""
import argparse, csv, json, os, re, shutil, tempfile, zipfile
from pathlib import Path, PureWindowsPath

ROOT=Path(__file__).resolve().parent
META=('pairs.csv','case_index.csv','private_provenance.csv','archived_reference_PRIVATE.csv','selection.json','DATA_NOTICE.txt')
TISSUES=('GM','WM','CSF')

def records(p):
    with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))

def nas_dir(loc,root):
    p=PureWindowsPath(loc)
    if not p.drive.lower().endswith('\\dementia_data') or any(x in ('..','.') for x in p.parts[1:]):raise ValueError('Unexpected original UNC share')
    return root.joinpath(*p.parts[1:])

def unique_t1(folder,override=None):
    if override:
        p=Path(override)
        if not p.is_file() or not p.name.lower().endswith(('.nii','.nii.gz')):raise ValueError('Invalid explicit raw T1 filename')
        return p
    files=sorted(p for p in folder.iterdir() if p.is_file() and p.name.lower().endswith(('.nii','.nii.gz')))
    # SPM rc1<original name> often identifies the exact source acquisition.
    candidates={folder/p.name[3:] for p in files if p.name.startswith('rc1') and (folder/p.name[3:]).is_file()}
    if len(candidates)==1:return next(iter(candidates))
    images=[p for p in files if not re.match(r'^(?:smw|mwc|rc[1-6]|c[1-6]|wc[1-6]|u_|iy_|y_|vbm_|[mw]{1,2}T1|[mw]?(?:GM|WM|CSF)\.)',p.name,re.I)]
    likely=[p for p in images if any(x in p.name.lower() for x in ('t1','mprage','mp-rage'))]
    if len(likely)==1:return likely[0]
    if len(images)==1:return images[0]
    raise ValueError('Raw T1 not unique. Specify it using --raw-map; see NAS_preflight_PRIVATE.csv.')

def nii_file(folder,stem):
    found=[folder/(stem+ext) for ext in ('.nii','.nii.gz') if (folder/(stem+ext)).is_file()]
    if len(found)!=1:raise ValueError('Expected exactly one file for '+stem)
    return found[0]

def suffix(path):return '.nii.gz' if path.name.lower().endswith('.nii.gz') else '.nii'

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--selection',type=Path,required=True);p.add_argument('--nas-root',type=Path,default=Path(r'\\TIRC_NAS\Dementia_data'));p.add_argument('--output',type=Path,required=True,help='Private ZIP path outside the repository');p.add_argument('--raw-map',type=Path,help='Private CSV with visit,T1_path to resolve ambiguous scans');p.add_argument('--confirm-local-authorized-use',action='store_true',required=True);a=p.parse_args()
    sel=a.selection.resolve(); out=a.output.resolve()
    if out.suffix.lower()!='.zip' or ROOT in out.parents or out.exists():p.error('Provide a new .zip path outside the Git working tree')
    if not a.nas_root.is_dir():raise FileNotFoundError('NAS share inaccessible. Connect via File Explorer first; verify --nas-root.')
    data=records(sel/'nas_plan_PRIVATE.csv'); manifest=records(sel/'pairs.csv')
    if len(data)!=len({r['visit'] for r in data}) or set(r['visit'] for r in data)!={r[s] for r in manifest for s in ('X','Y')}:raise ValueError('NAS plan differs from manifest')
    overrides={r['visit']:r['T1_path'] for r in records(a.raw_map)} if a.raw_map else {}
    plans=[];issues=[]
    for r in data:
        v=r['visit'];folder=nas_dir(r['source_folder'],a.nas_root)
        if not re.fullmatch(r'visits/sub-[0-9]+_(baseline|followup)',v):raise ValueError('Invalid visit path')
        try:
            raw=unique_t1(folder,overrides.get(v));maps={t:nii_file(folder,'smwm'+t) for t in TISSUES};plans.append((v,raw,maps))
        except Exception as exc:
            candidates=' | '.join(x.name for x in folder.iterdir() if x.is_file() and x.name.lower().endswith(('.nii','.nii.gz'))) if folder.is_dir() else ''
            issues.append(dict(visit=v,source_folder=str(folder),error=str(exc),candidates=candidates))
    if issues:
        out.parent.mkdir(parents=True,exist_ok=True)
        f=out.parent/'NAS_preflight_PRIVATE.csv'
        with f.open('w',encoding='utf-8-sig',newline='') as h:
            w=csv.DictWriter(h,fieldnames=list(issues[0]));w.writeheader();w.writerows(issues)
        raise SystemExit(f'{len(issues)} visits need resolution. Read {f}; create a visit,T1_path override CSV if required. No MRI package was written.')
    out.parent.mkdir(parents=True,exist_ok=True)
    tmp=out.with_suffix('.partial.zip')
    try:
        with zipfile.ZipFile(tmp,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=3,allowZip64=True) as z:
            for name in META:z.write(sel/name,name)
            for v,t1,maps in plans:
                print('Copying',v,flush=True); z.write(t1,v+'/T1'+suffix(t1))
                for t,f in maps.items():z.write(f,v+'/nas_'+t+suffix(f))
            z.writestr('TRANSFER_NOTICE.txt','Private institutional transfer. Generic filenames only; NIfTI headers/anatomy may still identify subjects. Source provenance retained. Never commit or upload to GitHub.\n')
        with zipfile.ZipFile(tmp) as z:
            if z.testzip():raise ValueError('ZIP integrity failure')
        os.replace(tmp,out)
    finally:
        if tmp.exists():tmp.unlink()
    print(f'Private transfer package written: {out}; {len(plans)} visits, {len(manifest)} pairs.')

if __name__=='__main__':main()
