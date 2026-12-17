"""Run MRI preprocessing on the Windows PC, then export only VBM and visit metadata.
The private source manifest and raw T1 remain on the PC. No Git or ML stack needed.
"""
import argparse, csv, gzip, json, math, shutil, subprocess, tempfile, time, zipfile, hashlib, re, os
from pathlib import Path
from stage_nas_windows import records, nas_dir, unique_t1, nii_file

ROOT = Path(__file__).resolve().parent
TISSUES = ('GM', 'WM', 'CSF')
FIELDS = ('visit', 'Group', 'Partition', 'AGE', 'GENDER', 'APOE', 'CDR', 'ICV', 'RACE')


def write_csv(path, rows, fields=None):
    if not rows and not fields: raise ValueError('Empty table: '+str(path))
    with path.open('w', newline='', encoding='utf-8') as f:
        w=csv.DictWriter(f, fieldnames=fields or list(rows[0])); w.writeheader(); w.writerows(rows)


def outside(path):
    p=Path(path).resolve()
    if p==ROOT or ROOT in p.parents: raise ValueError('Private files must be outside the repository')
    return p


def selected_visits(selection, nas_root, raw_map=None):
    pairs=records(selection/'pairs.csv'); plans={r['visit']:r for r in records(selection/'nas_plan_PRIVATE.csv')}
    overrides={r['visit']:r['T1_path'] for r in records(raw_map)} if raw_map else {}
    visits={}; pair_plan=[]
    for r in pairs:
        pair_plan.append({k:r[k] for k in ('case','Partition','Split_Index','Group','X','Y')})
        for side in ('X','Y'):
            key=r[side]; v=dict(visit=key, Group=r['Group'], Partition=r['Partition'], AGE=r['AGE_'+side], GENDER=r['GENDER'], APOE=r['APOE'], CDR=r['CDR_'+side], ICV=r['ICV_'+side], RACE=r['RACE'])
            if key in visits and visits[key]!=v: raise ValueError('Inconsistent repeated visit metadata')
            visits[key]=v
    if set(plans)!=set(visits): raise ValueError('NAS and visit manifests differ')
    rows=[]; errors=[]
    for key,v in visits.items():
        folder=nas_dir(plans[key]['source_folder'], nas_root)
        try:
            raw=unique_t1(folder,overrides.get(key)); maps={t:nii_file(folder,'smwm'+t) for t in TISSUES}
            rows.append(dict(**v,T1_path=str(raw),**{'reference_'+t:str(f) for t,f in maps.items()}))
        except Exception as e:
            candidates=' | '.join(p.name for p in folder.iterdir() if p.is_file() and p.name.lower().endswith(('.nii','.nii.gz'))) if folder.is_dir() else ''
            errors.append(dict(visit=key,source_folder=str(folder),error=str(e),candidates=candidates))
    return rows,pair_plan,errors


def validate_visits(rows):
    keys=set(); groups={}
    for r in rows:
        if not re.fullmatch(r'visits/[A-Za-z0-9_-]+',r['visit']) or r['visit'] in keys: raise ValueError('Invalid or duplicate generic visit identifier')
        keys.add(r['visit'])
        if r['Partition'] not in ('Training','Validating','Testing') or groups.setdefault(r['Group'],r['Partition'])!=r['Partition']: raise ValueError('Invalid participant partition')
        if not r['Group']: raise ValueError('Missing Group')
        for c in ('AGE','GENDER','APOE','CDR','RACE'):
            if not math.isfinite(float(r[c])): raise ValueError('Nonfinite '+c)
        if r.get('ICV') and (not math.isfinite(float(r['ICV'])) or float(r['ICV'])<=0): raise ValueError('Invalid recorded ICV')
        if r.get('reference_GM') and not r.get('ICV'):raise ValueError('Archived reference maps require recorded ICV')
        if not Path(r['T1_path']).is_file(): raise FileNotFoundError(r['T1_path'])
        if not str(r['T1_path']).lower().endswith(('.nii','.nii.gz')): raise ValueError('Input must be T1 NIfTI')
        if any(r.get('reference_'+t) for t in TISSUES) and not all(Path(r.get('reference_'+t,'')).is_file() for t in TISSUES): raise ValueError('Supply all or none of the three reference maps')
    if not rows: raise ValueError('No visits')


def copy_nii(src,dst):
    src=Path(src)
    if src.name.lower().endswith('.gz'):
        with gzip.open(src,'rb') as f,dst.open('wb') as g: shutil.copyfileobj(f,g)
    else: shutil.copyfile(src,dst)


def quote(s): return "'"+str(s).replace("'","''")+"'"

def hash_file(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()


def process(rows,work,matlab,spm,fs,template):
    output=[]; timing=[]
    for r in rows:
        v=work/r['visit'];v.mkdir(parents=True,exist_ok=False);copy_nii(r['T1_path'],v/'T1.nii')
        start=time.monotonic()
        cmd='; '.join([f'addpath({quote(ROOT)})',f'addpath({quote(spm)})',f'addpath({quote(fs)})',f'Preprocess_nii({quote(v/"T1.nii")},{quote(template)})'])
        with (v/'preprocessing.log').open('w',encoding='utf-8') as log: subprocess.run([str(matlab),'-batch',cmd],stdout=log,stderr=subprocess.STDOUT,check=True)
        vol=records(v/'volumes.csv')
        if len(vol)!=1 or any(not math.isfinite(float(vol[0][c])) or float(vol[0][c])<=0 for c in (*TISSUES,'ICV')):raise ValueError('Invalid volumes.csv: '+r['visit'])
        if not math.isclose(sum(float(vol[0][t]) for t in TISSUES),float(vol[0]['ICV']),rel_tol=1e-6):raise ValueError('ICV does not equal tissue volumes')
        for t in TISSUES:
            if not (v/f'vbm_{t}.nii').is_file() or not (v/f'smwm{t}.nii').is_file():raise FileNotFoundError('Missing MATLAB outputs: '+r['visit'])
            if r.get('reference_'+t):copy_nii(r['reference_'+t],v/f'nas_{t}.nii')
        output.append({**{k:r[k] for k in FIELDS},'ICV':r.get('ICV') or vol[0]['ICV'],'ICV_reprocessed':vol[0]['ICV'],'has_reference':int(bool(r.get('reference_GM')))})
        timing.append(dict(visit=r['visit'],seconds=round(time.monotonic()-start,2)))
        print('Preprocessed',r['visit'],flush=True)
    write_csv(work/'visit_info.csv',output);write_csv(work/'preprocess_timing.csv',timing)
    (work/'preprocess_metadata.json').write_text(json.dumps(dict(template_sha256=hash_file(template),spm_version_source='SPM installation supplied by operator; MATLAB/SPM versions in environment.txt',output_convention='vbm_* unscaled; smwm* divided by ICV/1494388.967',num_visits=len(rows)),indent=2)+'\n',encoding='utf-8')


def export(work,out,selection=None):
    out=outside(out)
    if out.exists():raise FileExistsError(out)
    rows=records(work/'visit_info.csv');out.parent.mkdir(parents=True,exist_ok=True)
    partial=out.with_suffix('.partial.zip')
    try:
        with zipfile.ZipFile(partial,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=3,allowZip64=True) as z:
            for n in ('visit_info.csv','preprocess_timing.csv','preprocess_metadata.json','environment.txt','pair_plan.csv'):
                if (work/n).is_file():z.write(work/n,n)
            if selection:
                for n in ('case_index.csv','archived_reference_PRIVATE.csv','selection.json','DATA_NOTICE.txt'):
                    if (selection/n).is_file():z.write(selection/n,n)
            for r in rows:
                v=r['visit']; folder=work/v
                for n in ['volumes.csv']+[f'vbm_{t}.nii' for t in TISSUES]+([f'nas_{t}.nii' for t in TISSUES] if int(r['has_reference']) else []):z.write(folder/n,v+'/'+n)
            z.writestr('TRANSFER_NOTICE.txt','Authorized institutional transfer only. Exact clinical values and VBM remain controlled data. Raw T1, NAS paths, mapping and native-space intermediates remain on the Windows PC. Do not upload to GitHub.\n')
        with zipfile.ZipFile(partial) as z:
            if z.testzip() is not None:raise ValueError('ZIP integrity error')
        partial.replace(out)
    finally:
        if partial.exists():partial.unlink()
    print('Private VBM transfer:',out)


def find_matlab(value):
    if value!='auto': return value
    found=shutil.which('matlab')
    if found: return found
    if os.name=='nt':
        import winreg
        for key in (r'SOFTWARE\MathWorks\MATLAB\R2020a',r'SOFTWARE\WOW6432Node\MathWorks\MATLAB\R2020a'):
            try:
                with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,key) as k:
                    p=Path(winreg.QueryValueEx(k,'MATLABROOT')[0])/'bin'/'matlab.exe'
                    if p.is_file():return str(p)
            except OSError:pass
        for drive in ('C:','D:','E:'):
            for parent in ('/Program Files/MATLAB','/MATLAB','/work/MATLAB'):
                p=Path(drive+parent)/'R2020a'/'bin'/'matlab.exe'
                if p.is_file():return str(p)
    raise FileNotFoundError('Set matlab to the full path of R2020a/bin/matlab.exe')


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('config',type=Path);p.add_argument('--stage',choices=['preflight','pilot','preprocess','export','all'],default='all');p.add_argument('--confirm-local-authorized-use',action='store_true',required=True);a=p.parse_args()
    cfg=json.loads(a.config.read_text(encoding='utf-8-sig'));work=outside(cfg['work']);sel=outside(cfg['selection']) if cfg.get('selection') else None
    if a.stage=='export':export(work,cfg['transfer_zip'],sel);return
    if bool(sel)==bool(cfg.get('visits_csv')):p.error('Set exactly one of selection or visits_csv')
    if sel:
        rows,pair_plan,errors=selected_visits(sel,Path(cfg['nas_root']),Path(cfg['raw_map']) if cfg.get('raw_map') else None)
    else: rows=records(outside(cfg['visits_csv']));pair_plan=records(outside(cfg['pair_plan'])) if cfg.get('pair_plan') else [];errors=[]
    if errors:
        work.parent.mkdir(parents=True,exist_ok=True);write_csv(work.parent/'NAS_preflight_PRIVATE.csv',errors);raise SystemExit('Resolve NAS_preflight_PRIVATE.csv before preprocessing')
    validate_visits(rows)
    spm=Path(cfg['spm']).resolve();fs=Path(cfg['freesurfer_matlab']).resolve();template=Path(cfg['template']).resolve();matlab=find_matlab(cfg['matlab'])
    for f in (spm/'spm.m',spm/'tpm'/'TPM.nii',spm/'toolbox'/'DARTEL'/'spm_dartel_warp.m',fs/'MRIread.m',fs/'MRIwrite.m',template):
        if not f.is_file():raise FileNotFoundError(f)
    if not Path(matlab).is_file() and not shutil.which(matlab):raise FileNotFoundError(matlab)
    print(f'Preflight OK: {len(rows)} visits; {len(pair_plan)} archived pair keys',flush=True)
    if a.stage=='preflight':
        work.parent.mkdir(parents=True,exist_ok=True)
        cmd='; '.join([f'addpath({quote(ROOT)})',f'addpath({quote(spm)})',f'addpath({quote(fs)})',"disp(version); disp(spm('Ver')); disp(which('MRIread')); disp(which('MRIwrite')); disp(which('Preprocess_nii')); assert(exist('spm_dartel_warp','file')>0 || exist(fullfile(spm('Dir'),'toolbox','DARTEL','spm_dartel_warp.m'),'file')>0); [f,p]=matlab.codetools.requiredFilesAndProducts(which('Preprocess_nii')); disp(f'); disp({p.Name});",f"disp(spm_vol({quote(template)}))"])
        with (work.parent/'MATLAB_preflight.log').open('w',encoding='utf-8') as log:subprocess.run([str(matlab),'-batch',cmd],stdout=log,stderr=subprocess.STDOUT,check=True)
        return
    if a.stage=='pilot':
        work=work.with_name(work.name+'_pilot');work.mkdir(parents=True,exist_ok=False)
        process(rows[:1],work,matlab,spm,fs,template);return
    work.mkdir(parents=True,exist_ok=False)
    write_csv(work/'source_manifest_PRIVATE.csv',rows)
    if pair_plan:write_csv(work/'pair_plan.csv',pair_plan)
    cmd=f'addpath({quote(spm)}); disp(version); disp(spm(\'Ver\')); ver'
    with (work/'environment.txt').open('w',encoding='utf-8') as log:subprocess.run([str(matlab),'-batch',cmd],stdout=log,stderr=subprocess.STDOUT,check=True)
    process(rows,work,matlab,spm,fs,template)
    if a.stage=='all':export(work,cfg['transfer_zip'],sel)

if __name__=='__main__':main()
