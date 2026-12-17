"""Server-side workflow. Starts with Windows-generated VBM, never calls MATLAB or NAS."""
import argparse,json,os,subprocess,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parent

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('config',type=Path);p.add_argument('--stage',choices=['all','import','arrays','evaluate','report','statistics'],default='all');p.add_argument('--confirm-local-authorized-use',action='store_true',required=True);a=p.parse_args()
    cfg=json.loads(a.config.read_text());work=Path(cfg['work']).resolve()
    if work==ROOT or ROOT in work.parents:p.error('Keep data outside Git')
    os.umask(0o077);os.environ.setdefault('TF_USE_LEGACY_KERAS','1');os.environ.setdefault('TF_FORCE_GPU_ALLOW_GROWTH','true')
    def run(name,*args):subprocess.run([sys.executable,str(ROOT/name),*map(str,args)],cwd=ROOT,check=True)
    if a.stage in ('all','import'):run('server_prepare.py',a.config.resolve(),'--stage','import','--confirm-local-authorized-use')
    if a.stage in ('all','arrays'):run('server_prepare.py',a.config.resolve(),'--stage','arrays','--confirm-local-authorized-use')
    variants=[n for n in ('original','reprocessed') if (work/n).is_dir()]
    curated=(work/'archived_reference_PRIVATE.csv').is_file()
    if a.stage in ('all','evaluate'):
        for n in variants:
            args=['--arrays',work/f'{n}_arrays','--weights-root',cfg['study_root'],'--config',cfg['checkpoints'],'--manifest',work/n/'pairs.csv','--out',work/f'{n}_evaluation','--maps','--confirm-local-authorized-use']
            if (work/'case_index.csv').is_file():args+=['--index',work/'case_index.csv']
            elif (work/f'{n}_arrays'/'testing_index.csv').is_file():args+=['--index',work/f'{n}_arrays'/'testing_index.csv']
            else:raise ValueError('No Testing partition; use train_study.py for development arrays')
            run('study_eval.py',*args)
    if a.stage=='report' or (a.stage=='all' and curated):
        for n in variants:
            dest=work/f'{n}_evaluation';run('example_report.py',dest,work/f'{n}_example_report','--bootstrap',cfg.get('bootstrap',5000));run('study_spatial.py',dest,work/f'{n}_spatial','--examples',100000,'--individual-only')
    if a.stage=='statistics' or (a.stage=='all' and not curated):
        if curated:p.error('Use the full evaluation partition for cohort analysis.')
        for n in variants:
            dest=work/f'{n}_evaluation';B=str(cfg.get('bootstrap',5000))
            run('study_statistics.py',dest,work/f'{n}_statistics','--bootstrap',B);run('study_cross_stage.py',dest,work/f'{n}_cross_stage','--bootstrap',B);run('study_spatial.py',dest,work/f'{n}_group_spatial','--voxel-tests');run('export_tables.py',work/f'{n}_statistics',work/f'{n}_tables.xlsx')
    print('Server stage complete:',a.stage)
if __name__=='__main__':main()
