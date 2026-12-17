"""Generate case-level prediction tables and figures."""
import argparse
from pathlib import Path
from run_example import report
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('results',type=Path);p.add_argument('out',type=Path);p.add_argument('--bootstrap',type=int,default=5000);a=p.parse_args();report(a.results,a.out,a.bootstrap)
