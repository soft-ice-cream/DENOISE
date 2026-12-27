"""Independent checks for fixed-band localization."""
from pathlib import Path
import hashlib,json,os
import pandas as pd
D=Path('results')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(n):return pd.read_csv(D/(n+'.csv.gz' if (D/(n+'.csv.gz')).exists() else n+'.csv'),low_memory=False)
def main(stage):
    roots=read('roots');assert len(roots)==624
    assert roots.groupby('group').size().to_dict()=={'ST_common':382,'ST_exclusive':36,'Ws_repeat':206}
    assert roots.groupby(['spectrum','model']).size().ge(1).all()
    assert roots.band.notna().all() and roots.truth_bin.notna().all()
    for n in ['band_stats','truth_bin_stats','raw_bin_stats','drift_bin_stats','contrast','loo','near_ws']:
        assert (D/(n+'.csv')).exists()
    b=read('band_stats');assert b.bandwidth.dropna().isin([128]).all()
    c=read('contrast');assert c.valid.gt(0).all() and c.valid.max()>=1000
    d=json.loads((D/'decision.json').read_text());assert d['branch'] in ['A','unresolved']
    if stage=='release':
        seal=Path('SEAL.json');assert not seal.exists()
        files={str(p.relative_to(D)):sha(p) for p in D.iterdir() if p.is_file()}
        code={str(p):sha(p) for p in [Path('PLAN.md'),Path('audit.py'),Path('summarize.py'),Path('verify.py'),Path('../../../../../.github/workflows/audit-spectrum-simoc2-fl.yml')]}
        seal.write_text(json.dumps(dict(run=os.environ['GITHUB_RUN_ID'],commit=os.environ['GITHUB_SHA'],teacher=0,forward=0,training=0,h1=0,plscf=0,lsfd=0,files=files,code=code,checks=dict(roots=len(roots),branch=d['branch'])),sort_keys=True,indent=2)+'\n')
    else:
        s=json.loads(Path('SEAL.json').read_text());assert s['checks']['roots']==len(roots)
if __name__=='__main__':
    import sys;main(sys.argv[1])
