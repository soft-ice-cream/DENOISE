"""Check the entire archive with the Python standard library after transport."""
from pathlib import Path
import json,hashlib,os
BASE=Path(__file__).resolve().parent
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def check():
    m=json.loads((BASE/'MANIFEST.json').read_text())
    if 'GITHUB_SHA' in os.environ:assert os.environ['GITHUB_SHA']==m['commit']
    assert not m['updates'] and len(m['blocks'])==20
    for f,k in [('INPUTS.json','inputs'),('PROTOCOL.md','protocol')]:assert sha(BASE/f)==m[k]
    for p,b in m['blocks'].items():
        d=BASE/'artifacts'/p
        assert sha(d/'OK.json')==b['sha256']
        ledger=json.loads((d/'OK.json').read_text())
        for k in ['commit','run','nfe']:assert ledger[k]==b[k]
        assert not ledger['updates']
        for f,v in ledger['code'].items():assert sha(BASE/f)==v,f
        assert {f.relative_to(d).as_posix():sha(f) for f in d.rglob('*') if f.is_file() and f.name!='OK.json'}==ledger['files']
    assert {f.name:sha(f) for f in (BASE/'summary').iterdir()}==m['tables']
    print(m['summary'])
if __name__=='__main__':check()
