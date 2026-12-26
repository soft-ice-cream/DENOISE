"""Independent count, identity, F1, deletion and energy audit using the standard library."""
import csv, hashlib, json, gzip, math, os
from collections import Counter
from pathlib import Path

base=Path(__file__).resolve().parent
def read(f):return json.loads(f.read_text())
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def table(d,name):
    with gzip.open(d/(name+'.csv.gz'),'rt') as fp:
        yield from csv.DictReader(fp)
def key(r):return (r['case'],r['holdout'],r['method'],r['reference'])
def flag(s):
    if s in ('True','1','1.0'):return 1
    if s in ('False','0','0.0',''):return 0
    raise ValueError(s)

def inspect(d):
    ledger=read(d/'ledger.json')
    calls=list(table(d,'calls'))
    assert len(calls)==40 and len({r['case'] for r in calls})==40
    for a in calls:
        if a['cal']=='Hot':
            b,=[r for r in calls if r['db']=='30' and r['cal']=='L4' and r['batch']==a['batch'] and r['spectrum']==a['spectrum']]
            assert a['Y']==b['Y'] and a['K_used']!=b['K_used']
    R=Counter()
    P=Counter()
    J=Counter()
    W=Counter()
    for r in table(d,'reference'):
        R[key(r)]+=1
        W[key(r)]+=flag(r['weak'])*flag(r['joint'])
    for p in table(d,'poles'):
        P[key(p)]+=1
        J[key(p)]+=int(p['joint'])
        if p['mac'] and abs(float(p['mac'])-.8)>1e-11:
            assert int(p['joint'])==int(float(p['mac'])>=.8)
    scores=list(table(d,'scores'))
    assert len(scores)==40*32*(2 if ledger['panel']=='Q' else 3)
    singles=0
    for row in scores:
        a,b,c=[int(row[k]) for k in ['R','P','J']]
        assert abs(float(row['f1'])-2*c/(a+b))<1e-11
        if '@' not in row['method'] and row['gate']=='3':
            k=key(row)
            assert (a,b,c,int(row['weak_joint']))==(R[k],P[k],J[k],W[k])
            if row['reference']=='held':singles+=b
    n=0
    for r in table(d,'deletions'):
        n+=int(r['size']=='1')
        for a,b,c in [('omit','full','delta'),('band_omit','band_full','local')]:
            assert abs(float(r[a])-float(r[b])-float(r[c]))<1e-9*(1+abs(float(r[a])))
    assert n==singles
    return ledger,len(scores),n

def main():
    sources=read(base/'sources.json')
    assert sources['commit']=='41c80e3eed11b1ea84ec207c53c7711b4814c11b'
    assert str(sources['run'])=='51946059407' and sources['protocol']==sha(base/'PROTOCOL.md')
    parts=['Q%02d'%i for i in range(12)]+['T0','T1','F0','F1','F2','F3']
    hashes={}
    total=Counter()
    ids=set()
    for part in parts:
        d=base/'artifacts'/part
        m=read(d/'OK.json')
        assert m['part']==part and m['head']==sources['commit'] and m['updates']==0
        assert m['source']==sha(base/'sources.json')
        assert {p.relative_to(d).as_posix():sha(p) for p in d.rglob('*') if p.is_file() and p.name!='OK.json'}==m['files']
        hashes[part]=sha(d/'OK.json')
        for p in d.iterdir():
            if p.is_dir():
                u,n,k=inspect(p)
                assert (u['panel'],u['uid']) not in ids
                ids.add((u['panel'],u['uid']))
                total.update(dict(nfe=u['nfe'],scores=n,singles=k,objects=1))
        print('Checked',part,total,flush=True)
    assert total['objects']==118 and total['nfe']==990720
    manifest=dict(blocks=hashes,source=sha(base/'sources.json'),head=sources['commit'],
                  run=sources['run'],updates=0,totals=total)
    f=base/'MANIFEST.json'
    if f.exists():assert read(f)==manifest
    else:f.write_text(json.dumps(manifest,indent=2,sort_keys=True)+'\n')
if __name__=='__main__':main()
