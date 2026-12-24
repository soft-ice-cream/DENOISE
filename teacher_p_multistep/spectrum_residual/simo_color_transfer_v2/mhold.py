"""Publish only grouped scores and hashes. Transient resampled inputs remain inside a single hosted runner."""
import subprocess,sys
from concurrent.futures import ThreadPoolExecutor
from aggregate import *
from measured import summary
from riskstats import choices
from collections import defaultdict

def fold(panel):
    # Primary cross-strike H1 reference, separate directional groups.
    d=defaultdict(list)
    for r in panel:
        if r['spectrum']!='color' or r['db']!='both' or r['ref']!='other':continue
        d[r['method']].append(r)
    return d
def run(name):
    d=data/name
    def worker(q):
        tag=f'M{q:02d}'
        dest=data/tag;dest.mkdir()
        (dest/'source.txt').write_text((d/'source.txt').read_text())
        with (dest/'progress.txt').open('w') as f:
            rc=subprocess.call([sys.executable,'-u','field_eval.py',tag],stdout=f)
        print(q,rc,(dest/'progress.txt').read_text()[-260:],flush=True)
        assert rc==0
        return verify(dest)
    with ThreadPoolExecutor(2) as pool:results=list(pool.map(worker,range(1,7)))
    dots=[];panel=[];risks=[];allbase=[];case=[];inputs={};hashes=[];expos=[]
    for q,v in enumerate(results,1):
        g=data/f'M{q:02d}'; inputs[g.name]=sha(g/'OK.json')
        assert v['updates']==0 and v['source']==results[0]['source']
        rec=rows(g/'trials.csv')
        panel+=rec;risks+=rows(g/'choices.csv');allbase+=rows(g/'unperturbed.csv')
        hashes+=rows(g/'digests.csv');expos+=rows(g/'exposure.csv')
        for t in ('X','Y','Z'):
            r=[u for u in rec if u['group'].startswith('M'+str(q)+t)]
            assert len(r)==6*6*12*2
            for c in summary([dict(w,snr=int(w['snr'])) for w in r]):
                if c['spectrum']=='color' and c['db']=='both':case.append(dict(drive=f'M{q}{t}',**c))
    assert len(panel)==108*6*12*2 and len(allbase)==108
    assert sum(int(r['channels']) for r in allbase)==1134
    ss=summary([dict(r,snr=int(r['snr'])) for r in panel])
    tab(d/'summary.csv',ss);tab(d/'direction.csv',case);tab(d/'risk.csv',choices(risks))
    tab(d/'unperturbed.csv',allbase);tab(d/'exposure.csv',expos)
    comparative=[]
    for ref in ('other','same'):
        for arm in sorted({a['method'] for a in case}):
            def series(m):return [r for r in case if r['ref']==ref and r['method']==m]
            t=series(arm)
            for base in ['raw','U','BS','TBS','Wiener','Wjoint']:
                z=series(base)
                assert len(t)==len(z)==18 and [a['drive'] for a in t]==[a['drive'] for a in z]
                a=np.array([u['joint_f1']-v['joint_f1'] for u,v in zip(t,z)])
                comparative.append(dict(arm=arm,reference=ref,vs=base,n=len(t),win=int((a>0).sum()),tie=int((a==0).sum()),mean=a.mean(),minimum=min(a),maximum=max(a)))
    tab(d/'paired.csv',comparative)
    write_ok(d,source=inputs,code=sha(Path(__file__)),nfe=sum(r['nfe'] for r in results),updates=0,
        forces=108,records=len(panel),streams=list(range(274141,274147)),site='IPPT')
if __name__=='__main__':run(sys.argv[1])
