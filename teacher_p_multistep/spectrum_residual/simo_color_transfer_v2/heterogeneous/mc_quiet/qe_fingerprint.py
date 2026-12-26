"""Qualify a worker against saved outputs, not a benchmark score. No references, EMA fit or blind decisions."""
from qe_data import *
import platform

def main(part):
    check('qecontrol');verify()
    uidcase=preparation(part)[0]
    pn,uid,site,x,F,modal,ck=uidcase
    r=old.concat(historical(pn,uid),'inputs').set_index(['group','drive','hit'])
    assert r.index.is_unique
    net,heads=models(pn=='Q');modelcheck(net,heads)
    info=dict(part=part,uid=uid,machine=platform.machine(),isa=torch.backends.cpu.get_cpu_capability(),
        cpu=next(k.split(':',1)[1].strip() for k in Path('/proc/cpuinfo').read_text().splitlines() if k.startswith('model name')),
        head=os.environ['GITHUB_SHA'],run=os.environ['GITHUB_RUN_ID'],teacher=ps.teacher,updates=0,isa_settings={n:os.environ.get(n) for n in ['ATEN_CPU_CAPABILITY','ONEDNN_MAX_CPU_ISA','MKL_ENABLE_INSTRUCTIONS']},checks=[],nfe=0)
    sub=2 if pn=='F' else 8
    for w in (['R','W'] if pn=='Q' else ['R','Mx']):
        jobs,rows=shots(pn,uid,site,x,'O',5,w)
        key=ps.old.key(pn,uid,'O',5,w)
        for i in range(0,len(jobs),sub):
            batch=jobs[i:i+sub]
            v,n=infer(net,heads,batch)
            y,m=mm.infer(net,lambda y,c,s,d:c,heads,batch,white=w=='W')
            info['nfe']+=n+m
            assert n==m
            for j,row in enumerate(rows[i:i+sub]):
                oldrow=r.loc[key,row['drive'],row['hit']]
                assert oldrow['observation']==ps.digest(batch[j][0]) and oldrow['CSD']==ps.digest(batch[j][1])
                for k in v:
                    gap=np.max(abs(v[k][j]-y[k][j]))
                    assert gap==0,(k,gap)
                    digest=ps.digest(ps.tx(v[k][j],ps.grid(pn)))
                    info['checks'].append(dict(signal=w,method=k,drive=row['drive'],hit=row['hit'],legacy_max_abs=gap,
                        historical=oldrow[k],observed=digest,equal=bool(digest==oldrow[k])))
    modelcheck(net,heads)
    info['mismatches']=sum(not item['equal'] for item in info['checks'])
    info['qualified']=info['mismatches']==0
    out=Path(os.environ['RUNNER_TEMP'])/'fingerprint.json'
    dump(out,info)
    print('Fingerprint',part,uid,info['cpu'],info['isa'],info['mismatches'],'out of',len(info['checks']),
          'legacy_max_abs',max(item['legacy_max_abs'] for item in info['checks']),flush=True)
    if not info['qualified']:
        print('Not the historical numerical fingerprint. Stopping before panel execution.',flush=True)
        sys.exit(3)
if __name__=='__main__':main(sys.argv[1])
