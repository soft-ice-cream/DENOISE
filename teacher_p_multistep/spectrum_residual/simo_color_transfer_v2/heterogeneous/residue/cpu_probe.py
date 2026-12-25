"""Short replay of the first impact per historical shard. No use of downstream scores."""
import os,sys,hashlib,json,gzip,csv,subprocess
from pathlib import Path
import numpy as np
root=Path(__file__).resolve().parent
tmp=Path(os.environ['RUNNER_TEMP'])
def check(task):
    import paired as p
    from joint_drive import prepare
    import torch
    cpu=torch.backends.cpu.get_cpu_capability()
    model=next(s.split(':')[-1].strip() for s in Path('/proc/cpuinfo').read_text().splitlines() if 'model name' in s)
    print('CPU',model,cpu,task,flush=True)
    net,heads=p.models()
    data=[];pred=[];bill=0
    for i,case in enumerate(p.ip.sf.CASES):
        path=tmp/('force%d.npy'%i)
        if not path.exists():
            reg=p.ip.take(case);F=p.load_forces(p.ip,case,reg)
            np.save(path,F)
        else:F=np.load(path)
        for j,b in enumerate('TKQ'):
            prev=p.site/f'{b}{i:02d}'
            G=p.structure(100*j+i,0)
            x,fd,z,ctrl=p.response(F,G)
            assert ctrl['clean']==p.rows(prev/'physics.csv')[0]['clean']
            with gzip.open(prev/'identity.csv.gz','rt') as fp:old=list(csv.DictReader(fp))[:8]
            jobs,log,n=prepare(net,heads,x,17200+1000*j+8*i,277121+200*j,[(0,0)],'sim')
            bill+=n
            for r,h in zip(log,old,strict=True):
                assert all(r[k]==h[k] for k in ['Y','K','innovation','diagonal','raw','Wjoint'])
            matched=all(r[k]==h[k] for r,h in zip(log,old) for k in ['MU','M'])
            data.append(dict(shard=prev.name,exact=matched,expected=old[0]['MU'],got=log[0]['MU']))
            pred.append(np.stack([v[0,0][a] for v in jobs.values() for a in ('MU','M')]))
    p.verify_net(net)
    print('MATCH',task,','.join(k['shard'] for k in data if k['exact']),flush=True)
    print('KEY',task,data[0]['got'],flush=True)
    np.save(tmp/(task+'.npy'),np.stack(pred))
    (tmp/(task+'.json')).write_text(json.dumps(dict(cpu=cpu,model=model,task=task,data=data,nfe=bill)))
def main(part):
    out=root/'artifacts'/part
    sets={'native':{},'avx2':dict(ATEN_CPU_CAPABILITY='avx2',ONEDNN_MAX_CPU_ISA='AVX2',DNNL_MAX_CPU_ISA='AVX2',MKL_ENABLE_INSTRUCTIONS='AVX2')}
    log=[]
    for k,env in sets.items():
        subprocess.run([sys.executable,__file__,'probe',k],env=dict(os.environ,**env),check=True)
        log.append(json.loads((tmp/(k+'.json')).read_text()))
    a,b=[np.load(tmp/(k+'.npy')) for k in sets]
    delta=np.linalg.norm(a-b,axis=(2,3))/np.linalg.norm(a,axis=(2,3))
    old=[s['shard'] for s in log[0]['data']]
    covered=[s for s in old if any(r['exact'] for t in log for r in t['data'] if r['shard']==s)]
    info=dict(probes=log,covered=covered,maximum_relative=float(delta.max()),nfe=sum(t['nfe'] for t in log),updates=0)
    print('REPLAY',covered,'max difference',delta.max())
    (out/'OK.json').write_text(json.dumps(info,indent=1)+'\n')
if __name__=='__main__':
    if sys.argv[1]=='probe':check(sys.argv[2])
    else:main(sys.argv[1])
