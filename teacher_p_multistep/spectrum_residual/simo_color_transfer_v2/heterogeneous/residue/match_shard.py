"""Submit a historical subpanel only on a runtime that matches its neural fingerprints."""
from pathlib import Path
import os,sys,json,subprocess,csv,gzip,hashlib
tmp=Path(os.environ['RUNNER_TEMP'])
root=Path(__file__).resolve().parent
def archive(i):
    import paired as p
    import numpy as np
    case=p.ip.sf.CASES[i]
    raw=p.ip.take(case)
    np.save(tmp/'forces.npy',p.load_forces(p.ip,case,raw))
    np.save(tmp/'native.npy',np.stack([a[1] for a in raw]).reshape(4,3,3,2048))
def probe(key,mode):
    import numpy as np
    import paired as p
    from joint_drive import prepare
    import torch
    i=int(key[-2:])
    F=np.load(tmp/'forces.npy')
    net,heads=p.models()
    r=[];cost=0
    for b in key[:-2]:
        j='TKQ'.index(b)
        a=p.site/(b+key[-2:])
        x,_,_,ctrl=p.response(F,p.structure(100*j+i,0))
        assert ctrl['clean']==p.rows(a/'physics.csv')[0]['clean']
        with gzip.open(a/'identity.csv.gz','rt') as g:hist=list(csv.DictReader(g))[:8]
        _,records,k=prepare(net,heads,x,17200+1000*j+8*i,277121+200*j,[(0,0)],'sim')
        cost+=k
        ok=all(h[n]==v[n] for h,v in zip(hist,records,strict=True) for n in ['Y','K','innovation','diagonal','raw','Wjoint','MU','M'])
        r.append(dict(block=b,match=ok,mu=records[0]['MU'],expected=hist[0]['MU']))
    cpu=torch.backends.cpu.get_cpu_capability()
    model=next(s.split(':')[-1].strip() for s in Path('/proc/cpuinfo').read_text().splitlines() if 'model name' in s)
    p.verify_net(net)
    log=dict(capability=cpu,model=model,tests=r,nfe=cost,mode=mode)
    print('Fingerprint',model,cpu,mode,[(v['block'],v['match']) for v in r])
    (tmp/(mode+'.json')).write_text(json.dumps(log))
def execute(key,out):
    import numpy as np
    from run_fixed import main
    main('F'+key[-2:],key[:-2],root/'artifacts'/out,(np.load(tmp/'forces.npy'),np.load(tmp/'native.npy')))
def entry(name):
    key=name[1:];index=key[-2:];assert name.startswith('J') and set(key[:-2])<=set('TKQ') and int(index) in range(6)
    d=root/'artifacts'/name
    subprocess.run([sys.executable,__file__,'archive',index],check=True)
    shas={};checks=[];done=set()
    modes={'native':{},'avx2':dict(ATEN_CPU_CAPABILITY='avx2',ONEDNN_MAX_CPU_ISA='AVX2',DNNL_MAX_CPU_ISA='AVX2',MKL_ENABLE_INSTRUCTIONS='AVX2')}
    for path,env in modes.items():
        opts=dict(os.environ,**env)
        todo=''.join(b for b in key[:-2] if b not in done)
        if not todo:break
        subprocess.run([sys.executable,__file__,'probe',todo+index,path],env=opts,check=True)
        val=json.loads((tmp/(path+'.json')).read_text())
        checks.append(val)
        take=''.join(s['block'] for s in val['tests'] if s['match'])
        if take:
            u=d/path;u.mkdir()
            subprocess.run([sys.executable,__file__,'execute',take+index,name+'/'+path],env=opts,check=True)
            shas[path]=hashlib.sha256((u/'OK.json').read_bytes()).hexdigest()
            done.update(take)
    print('Coverage',name,sorted(done),flush=True)
    (d/'OK.json').write_text(json.dumps(dict(blocks=sorted(done),checks=checks,results=shas,
       script=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),indent=1)+'\n')
if __name__=='__main__':
    step=sys.argv[1]
    if step=='archive':archive(int(sys.argv[2]))
    elif step=='probe':probe(*sys.argv[2:])
    elif step=='execute':execute(*sys.argv[2:])
    else:entry(step)
