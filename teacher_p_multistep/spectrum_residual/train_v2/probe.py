"""Diagnose portability of the five early exits, without estimating a prevalence or changing a rule."""
def run_probe(kernel):
    import numpy as np
    import modal as m
    import hashlib
    from threadpoolctl import threadpool_info
    case=[('COMB','fix',0,25),('PINK','fix',1,11),('HF','10',0,45),('HF','5',0,55),('M','fix',0,59)]
    ps=m.check()
    X=np.load(m.src/'waves_D_0.npz')['clean']
    out=[]
    for n,l,r,i in case:
        home=m.out/(('ID' if n=='M' else n)+str(r))
        W=np.load(home/(n+'_'+l+'.npz'))['P1'][i]
        p=ps[i]
        orig=[v for v in m.rows(home/'metrics.csv') if v['noise']==n and v['level']==l and v['method']=='P1' and v['id']==p['id']]
        rr=m.one((p,dict(clean=X[i],P1=W),False))[0]['P1']
        for reader in ['R00','R11']:
            v=rr[reader]
            old=next(row for row in orig if row['reader']==reader)
            assert abs(float(old['mse'])-v['mse'])<1e-10 and abs(float(old['frf'])-v['frf'])<1e-10
            out.append(dict(noise=n,level=l,rep=r,id=p['id'],index=i,sha256=hashlib.sha256(W.tobytes()).hexdigest(),
                 requested=kernel,reader=reader,hits=v['hits'],extras=v['extras'],matched=v['matched'],f1=v['f1'],
                 old_hits=int(old['hits']),old_extras=int(old['extras']),old_f1=float(old['f1'])))
    info=[{k:a.get(k,'') for k in ['prefix','architecture','version','num_threads']} for a in threadpool_info() if a['user_api']=='blas']
    print(json.dumps(dict(rows=out,blas=info),default=lambda x:x.item()))
if __name__=='__main__':
    import os,sys,json,subprocess
    if len(sys.argv)>1:run_probe(sys.argv[1])
    else:
        from pathlib import Path
        import csv
        dst=Path(__file__).resolve().parent/'artifacts'/'summary'
        result=[];backends={}
        for kernel in ['auto','Haswell','Sandybridge']:
            env=os.environ.copy()
            if kernel=='auto':env.pop('OPENBLAS_CORETYPE',None)
            else:env['OPENBLAS_CORETYPE']=kernel
            r=json.loads(subprocess.check_output([sys.executable,__file__,kernel],env=env,text=True).strip().splitlines()[-1])
            backends[kernel]=r['blas']
            result.extend(r['rows'])
        assert len(set(r['sha256'] for r in result))==5
        with (dst/'reader_probe.csv').open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(result[0]))
            w.writeheader();w.writerows(result)
        (dst/'blas.json').write_text(json.dumps(backends,indent=2))
