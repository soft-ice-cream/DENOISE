"""Predeclared heterogeneous simulation, no fitting or use of measurement truth by adapters."""
from fixture import *
from split_inference import compute,ARMS,gaussian_control
from adapter import verify_net,code,sha,write_ok,save,tab,verify,read,home,data,TEACHER,bsh
from views import new_panel,check_ids
from crio import assess_all,noise_domain
from pathlib import Path
import sys

root3=Path(__file__).resolve().parent
out3=root3/'artifacts'
def run(tag):
    out=out3/tag
    m=verify(out3/'mtest')
    for f,hashval in m['source'].items():assert sha(home.parents[2]/f)==hashval
    b=int(tag[1:])
    X,ps,ix=new_panel(b*8,b*8+8,274901)
    check_ids(ps,read(out3/'mtest/tests.json')['parents'])
    for t in ['devsummary','simstats','gbstats']:check_ids(ps,read(data/t/'parents.json'))
    check_ids(ps,read(out3/'mixstats/parents.json'))
    check_ids(ps,read(out3/'combine/parents.json'))
    check=gaussian_control()
    net,heads=models()
    I=[np.arange(a,b) for a,b in zip(ix,ix[1:])]
    assert len(I)==32
    save(out/'parents.json',ps)
    n=0;log=[];events=[];hashes=[]
    info=rd.setup(*mech.acquisition()[7:9]);bins=np.flatnonzero(info['mask']);F=info['spectrum'][bins]
    diags=[]
    samples=[0,8,16,24];ids=np.concatenate([I[j] for j in samples])
    album=dict(x=X[ids],bounds=np.cumsum([0]+[len(I[j]) for j in samples]),F=mech.acquisition()[9])
    for db in [0,5]:
        for ty in ['W','Mx','X','R']:
            kx=[];ex=[];meta=[]
            for j,p in zip(I,ps):
                k,e,r=expose(X[j],9000+p['stratum'],p['draw'],ty,db,seed=274911)
                kx.append(k);ex.append(e);meta.append(r)
                log.append(dict(id=p['id'],tier=p['stratum'],spec=ty,db=db,**r))
            aux=[[274919,p['stratum'],p['draw'],db] for p in ps]
            # An overall positive impulse scale cancels out of the ratio.
            known,logs,h=compute(net,heads,kx,aux,[(bins,F)]*len(ps))
            n+=h
            for a,j,p,z,r in zip(range(len(ps)),I,ps,known,meta,strict=True):
                if ty=='W':
                    assert np.array_equal(z['M'],z['MU']) and np.array_equal(z['AutoU'],z['Auto'])
                trace=logs[a]
                diags.append(dict(id=p['id'],db=db,spectrum=ty,**trace))
                if not b and a in samples:
                    album['coef_'+ty+str(db)+'_'+str(a)]=np.array([trace['Auto_coef'],trace['AutoU_coef']])
                assert len(z)==len(ARMS) and all(T.shape==X[j].shape and np.isfinite(T).all() for T in z.values())
                assert sha_bytes(z['raw'])==r['observation']
                s=r['sd']
                events.append((p,dict(clean=X[j],rep=db,sd=s,active=noise_domain(np.array([s]))[0],
                         waves={(ty,key):v for key,v in z.items()})))
                hashes.append(dict(id=p['id'],db=db,spectrum=ty,**{k:sha_bytes(v) for k,v in z.items()}))
            if not b:
                for key in known[0]:album[ty+str(db)+'_'+key]=np.vstack([known[i][key] for i in samples])
                # physical cross-spectra, separately per example as channel counts differ
                for i in samples:
                    album['K_'+ty+str(db)+'_'+str(i)]=kx[i][1]

            print(tag,db,ty,n,flush=True)
    if not b:np.savez_compressed(out/'examples.npz',**album)
    assert n==len(X)*8*24
    tab(out/'coefficients.csv',diags);save(out/'gaussian.json',check)
    verify_net(net)
    tab(out/'exposure.csv',log);tab(out/'hashes.csv',hashes)
    q=assess_all(out,events)
    assert len(q)==32*2*4*len(ARMS)
    write_ok(out,nfe=n,updates=0,teacher=TEACHER,bs=bsh,geometry=274901,seed=274911,
         pilot=sha(out3/'mtest/OK.json'),source=code('orientation.py','heterogeneous/PROTOCOL.md',
          'heterogeneous/fixture.py','heterogeneous/marginal_noise.py','heterogeneous/split_inference.py','heterogeneous/SPLIT.md','heterogeneous/split_trials.py'))


def field(tag):
    import truss as ip
    from concurrent.futures import ProcessPoolExecutor
    out=out3/tag
    i=int(tag[1:]);case=ip.sf.CASES[i]
    reg=ip.take(case)
    assert verify(out3/f'J{i:02d}')['case']==case
    check=gaussian_control()
    net,heads=models()
    nfe=0;log=[];obs=[];hits=[];diag=[]
    with ProcessPoolExecutor(max_workers=3) as pool:
        for idx,(p,x,F,bins,other,same) in enumerate(reg):
            tasks=[];actual=[];keys=[];labels=[];a=9100+i
            for db in (0,5):
                for spec in ip.specs:
                    job,_,info=ip.perturb(x,bins,a,idx,spec,db,274921)
                    actual.append(job)
                    keys.append([274929,a,idx,db])
                    label=dict(case=case,impact=p['impact'],drive=p['point'],rep=p['rep'],db=db,spectrum=spec)
                    labels.append(label);log.append(dict(label,**info))
            window=(np.asarray(bins),np.asarray(F).reshape(-1))
            values,logs,n=compute(net,heads,actual,keys,[window]*len(keys),.03);nfe+=n
            for j,(u,w,key) in enumerate(zip(actual,values,labels,strict=True)):
                diag.append(dict(key,**logs[j]))
                if key['spectrum']=='W':
                    assert np.array_equal(w['M'],w['MU']) and np.array_equal(w['Auto'],w['AutoU'])
                tasks.append(pool.submit(ip.score,(key,x,F,bins,other,same,u[0],w)))
            for job in tasks:
                scores,poles=job.result();obs+=scores;hits+=poles
            print(case,idx,nfe,flush=True)
    assert len(obs)==12*8*2*len(ARMS) and nfe==12*8*3*24
    verify_net(net)
    tab(out/'trials.csv',obs);tab(out/'hits.csv',hits);tab(out/'exposure.csv',log)
    tab(out/'coefficients.csv',diag);save(out/'gaussian.json',check)
    write_ok(out,updates=0,nfe=nfe,case=case,teacher=TEACHER,bs=bsh,seed=274921,source=code(
       'orientation.py','heterogeneous/split_inference.py','heterogeneous/split_trials.py','heterogeneous/SPLIT.md',
       'heterogeneous/fixture.py','heterogeneous/structure_files.py','heterogeneous/marginal_noise.py',
       'heterogeneous/truss.py','../../../scripts/ippt_plscf.py','../../../scripts/ippt_audit.py'))
if __name__=='__main__':
    tag=sys.argv[1]
    if tag.startswith('V'):run(tag)
    else:field(tag)
