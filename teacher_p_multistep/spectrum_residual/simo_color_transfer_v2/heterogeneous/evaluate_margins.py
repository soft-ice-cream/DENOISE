"""Predeclared heterogeneous simulation, no fitting or use of measurement truth by adapters."""
from fixture import *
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
    X,ps,ix=new_panel(b*12,b*12+12,274301)
    check_ids(ps,read(out3/'mtest/tests.json')['parents'])
    for t in ['devsummary','simstats','gbstats']:check_ids(ps,read(data/t/'parents.json'))
    net,heads=models()
    I=[np.arange(a,b) for a,b in zip(ix,ix[1:])]
    assert len(I)==48
    save(out/'parents.json',ps)
    n=0;log=[];events=[];hashes=[]
    samples=[0,12,24,36];ids=np.concatenate([I[j] for j in samples])
    album=dict(x=X[ids],bounds=np.cumsum([0]+[len(I[j]) for j in samples]),F=mech.acquisition()[9])
    for db in [0,5]:
        for ty in ['W','Mx','X','R']:
            kx=[];ex=[];meta=[]
            for j,p in zip(I,ps):
                k,e,r=expose(X[j],p['stratum'],p['draw'],ty,db)
                kx.append(k);ex.append(e);meta.append(r)
                log.append(dict(id=p['id'],tier=p['stratum'],spec=ty,db=db,**r))
            known,h=estimate_all(net,heads,kx);n+=h
            estimated,h=adapt(net,heads,ex);n+=h
            for a,j,p,z,alt,r,e in zip(range(len(ps)),I,ps,known,estimated,meta,ex):
                z.update(eM=alt['M'],eMU=alt['MU'],eWjoint=joint(*e))
                if ty=='W':
                    for x,y in [('U','BS'),('MU','M'),('Pooled','M')]:assert np.array_equal(z[x],z[y])
                if ty!='R':assert np.array_equal(z['M'],z['Gdiag'])
                assert len(z)==12 and all(T.shape==X[j].shape and np.isfinite(T).all() for T in z.values())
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
                    album['E_'+ty+str(db)+'_'+str(i)]=ex[i][1]
            print(tag,db,ty,n,flush=True)
    if not b:np.savez_compressed(out/'examples.npz',**album)
    assert n==len(X)*2*(4*(9+8)+8)
    verify_net(net)
    tab(out/'exposure.csv',log);tab(out/'hashes.csv',hashes)
    q=assess_all(out,events)
    assert len(q)==48*2*4*12
    write_ok(out,nfe=n,updates=0,teacher=TEACHER,bs=bsh,geometry=274301,seed=274311,
         pilot=sha(out3/'mtest/OK.json'),source=code('orientation.py','heterogeneous/PROTOCOL.md',
          'heterogeneous/fixture.py','heterogeneous/marginal_noise.py','heterogeneous/evaluate_margins.py'))
if __name__=='__main__':run(sys.argv[1])