"""Numerical tests independent of modal outcomes or new confirmation parents."""
from fixture import *
from adapter import code,sha,save,write_ok,home,data
from orientation import infer
from views import new_panel
from adapter import verify_net
import sys
from pathlib import Path

dest=Path(__file__).resolve().parent/'artifacts'

def check_transform():
    rng=np.random.default_rng(274330)
    c=3;n=32
    G=np.exp(rng.normal(size=(c,1+n//2))*.72)
    G/=avg(G)[:,None]
    species={}
    for flag,d,rho in [('white',np.ones_like(G),0),('diagonal',G,0),('delayed',G,.55)]:
        K=spectrum(d,rho)
        e=np.eye((c+1)*n).reshape(-1,c+1,n)
        h=np.array([np.roll(e[:,-1],2*i,axis=-1) for i in range(c)]).transpose(1,0,2)
        J=np.sqrt(1-rho)*e[:,:c]+np.sqrt(rho)*h
        Z=np.fft.irfft(np.fft.rfft(J,axis=-1)*np.sqrt(d),n=n)
        full=np.einsum('rcn,rdm->cndm',Z,Z)
        z0=full[:,0,:,0]
        F=np.fft.rfft(Z,norm='ortho')
        C=np.einsum('rcf,rdf->fcd',F,F.conj())
        v=0
        for t,l,q in views(K):
            S=np.einsum('ab,nbj->naj',t,Z)
            g=np.linalg.norm(np.fft.rfft(S,norm='ortho'),axis=0)**2
            v=max(v,float(abs(q-g).max()))
        direct=np.max(abs(C-K));zero=np.max(abs(z0-zero_lag(K)))
        assert max(direct,zero,v)<1.e-11
        species[flag]=dict(csd=direct,zero=zero,view=v)
    # Quadratic Monte Carlo is a separate control. No structure or model inputs here.
    ds=np.array([unexpected(2,44,i)[0] for i in range(3)])
    V=views(spectrum(ds,.55))
    tot=np.zeros((4,3,N//2+1))
    for i in range(16):
        x=draw(ds,rng.normal(size=(64,4,N)),.55)
        for k,(b,_,q) in enumerate(V):tot[k]+=np.sum(abs(fft(b@x))**2/q,0)
    r=tot/1024
    species['mc']=dict(mean=r.mean(),rms=np.mean((r-1)**2)**.5)
    assert abs(r.mean()-1)<.005 and species['mc']['rms']<.05
    return species

def run(tag):
    d=dest/tag
    ctl=check_transform()
    net,bs=models()
    X,ps,ix=new_panel(0,1,274330)
    ids=[np.arange(i,j) for i,j in zip(ix,ix[1:])]
    n=0;record=[]
    for k,shape in zip('WDL',train.shapes()):
        sd=np.array([.035,.18,.40,.71]);s=np.repeat(sd,np.diff(ix))
        y=X+inv(np.sqrt(shape)*fft(np.random.default_rng(274331).standard_normal(X.shape)))*s[:,None]
        jobs=[(y[I],s[I[0]]**2*spectrum(np.tile(shape,(len(I),1)),0)) for I in ids]
        q,h=estimate_all(net,bs,jobs);n+=h
        ans,h=infer(net,bs,y,s,shape,ids,keep=['U','BS','GU','GB','Wiener','Wjoint']);n+=h
        for arm,prev in [('U','U'),('BS','BS'),('M','GB'),('MU','GU'),('Wiener','Wiener'),('Wjoint','Wjoint')]:
            z=np.vstack([a[arm] for a in q])
            err=np.linalg.norm(z-ans[prev])/np.linalg.norm(ans[prev])
            record.append(dict(spec=k,old=prev,new=arm,relative=err))
            assert err<2.e-5,(k,arm,err)
        if k=='W':
            assert all(np.array_equal(a['U'],a['BS']) and np.array_equal(a['MU'],a['M']) and
                       np.array_equal(a['Pooled'],a['M']) for a in q)
    for ty in ('W','Mx','X','R'):
        z,noise,r=expose(X[ids[-1]],4,77,ty,0,274331)
        q,h=estimate_all(net,bs,[z]);n+=h
        v,h=adapt(net,bs,[noise]);n+=h
        assert np.isfinite(list(q[0].values())).all() and np.isfinite(list(v[0].values())).all()
        a=predict(net,bs,z[0],z[1]);n+=len(a)*8
        assert np.array_equal(a,q[0]['M'])
        quiet=np.random.default_rng(274355).standard_normal((8,len(a),N))*.11
        t=predict(net,bs,z[0],quiet=quiet);n+=len(t)*8
        assert np.isfinite(t).all()
    verify_net(net)
    save(d/'tests.json',dict(analytic=ctl,legacy=record,parents=ps))
    write_ok(d,updates=0,nfe=n,source=code('orientation.py','heterogeneous/PROTOCOL.md','heterogeneous/marginal_noise.py',
              'heterogeneous/fixture.py','heterogeneous/check.py'))
if __name__=='__main__':run(sys.argv[1])
