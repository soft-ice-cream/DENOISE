"""Checks must pass before any panel work."""
from qe_core import *

def main(dest):
    m=verify()
    hist=ps.histories()
    net,heads=models(True)
    modelcheck(net,heads)
    control=[];rng=np.random.default_rng(295002)
    for c in (3,12):
        I=np.broadcast_to(np.eye(c,dtype=complex),(CH,c,c)).copy()
        bins=np.arange(4,1021)
        phase=np.exp(-2j*np.pi*np.arange(1025)[:,None]*np.arange(c)/2048)
        K=herm((.55*I+.45*phase[:,:,None]*phase[:,None,:].conj())*(1.2+.5*phase[:,1:2,None].real))
        inputs=rng.normal(size=(8 if c==3 else 2,c,2048))
        out,n0=infer(net,heads,[(y,0.*I) for y in inputs])
        assert n0==0 and all(np.array_equal(v,inputs) for v in out.values())
        for i,T in enumerate([I,K]):
            u=draw_quiet(T,[295003,c,i],64)
            S=estimate(u)
            D=regularized(T)
            d=quality(T,D,bins)
            z=dict(c=c,white=i==0,infinite=d,levels={})
            for n in SIZES:
                E=S['L'+str(n)]
                assert norm(E-regularized(periodograms(u[:n])))<1e-9*norm(E)
                chk=quality(T,E,bins)
                if i==0:
                    theo=(1+.81*(c-1))/(5*n)
                    chk['white_error_theory']=theo
                    assert abs(chk['band_relF']**2/theo-1)<.23
                z['levels'][str(n)]=chk
            if i==1:
                assert norm(S['L64']-T)<norm(S['L64']-T.conj())
            pairs=[(y,T) for y in inputs]
            out,nn=infer(net,heads,pairs)
            # The unscored retired M/CC arms are stubbed. MC, Wjoint and all four heads use the old code.
            ref,nr=mm.infer(net,lambda y,c,s,d:c,heads,pairs,white=i==0)
            assert nn==nr
            z['max_error']={k:np.max(abs(ref[k]-v)) for k,v in out.items()}
            assert max(z['max_error'].values())<1e-6
            if i==0:assert all(np.array_equal(out[k],out['MC']) for k in heads)
            print(c,i,z['max_error'],flush=True)
            control.append(z)
    modelcheck(net,heads)
    dump(dest/'controls.json',dict(controls=control,teacher=ps.teacher,checkpoints=m['checkpoints'],history=hist,
        verified=len(m['sha256']),zero_nfe=0,basis='rFFT norm=ortho, two-sided per bin covariance'))
    finish(dest,['qe_core.py','qe_pre.py'],controls=len(control),tests='pass',teacher=ps.teacher)
if __name__=='__main__':main(PATH/sys.argv[1])
