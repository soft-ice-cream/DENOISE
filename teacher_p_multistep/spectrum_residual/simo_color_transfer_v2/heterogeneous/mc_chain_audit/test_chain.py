"""No teacher calls. Independent engineering controls, including a held-out canary."""
from collections import defaultdict
from sources import q
from experiments import *
from frontier import across
from stable_ties import median_member

def test():
    assert median_member([(6j,12),(2j,16)])[1]==12
    assert alg.pair([],[],4,True)=={}
    assert across([],[],4)==({},[])
    assert across([(4.,.01,0)],[(8.,.01,1)],4)[0]=={0:0}
    assert across([(4.,0.,0)],[(4.,.005,1)],4)[0]=={0:0}
    assert not across([(4.,0.,0)],[(4.,np.nextafter(.005,np.inf),1)],4)[0]
    assert not ancestry(({},[]),({},[]),4)
    assert np.isnan(local_stats(np.zeros((1,4))).get('jump'))
    rng=np.random.default_rng(298021)
    y=rng.normal(size=(4,3,2048));u=rng.normal(size=y.shape)
    for z in [0.,1.]:
        b=np.full((4,1025),z)
        np.testing.assert_allclose(blend(y,u,b),u if z else y,atol=1e-12)
        np.testing.assert_allclose(constant(y,u,b),u if z else y,atol=1e-12)
        np.testing.assert_array_equal(constant(y,y,b),y)
    f=q.ps.grid('Q')*4.
    assert f[0]==160 and f[-1]==1200
    # A repeated fit with new held forces, responses and a shuffled reference.
    from sources import parent
    pn,uid,site,x,force,modal,ck=parent(80700,4)
    bins=q.ps.grid(pn)
    X=q.ps.tx(x,bins);F=q.ps.tx(force,bins)
    i,j,h=q.ps.p.folds[0]
    H=q.ps.p.weighted(X,F,[i,j])
    def evaluate(a,b,ref):
        buf={};rows=defaultdict(list)
        t=Fold(dict(case=0,holdout=h),dict(raw=H),f,ref,a,b,rows,buf,True)
        t.evaluate('raw',H)
        L=t.models['raw'][0]
        fit,R,_=estimate_modes(L,f,H)
        return [buf[k] for k in sorted(buf)]+[fit,R],rows['counts'][0]['held']
    A,s=evaluate(X[:,h],F[:,h,None,:],modal[0])
    B,t=evaluate(-X[:,h]*3,F[:,h,None,:]*2,modal[0][::-1])
    assert s!=t
    for u,v in zip(A,B,strict=True):np.testing.assert_array_equal(u,v)
    print('Passed: median, empty, boundaries, zero, constant, beta and held-out perturbation',s,t)
if __name__=='__main__':test()
