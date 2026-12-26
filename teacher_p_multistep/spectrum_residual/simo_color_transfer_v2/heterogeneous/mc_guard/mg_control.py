"""Reproduce numerical identities and measure the false-opening rate on unseen noise."""
import os,sys
import numpy as np
import qe_core as q
from mg_io import OUT,checkprev,seal,verify_stage,sha,write,dump
from mg_local import apply
from mg_gate import blend,trust,local
from mg_csd import front
from mg_testwhite import validate_white
from mg_white import softshape
RULES=['PROTOCOL.md','GATES.md','mg_white.py','mg_phys.py','mg_csd.py','mg_gate.py','mg_local.py','mg_score.py']
def run(part):
    dest=OUT/part
    checkprev();q.verify();verify_stage('mgdiag')
    net,heads=q.models();q.modelcheck(net,heads)
    rng=np.random.default_rng(296002)
    result=[];cnt=0
    for c,n in [(3,8),(12,2)]:
        identity=np.broadcast_to(np.eye(c,dtype=complex),(1025,c,c))
        w=np.arange(1025)
        a=np.exp(-2j*np.pi*w[:,None]*np.arange(c)/2048)
        spec=(.5*identity+.5*a[:,:,None]*a[:,None,:].conj())*(.2+4*np.exp(-.5*((w[:,None,None]-180)/24)**2))
        observed=rng.normal(size=(n,c,2048))
        observed[::2]*=14
        for idx,K in enumerate([identity,spec]):
            obs=[(u,K) for u in observed]
            a0,n0=q.infer(net,heads,obs)
            out,n1,meta=apply(net,heads,obs,np.arange(n)%2==0,soft_L=4)
            gaps={k:float(abs(v-out[k]).max()) for k,v in a0.items()}
            assert max(gaps.values())==0,(c,idx,gaps)
            cnt+=n0+n1
            r=np.stack([local(y,k) for y,k in obs])
            b=trust(r)
            assert np.any(b==0) and np.any(b==1)
            r2=np.stack([local(1.25*y,k*1.25**2) for y,k in obs])
            assert abs(b-trust(r2)).max()<1.e-10
            for i in '01':
                if idx==0:assert np.array_equal(out['MC'],out['Dead'+i]) and np.array_equal(out['Guard'+i],out['Local'+i])
                assert np.array_equal(out['Dead'+i][1::2],out['MC'][1::2])
                assert np.array_equal(out['Guard'+i],blend(observed,out['Dead'+i],b))
                f=q.mn.fft(out['Guard'+i]);u=q.mn.fft(observed);v=q.mn.fft(out['Dead'+i])
                assert abs(f-u-(v-u)*b[:,None,:]).max()<1.e-10
            assert min(x['cap'] for x in meta)<1
            assert np.array_equal(out['raw'],observed)
            S,T,key=front(K,[296007,c,idx],True)
            for k,V in S.items():
                q.mn.cov_check(V)
                d=np.vstack([h[2] for h in q.mn.views(V)])
                assert np.max(abs(q.mn.avg(softshape(d,4))-1))<1.e-9
            assert np.max(abs(S['Hot']-S['Cool']*10**.6))<1.e-10
            result.append(dict(c=c,white=idx==0,gaps=gaps,records=meta,tests=T))
    q.modelcheck(net,heads)
    w=validate_white()
    write(dest,'white_null',w,False)
    print('Null controls',sum(x['hits'] for x in w),'of',sum(x['trial'] for x in w))
    dump(dest/'control.json',result)
    seal(dest,RULES+['mg_testwhite.py','mg_control.py'],updates=0,teacher=q.ps.teacher,nfe=cnt,
         pre=sha(OUT/'mgdiag/OK.json'))
if __name__=='__main__':run(sys.argv[1])
