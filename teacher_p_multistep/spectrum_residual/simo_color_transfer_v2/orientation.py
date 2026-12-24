"""Exact sign projection and limited finite sensor-basis averaging. No learning."""
from adapter import *
from crio import assess_all,noise_domain,sys
from functools import lru_cache
from views import new_panel
import reader as rd,sim

NAMES=['raw','U','BS','OU','OB','GU','GB','Wiener','GW','Wjoint']
@lru_cache(None)
def bases(c):
    rng=np.random.default_rng([274181,c])
    a=[np.eye(c)]
    for k in range(3):
        q,r=np.linalg.qr(rng.standard_normal((c,c)))
        a.append(q*np.where(np.diag(r)<0,-1,1))
    assert max(abs(q@q.T-np.eye(c)).max() for q in a)<4e-14
    return a

def rotate(v,ids,k,back=False):
    arr=np.empty(v.shape,dtype=float)
    for ii in ids:
        q=bases(len(ii))[k]
        arr[ii]=(q.T if back else q)@v[ii]
    return arr

def core(y,p,b,a,shape,ids,early,D,bs,f):
    for ii in ids:
        assert np.all(a[ii]==a[ii[0]]) and np.all(shape[ii]==shape[ii[0]])
    def call(q):
        w=D(q,a)
        r=bs(q,w,a,shape)
        if np.all(shape==1):assert np.array_equal(w,r)
        return w.astype(float),r.astype('f4').astype(float)
    outs={};U=[];B=[];W=[]
    for k in range(4):
        t=rotate(y,ids,k)
        assert np.max(abs(rotate(t,ids,k,True)-y))<2e-13*max(1,np.max(abs(y)))
        u,v=(p,b) if not k else call(t)
        n,h=call(-t)
        U.append(rotate((u-n)/2,ids,k,True));B.append(rotate((v-h)/2,ids,k,True))
        W.append(rotate(wiener(t,a,shape),ids,k,True))
        if not k:
            outs.update(OU=U[0],OB=B[0],negU=n,negB=h)
    outs.update(GU=np.mean(U,axis=0),GB=np.mean(B,axis=0),GW=np.mean(W,axis=0))
    return outs
def infer(net,bs,y,s,d,ids,force=None,keep=NAMES):
    if force is None:return predict(net,bs,y,s,d,ids,keep=keep,extra=core)
    T=align(force)[0]
    z,n=predict(net,bs,inv(fft(y)*T),s,d,ids,scale=.03,keep=keep,extra=core)
    return {k:(y if k=='raw' else inv(fft(a)*T.conj())) for k,a in z.items()},n
def score_symmetry(z,x,ids,s,d,ps,db,spectrum):
    """Score-space lower bound uses actual SNR design and the unrounded sign projection."""
    r=[];hi=rd.setup(*mech.acquisition()[7:9]);ii=hi['mask']
    a=1/abs(hi['spectrum'][ii])
    for case,I in zip(ps,ids):
        c=x[I]
        for method,u,m,j,g in [('U','U','negU','OU','GU'),('BS','BS','negB','OB','GB')]:
            v=z[u][I];n=z[m][I];o=(v-n)*.5;e=(v+n)*.5
            def time(q):return np.sum(q*q)/np.sum(c*c)
            def band(q):return np.sum(abs(fft(q)[:,ii]*a)**2)/np.sum(abs(fft(c)[:,ii]*a)**2)
            def score(q):return np.mean((filt(q,1/np.sqrt(d))/s[I,None])**2)
            for lab,F in [('time',time),('band',band),('score',score)]:
                paired=(F(v-c)+F(n+c))*.5
                odd=F(o-c);lower=F(e)
                assert abs(paired-odd-lower)<2.e-11*max(1,paired)
                r.append(dict(id=case['id'],tier=case['stratum'],db=db,spectrum=spectrum,
                    method=method,metric=lab,paired=paired,odd=odd,even=lower,
                    change=F(z[j][I]-c)-F(v-c),rotation=F(z[g][I]-z[j][I]),
                    closure=abs(paired-odd-lower)))
    return r

def run(tag):
    dest=data/tag;q=int(tag[1:]);net,bs=models()
    split=274101;seed=274111
    x,ps,ix=new_panel(q*6,q*6+6,split);orig=data/f'V{q:02d}'
    verify(orig)
    save(dest/'parents.json',ps)
    assert sha(dest/'parents.json')==sha(orig/'parents.json')
    ids=[np.arange(i,j) for i,j in zip(ix,ix[1:])]
    inputs={(r['id'],int(r['rep']),r['spectrum']):r for r in rows(orig/'exposure.csv')}
    cases=[];ex=[];logs=[];digests=[];bill=0
    for db in (0,5):
        for name,d in zip('WDL',train.shapes()):
            y,s,l=sim.views(ps,ix,x,seed,db,d)
            for row in l:
                a=inputs[row['id'],db,name]
                assert row['observation']==a['observation'] and row['innovation']==a['innovation']
            ex.extend(dict(r,spectrum=name) for r in l)
            z,n=infer(net,bs,y,s,d,ids,keep=NAMES+['negU','negB']);bill+=n
            if name=='W':
                for a,b in [('U','BS'),('OU','OB'),('GU','GB')]:assert np.array_equal(z[a],z[b])
            logs+=score_symmetry(z,x,ids,s,d,ps,db,name)
            for k,v in z.items():digests.append(dict(spectrum=name,db=db,method=k,hash=sha_bytes(v)))
            for p,j in zip(ps,ids):
                cases.append((p,dict(clean=x[j],rep=db,sd=s[j[0]],active=noise_domain(s)[j[0]],
                     waves={(name,k):z[k][j] for k in NAMES})))
            print(tag,db,name,bill,flush=True)
    rec=assess_all(dest,cases);verify_net(net)
    assert len(rec)==len(ps)*6*len(NAMES) and bill==8*len(x)*6
    tab(dest/'exposure.csv',ex);tab(dest/'digests.csv',digests);tab(dest/'symmetry.csv',logs)
    save(dest/'rotations.json',{str(c):np.stack(bases(c)) for c in sorted(set(map(len,ids)))})
    write_ok(dest,teacher=TEACHER,bs=bsh,nfe=bill,updates=0,parents=len(ps),split=split,seed=seed,
        prior=sha(orig/'OK.json'),code=code('ORIENTATION.md','sim.py','orientation.py'))

if __name__=='__main__':
    tag=sys.argv[1]
    if tag=='orientlab':
        import measured as m
        m.run(tag,reps=(0,1),designs=('band',),seed=274121,source=['ORIENTATION.md','sim.py','orientation.py'],
              keep=NAMES,custom=infer)
    else:run(tag)
