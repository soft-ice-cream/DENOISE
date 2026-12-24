"""Full-duration low SNR ETH evaluation; separate force, output and H1 reference."""
from adapter import *
from crio import sys
from ippt_plscf import pair,mac,poles,residues
from concurrent.futures import ProcessPoolExecutor
import math,inspect
repo=root.parents[2]
P=repo/'outputs/eth_frame/whole'
M=10000
truth_sha='9f06ab18d57a252905076029a0318138f55617159150ddd085f6a24ce22cbb11'
def avg_num(x):return float(np.mean(x)) if len(x) else None

def stable(H,f,upper=False):
    runs=[];prev=[];idx=[]
    for n in range(8,41,2):
        pp=poles(H,f,n)
        now=[dict(f=v.imag/(2*np.pi),z=-v.real/abs(v)) for v in pp]
        links=pair(now,prev,.25,True)
        keys=[]
        for j,d in enumerate(now):
            if j in links:key=idx[links[j]]
            else:key=len(runs);runs.append([])
            runs[key].append((pp[j],n));keys.append(key)
        prev,idx=now,keys
    cand=[]
    for run in sorted(runs,key=lambda a:-len(a)):
        if len(run)<3:continue
        ff=np.median([v.imag for v,n in run])
        v,n=sorted(run,key=lambda q:(q[0].imag,q[1]))[(len(run)-1+int(upper))//2]
        if all(abs(v.imag-q[0].imag)>.5*np.pi for q in cand):cand.append((v,len(run),n))
    modes=residues(H,f,np.array([q[0] for q in cand]))
    return sorted([dict(m,orders=length,order=n) for m,(_,length,n) in zip(modes,cand)],key=lambda x:x['f'])
def comparison(r,t,base,matchtol):
    a=pair(r,t,matchtol)
    orig=pair(r,base,matchtol)
    both=sorted(set(a)&set(orig))
    def fields(q,v,j):
        pred=q[v[j]]
        return np.array([abs(pred['f']-r[j]['f']),100*abs(pred['z']-r[j]['z']),mac(pred['shape'],r[j]['shape'])])
    err=[fields(t,a,j) for j in a]
    de=[fields(t,a,j)-fields(base,orig,j) for j in both]
    stats=dict(tol=matchtol,refs=len(r),selected=len(t),hit=len(a),miss=len(r)-len(a),extra=len(t)-len(a),
        consistent=sum(int(v[2]>=.80) for v in err),common=len(both),
        df=avg_num([e[0] for e in err]),dz=avg_num([e[1] for e in err]),mac=avg_num([e[2] for e in err]),
        ddf=avg_num([e[0] for e in de]),ddz=avg_num([e[1] for e in de]),dmac=avg_num([e[2] for e in de]))
    return stats,a

def control():
    assert sha(P/'measurements.npz')==read(P/'source.json')['sha']==truth_sha
    code0=(repo/'scripts/eth_wholemodal.py').read_text()
    assert inspect.getsource(stable).strip() in code0
    assert inspect.getsource(comparison).replace('avg_num(','avg(').strip() in code0
    src=[P/'measurements.npz',P/'source.json',P/'quality.csv',P/'simo/modal.csv',P/'simo/frf.npz',repo/'scripts/eth_wholemodal.py',repo/'scripts/ippt_plscf.py']
    return {str(p.relative_to(repo)):sha(p) for p in src}
def variance(c,n,m):
    assert len(c)>=n and m>=n
    v=2*np.fft.rfft(c[:n]*np.arange(n,0,-1),n=m).real-n*c[0]
    assert v.min()>0
    return v
def noise(d,n):
    q=np.interp(np.fft.rfftfreq(n),np.fft.rfftfreq(N),d)
    q/=np.fft.irfft(q,n=n)[0]
    c=np.fft.irfft(q,n=n)
    win=variance(c,N,N)/N
    assert abs(avg(win)-1)<1e-11
    if np.all(d==1):
        assert np.max(abs(q-1))<1e-10 and np.max(abs(win-1))<1e-10
        q=np.ones_like(q);win=np.ones_like(win)
        c=np.fft.irfft(q,n=n)
    return q,c,win
def mathcheck():
    checks=[]
    for sp,d in zip('WDL',train.shapes()):
        for n,a,m in [(75,31,39),(64,64,64),(43,43,80)]:
            q=np.interp(np.fft.rfftfreq(n),np.fft.rfftfreq(N),d);c=np.fft.irfft(q,n=n)
            t=np.arange(a);C=c[(t[:,None]-t)%n]
            V=np.exp(-2j*np.pi*np.fft.rfftfreq(m)[:,None]*t)
            h=np.diag(V@C@V.conj().T).real
            e=max(abs(h-variance(c,a,m)))
            assert e<2.e-10
            checks.append(dict(shape=sp,n=n,a=a,m=m,maximum=e))
    return checks
def panel(num):
    test,focus=read(P/'source.json')['cases'][num]
    with np.load(P/'measurements.npz',allow_pickle=False) as z:
        order=z['order'+str(test)]
        keys=[f'{test}_{v}' for v in order]
        u=[z['Y'+k] for k in keys];force=[z['F'+k] for k in keys]
    assert order[0]==focus and len(u) in (5,6)
    assert all(len(x)==6 and N<x.shape[1]==len(v)<=M for x,v in zip(u,force))
    f=np.fft.rfftfreq(M,.01)
    power=np.stack([np.fft.rfft(v,n=M) for v in force])
    b=(f>=2)&(f<=40)
    idx=np.flatnonzero(b & (abs(power)>=.1*np.max(abs(power[:,b]),axis=-1,keepdims=True)).all(0))
    freq=f[idx]
    assert len(freq)>3040
    Y=np.stack([np.fft.rfft(v,n=M) for v in u])[:,:,idx]
    F=power[:,idx]
    out=[]
    for i,k in enumerate(keys):
        rest=[j for j in range(len(u)) if j!=i]
        other=(np.einsum('icf,if->cf',Y[rest],F[rest].conj())/np.sum(abs(F[rest])**2,axis=0)).T
        same=(Y[i]/F[i]).T
        out.append((dict(case=k,test=test,strike=int(order[i]),primary=int(i==0),n=u[i].shape[1],channels=6,bins=len(idx)),
                    u[i],F[i],idx,freq,same,other))
    return out
def check_old(num):
    info,x,F,idx,f,same,other=panel(num)[0]
    test=info['test']
    with np.load(P/'simo/frf.npz',allow_pickle=False) as z:
        for k,H in [('raw',same),('H1',other)]:
            assert np.allclose(z[f'T{test}_whole_40_'+k],H,rtol=1e-12,atol=1e-12)
    R=stable(other[:,:,None],f);T=stable(same[:,:,None],f)
    r,_=comparison(R,T,T,.5)
    old=next(v for v in rows(P/'simo/modal.csv') if int(v['test'])==test and v['window']=='whole' and v['upper_hz']=='40' and v['side']=='lower' and v['arm']=='raw' and v['tol']=='0.5')
    print('exact reader check',test,r,old,flush=True)
    for k in ('hit','consistent','refs','extra','selected'):assert r[k]==int(old[k])
    return dict(**info,**r)
def design(x,d,bins,e,db):
    n=x.shape[1]
    q,c,win=noise(d,n)
    def effect(a):return 2*np.sum(abs(np.fft.rfft(a,n=M)[:,bins])**2)/M
    a=x.std(axis=1)
    b=2*np.sum(variance(c,n,M)[bins])/M
    sd=a*np.sqrt(effect(x)/(b*np.sum(a*a)))*10**(-db/20)
    assert abs(10*np.log10(effect(x)/(b*np.sum(sd*sd)))-db)<1e-9
    v=sd[:,None]*np.fft.irfft(np.fft.rfft(e)*np.sqrt(q),n=n)
    return x+v,sd,win,dict(band=10*np.log10(effect(x)/effect(v)),full=10*np.log10(np.sum(x*x)/np.sum(v*v)),
                 expected=db,q_noise=b/n,q_signal=effect(x)/np.sum(x*x),window_diff=np.max(abs(win-d)),
                 innovation=sha_bytes(e),input=sha_bytes(x+v),scales=sha_bytes(sd),win_sha=sha_bytes(win))
def controls(name):
    d=data/name
    sources=control()
    tests=mathcheck()
    c=[check_old(i) for i in range(3)]
    tab(d/'legacy.csv',c);tab(d/'variance_test.csv',tests)
    verifydata=[]
    for i in range(3):
        for info,x,F,idx,f,same,other in panel(i):
            for sp,a in zip('WDL',train.shapes()):
                q,g,w=noise(a,x.shape[1]);h=variance(g,x.shape[1],M)
                assert abs((2*h.sum()-h[0]-h[-1])/M-x.shape[1])<2.e-7
                if sp=='W':assert np.max(abs(h-x.shape[1]))<2.e-7
                verifydata.append(dict(**info,sp=sp,window_diff=np.max(abs(w-a)),q_noise=2*h[idx].sum()/M/x.shape[1]))
    tab(d/'powers.csv',verifydata)
    assert len(verifydata)==48
    write_ok(d,nfe=0,updates=0,inputs=sources,code=code('ethcheck.py','ETH.md'))
if __name__=='__main__':controls(sys.argv[1])