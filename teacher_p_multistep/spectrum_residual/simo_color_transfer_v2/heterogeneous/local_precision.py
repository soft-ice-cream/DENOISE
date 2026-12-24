"""Post-hoc same-mode information diagnostic; no inference or refitting."""
import sys
from pathlib import Path
import numpy as np
from information import D,mask,bins,rd,information,matrix,mech,fft,shape,sha_bytes,spectrum
from crio import verify,sha,read,rows,tab,save,write_ok
from collections import defaultdict
VER=['raw','MU','M','eM','Wjoint']
def basis(f,alpha):
    p=-alpha+2j*np.pi*f
    v=p*p/(4j*np.pi*f)
    y=2*(v[:,None]*mech.filtered_states(p)).real+mech.acquisition()[7][None,:]
    return fft(y)[:,bins]
def columns(parent,small=False):
    f=np.asarray(parent['fd_hz']);al=np.asarray(parent['alpha']);L=len(f)
    x=np.asarray(parent['shape'])
    rr=parent['impulse']*mech.G/mech.SCALE*x*x[:,-1,None]
    df=.0001*(.5 if small else 1)
    dl=.00001*(.5 if small else 1)
    W,Fp,Fm,Lp,Lm=np.split(basis(np.concatenate([f,f+df,f-df,f,f]),
                     np.concatenate([al,al,al,al*np.exp(dl),al*np.exp(-dl)])),5)
    fcol=(Fp-Fm)/(2*df);acol=(Lp-Lm)/(2*dl)
    def product(w):
        return np.einsum('lf,lc->fcl',w,rr)
    simple=product(W)
    assert np.linalg.norm(simple-matrix(parent))<1.e-10*np.linalg.norm(simple)
    pieces=[simple,product(fcol),product(acol)]
    assert np.linalg.norm(rr,axis=1).min()>0
    base=np.linalg.qr(rr[:,:,None],mode='complete')[0]
    for j in range(1,rr.shape[1]):
        pieces.append(np.einsum('lf,lc->fcl',W,base[:,:,j]))
    z=np.concatenate(pieces,axis=-1)
    return simple,z,L

def conditional(Z,K,L):
    # Retain the real parameter metric for the one-sided, unitary Fourier representation.
    A=np.linalg.solve(K[bins],Z)
    X=2*np.einsum('fci,fcj->ij',Z.conj(),A).real
    s=np.sqrt(X.diagonal())
    X=X/s[None]/s[:,None]
    C=np.linalg.cholesky((X+X.T)/2)
    B=np.linalg.solve(C,np.eye(len(s))[:,:3*L])
    h=s[:3*L]**2/np.sum(B**2,axis=0)
    assert h.min()>0
    return h.reshape(3,L),np.linalg.cond(X)
def calculate(panel,npart):
    g=[];parents=[];check=[];kappas=[];maxerr=[]
    src=verify(D/('mixstats' if panel=='Y' else 'combine'))
    for i in range(npart):
        a=D/f'{panel}{i:02d}'
        verify(a)
        assert src['sources'][a.name]==sha(a/'OK.json')
        m=defaultdict(dict)
        for x in rows(a/'matched.csv'):
            if x['method'] in VER:
                k=(x['id'],x['spectrum'],int(x['rep']),x['method'])
                m[k][int(x['mode'])]=1+int(float(x['mac'])>=.8)
        expo={(x['id'],x['spec'],int(x['db'])):x for x in rows(a/'exposure.csv')}
        for p in read(a/'parents.json'):
            pid=p['id'];t=p['stratum'];b=p['draw'];j=len(parents)
            parents.append((pid,t))
            select=rd.eligible(np.asarray(p['fd_hz']),mask,'full')
            weak=np.asarray(p['isolated_h_peak'])<=.2*max(p['isolated_h_peak'])
            U,Z,L=columns(p)
            verify_derivatives=j%32==0
            if verify_derivatives:_,Z2,_=columns(p,True)
            v={}
            for spec in ['W','Mx','X','R']:
                d=shape(dict(p,stratum=t+(6000 if panel=='K' else 0)),spec)
                rho=.55 if spec=='R' else 0.
                K=spectrum(d,rho)
                I,cond=conditional(Z,K,L)
                alt=information(U,d,rho)[1];kappas.append(cond)
                assert np.max(I[0]/alt)<=1+1.e-6
                if verify_derivatives:
                    I2,_=conditional(Z2,K,L)
                    err=np.max(abs(10*np.log10(I2/I)))
                    maxerr.append(err)
                for db in (0,5):
                    q=expo[pid,spec,db];sd=float(q['sd'])
                    assert sha_bytes(sd*sd*K)==q['spectrum_hash']
                    v[spec,db]=np.vstack([alt,I])/sd**2
                    if spec=='W':continue
                    dbv=10*np.log10(v[spec,db]/v['W',db])
                    for mode in np.flatnonzero(select):
                        c=dbv[:,mode]
                        r=dict(parent=j,id=pid,tier=t,db=db,spectrum=spec,mode=mode,hz=p['fd_hz'][mode],
                            kind='weak' if weak[mode] else 'strong',amp_fixed=c[0],amp=c[1],frequency=c[2],log_decay=c[3],
                            max_three=max(abs(c[1:])))
                        for arm in VER:
                            for s,key in [('W','white_'+arm),(spec,arm)]:
                                r[key]=m[pid,s,db,arm].get(mode,0)
                        g.append(r)
        print(panel,i,len(g),max(kappas),max(maxerr),flush=True)
    assert max(maxerr)<.01 and max(kappas)<1.e11,(max(maxerr),max(kappas))
    if panel=='Y':
        old=rows(D/'information/targets.csv')
        assert len(old)==len(g)
        for a,b in zip(old,g):
            assert a['id']==b['id'] and a['spectrum']==b['spectrum'] and int(a['mode'])==b['mode']
            assert abs(float(a['ratio_db'])-b['amp_fixed'])<1.e-8
            for name in VER:
                assert int(a[name])==b[name] and int(a['white_'+name])==b['white_'+name]
    res=dict(panel=panel,parents=len(parents),count=len(g),conditions=len(kappas),half_step_checks=len(maxerr),
        max_cond=float(max(kappas)),shift_db=float(max(maxerr)))
    return g,parents,res

def stats(dest,panel,ps,g,seed):
    m=len(ps)//4
    assert len(ps)==4*m and len({a for a,b in ps})==len(ps)
    rng=np.random.default_rng(seed)
    W=np.empty((10000,len(ps)))
    for tier in range(1,5):
        idx=np.flatnonzero([v==tier for p,v in ps])
        assert len(idx)==m
        W[:,idx]=rng.multinomial(m,np.full(m,1/m),len(W))
    table=[];detail=[]
    for design in ['amp_fixed','max_three']:
        for width in [.5,1,3,9999]:
            work=[r for r in g if abs(r[design])<=width]
            for strength in ['weak','strong']:
                for spectrum0 in ['all','Mx','X','R']:
                    entries=[r for r in work if r['kind']==strength and spectrum0 in ('all',r['spectrum'])]
                    tags=dict(panel=panel,condition=design,band=width if width<9999 else 'all',kind=strength,
                              spectrum=spectrum0,observations=len(entries),parents=len({z['id'] for z in entries}))
                    for lev,metric in [(1,'freq'),(2,'joint')]:
                        cols=['white_raw','white_MU','raw','MU','M','eM','Wjoint']
                        x=np.zeros((len(ps),len(cols)+1),float)
                        for e in entries:
                            x[e['parent']]+=np.array([1]+[int(e[c]>=lev) for c in cols])
                        sums=x.sum(0)
                        labels=['white_net','color_net','gap','spectral','absolute']
                        coeff=np.array([[-1,1,0,0,0,0,0],[0,0,-1,0,1,0,0],[1,-1,-1,0,1,0,0],
                                        [0,0,0,-1,1,0,0],[0,-1,0,0,1,0,0]])
                        eff=x[:,1:]@coeff.T
                        if len(entries):
                            ids=x[:,0]>0
                            B=W[:,ids]@np.column_stack([x[:,0],eff])[ids]
                            absent=int((B[:,0]==0).sum())
                            if not absent:l,h=np.quantile(B[:,1:]/B[:,0,None],[.025,.975],axis=0)
                        else:absent=len(W)
                        o=dict(**tags,metric=metric,undefined_draws=absent)
                        o.update({u:int(n) for u,n in zip(cols,sums[1:])})
                        for j,k in enumerate(labels):
                            q=int(eff[:,j].sum());val=q/sums[0] if sums[0] else None
                            o[k]=val
                            detail.append(dict(**tags,metric=metric,effect=k,numerator=q,mean=val,undefined_draws=absent,
                                lo=None if absent else l[j],hi=None if absent else h[j]))
                        table.append(o)
    tab(dest/f'{panel}_counts.csv',table);tab(dest/f'{panel}_effects.csv',detail)
    return [t for t in detail if (t['spectrum']=='all' and (t['metric']=='freq' or t['condition']=='max_three')
            and t['effect'] in ('gap','spectral')) or (t['condition']=='max_three' and t['band']==.5
            and t['kind']=='weak' and t['metric']=='freq' and t['effect']=='gap' and t['spectrum']!='all')]
def run(dest):
    audits=[];subset=[]
    for label,n,seed in [('Y',16,274811),('K',8,274812)]:
        g,ps,ctl=calculate(label,n)
        tab(dest/f'{label}_modes.csv',g)
        audits.append(ctl)
        subset.extend(stats(dest,label,ps,g,seed))
    tab(dest/'summary.csv',subset)
    save(dest/'checks.json',audits)
    write_ok(dest,nfe=0,updates=0,seeds=[274811,274812],
       input_hashes={k:sha(D/k/'OK.json') for k in ['mixstats','combine','information']},
       code={f:sha(D.parent/f) for f in ['local_precision.py','information.py','fixture.py','LOCAL_PRECISION.md']})
if __name__=='__main__':run(D/sys.argv[1])
