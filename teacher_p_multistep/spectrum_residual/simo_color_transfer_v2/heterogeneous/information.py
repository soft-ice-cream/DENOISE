"""Blind estimates stay frozen. Reconstruct modal exposure and profile information offline."""
from fixture import *
from crio import rows,tab,read,save,sha,verify,write_ok,root
from adapter import home,code
from collections import defaultdict
from pathlib import Path
import sys
D=Path(__file__).resolve().parent/'artifacts'
mask=rd.setup(*mech.acquisition()[7:9])['mask'];bins=np.flatnonzero(mask)
assert min(bins)>0 and max(bins)<N//2
def matrix(p):
    f=np.array(p['fd_hz']);pole=-np.array(p['alpha'])+2j*np.pi*f
    v=np.asarray(p['shape']);assert p['nodes'][-1]==p['drive']
    residue=mech.G/mech.SCALE*v*v[:, -1,None]
    r=residue/(4j*np.pi*f[:,None])
    cols=p['impulse']*(2*np.real((pole[:,None]**2*r)[:,:,None]*mech.filtered_states(pole)[:,None,:])+
                residue[:,:,None]*mech.acquisition()[7])
    return fft(cols)[:,:,bins].transpose(2,1,0)
def information(V,d,rho):
    K=spectrum(d,rho)
    assert np.isfinite(K).all()
    Z=np.linalg.solve(K[bins],V)
    G=2*np.real(np.einsum('fci,fcj->ij',V.conj(),Z))
    s=np.sqrt(G.diagonal().copy())
    H=G/s[None]/s[:,None]
    assert np.max(abs(H-H.T))<1e-10
    L=np.linalg.cholesky(H)
    # Schur complement via column norms of triangular solves.
    W=np.linalg.solve(L,np.eye(len(H)))
    diag=s*s
    prof=diag/(W**2).sum(0)
    assert prof.min()>0 and max(prof/diag)<1.0000001
    return diag,prof
def shape(p,s):
    a,idx=p['stratum'],p['draw'];nc=len(p['nodes'])
    W,T,L=train.shapes()
    if s=='W':return np.ones((nc,1025))
    if s=='Mx':
        v=np.random.default_rng([274312,a,idx,4401])
        d=np.array([T,L,T] if v.integers(2) else [L,T,L])[:nc]
        return d[v.permutation(nc)]
    return np.stack([unexpected(a,idx,i)[0] for i in range(nc)])
def prep():
    src=verify(D/'mixstats')
    data=[];parents=[];closure=[];joint=[];tally=0
    arms=['raw','MU','M','eM','Wjoint','BS']
    for u in range(16):
        folder=D/f'Y{u:02d}';verify(folder)
        assert sha(folder/'OK.json')==src['sources'][folder.name]
        obs={(a['id'],a['spec'],int(a['db'])):a for a in rows(folder/'exposure.csv')}
        target=defaultdict(dict);records={}
        for t in rows(folder/'matched.csv'):
            key=t['id'],t['spectrum'],int(t['rep']),t['method']
            if key[-1] in arms:target[key][int(t['mode'])]=int(float(t['mac'])>=.8)+1
        for t in rows(folder/'records.csv'):
            key=t['id'],t['spectrum'],int(t['rep']),t['method']
            if key[-1] in arms:records[key]=t
        for p in read(folder/'parents.json'):
            identity=p['id'];tier=p['stratum'];counter=len(parents)
            parents.append((identity,tier))
            V=matrix(p);amp=abs(V.sum(-1))**2
            ok=rd.eligible(np.array(p['fd_hz']),mask,'full')
            assert p['hidden_index'] is None
            weak=np.array(p['isolated_h_peak'])<=.2*max(p['isolated_h_peak'])
            info={}
            for spec in ['W','Mx','X','R']:
                d=shape(p,spec);rho=.55 if spec=='R' else 0.
                diag,prof=information(V,d,rho)
                for db in (0,5):
                    w=obs[identity,spec,db];sd=float(w['sd'])
                    assert sha_bytes(d)==w['diagonal']
                    assert sha_bytes(sd*sd*spectrum(d,rho))==w['spectrum_hash']
                    nom=sd**2*d[:,bins].sum()*10**(db/10)
                    closure.append(abs(nom/amp.sum()-1))
                    info[spec,db]=prof/sd**2,diag/sd**2
                    entry=dict(parent=counter,id=identity,tier=tier,spectrum=spec,db=db)
                    for a in arms:
                        key=identity,spec,db,a
                        t=records[key];m=target[key];tally+=1
                        assert len(m)==int(t['hits']) and ok.sum()==int(t['n_eligible'])
                        assert sum(v==2 for v in m.values())==int(t['mac80'])
                        assert ok[list(m)].all() if m else True
                        assert np.sum(weak&ok)==int(t['weak_eligible'])
                        assert sum(weak[i] for i in m)==int(t['weak_hit'])
                        entry[a]=float(t['shape_f1'])
                    joint.append(entry)
                    if spec=='W':continue
                    for j in np.flatnonzero(ok):
                        ratio=10*np.log10(info[spec,db][0][j]/info['W',db][0][j])
                        plane='low' if ratio< -3 else 'high' if ratio>3 else 'similar'
                        detail=dict(parent=counter,id=identity,tier=tier,db=db,spectrum=spec,mode=j,f=p['fd_hz'][j],
                              kind='weak' if weak[j] else 'strong',direct=diag[j]/sd**2,profile=prof[j]/sd**2,
                              white_profile=info['W',db][0][j],ratio_db=ratio,plane=plane)
                        for k in ['W',spec]:
                            for arm in arms:
                                detail[('white_' if k=='W' else '')+arm]=target[identity,k,db,arm].get(j,0)
                        data.append(detail)
        print(u,len(data),max(closure),flush=True)
    assert len(parents)==768 and max(closure)<1e-5 and tally==768*8*len(arms)
    return data,parents,joint,dict(signals=len(closure),energy_rel=max(closure),records=tally)

def summarize(d):
    dt,pp,joint,check=prep()
    tab(d/'targets.csv',dt)
    rng=np.random.default_rng(274511)
    ix=np.stack([np.flatnonzero(np.array([p[1] for p in pp])==s) for s in range(1,5)])
    assert ix.shape==(4,192)
    draws=np.empty((10000,768))
    for ids in ix:draws[:,ids]=rng.multinomial(192,np.full(192,1/192),size=10000)
    effects=[]
    def stats(g,inputs):
        v=np.zeros((768,len(inputs[0])),float)
        np.add.at(v,np.array([q['parent'] for q in g]),np.array(inputs,float))
        total=v.sum(0);boot=draws@v
        assert total[0]>0 and np.min(boot[:,0])>=0
        return total,boot
    def metric(z,s,k,tot,b):
        delta=tot[k]/tot[0]
        missing=int((b[:,0]==0).sum())
        # No resampling, dropping draws or treating undefined ratios as zero.
        if missing: l,h=None,None
        else: l,h=np.quantile(b[:,k]/b[:,0],[.025,.975])
        effects.append(dict(**z,metric=s,value=delta,lo=l,hi=h,undefined_draws=missing))
        return delta
    z1={(v['id'],v['db']):v for v in joint if v['spectrum']=='W'}
    comp=[];counts=[]
    for name in ['all','Mx','X','R']:
        g=[v for v in joint if v['spectrum']!='W' and name in ('all',v['spectrum'])]
        vals=[]
        for a in g:
            w=z1[a['id'],a['db']]
            cw=w['MU']-w['raw'];cc=a['M']-a['raw']
            vals.append([1,cw,cc,cc-cw,a['M']-a['MU'],a['M']-w['MU']])
        total,boot=stats(g,vals)
        entry=dict(spectrum=name,kind='joint_F1',plane='all',n=int(total[0]))
        for j,t in enumerate(['white_gain','color_gain','gap','transfer','endpoint_difference'],1):metric(entry,t,j,total,boot)
        for t in ['weak','strong']:
            for group in ['all','low','similar','high']:
                h=[v for v in dt if v['kind']==t and name in ('all',v['spectrum']) and group in ('all',v['plane'])]
                if not h:continue
                counts.append(dict(spectrum=name,kind=t,plane=group,parents=len({q['id'] for q in h}),n=len(h),
                    med=np.median([q['ratio_db'] for q in h]),ratio_q05=np.quantile([q['ratio_db'] for q in h],.05),
                    ratio_q95=np.quantile([q['ratio_db'] for q in h],.95)))
                for level in [1,2]:
                    def features(q):
                        a={k:int(q[k]>=level) for k in ['white_MU','white_raw','raw','M','MU','BS','eM','Wjoint']}
                        cw=a['white_MU']-a['white_raw'];cc=a['M']-a['raw']
                        return [1,cw,cc,cc-cw,a['M']-a['MU'],a['M']-a['white_MU']]+list(a.values())
                    tot,b=stats(h,[features(q) for q in h])
                    key=dict(spectrum=name,kind=t+('_freq' if level==1 else '_joint'),plane=group,n=int(tot[0]))
                    labels=['white_gain','color_gain','gap','transfer','endpoint_difference','white_MU','white_raw','raw','M','MU','BS','eM','Wjoint']
                    comp.append({**key,**{a:metric(key,a,j,tot,b) for j,a in enumerate(labels,1)}})
    check['directions']=len(dt)
    tab(d/'counts.csv',counts);tab(d/'contrasts.csv',effects);tab(d/'rates.csv',comp)
    tab(d/'overview.csv',[q for q in effects if (q['kind']=='joint_F1') or (q['spectrum']=='all' and q['metric'] in ('gap','transfer','white_MU','M','MU'))])
    for k,name in [('weak','weak_freq'),('strong','strong_freq')]:
        q=next(t for t in comp if t['spectrum']=='all' and t['plane']=='all' and t['kind']==name)
        for m in ['M','MU','raw','eM']:
            ref=next(t for t in rows(D/'mixstats/focus.csv') if t['method']==m and t['group']=='pooled')
            assert abs(q[m]-float(ref[k]))<1e-12
    save(d/'checks.json',check)
    write_ok(d,nfe=0,updates=0,original=sha(D/'mixstats/OK.json'),source=code('heterogeneous/fixture.py',
       'heterogeneous/marginal_noise.py','heterogeneous/information.py','heterogeneous/EXPOSURE.md'),seed=274511)
if __name__=='__main__':summarize(D/sys.argv[1])
