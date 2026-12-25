"""Leave-one-term diagnostics of archived lists. No training, inference or selection."""
from pathlib import Path
import sys,json,hashlib
import pandas as pd
import numpy as np
from collections import Counter
import paired as p
import polefit as pf
root=Path(__file__).resolve().parent
D=root/'artifacts'
out=D/sys.argv[1]
sha=lambda f:hashlib.sha256(f.read_bytes()).hexdigest()
def check(folder):
    info=json.loads((folder/'OK.json').read_text())
    for k,s in info['files'].items():assert sha(folder/k)==s,(folder,k)
    return info
def save(q,name):
    q.to_csv(out/(name+'.csv'),index=False,float_format='%.11g',lineterminator='\n')
stats=check(D/'resstats')
assert stats['records']==55296
for item,v in stats['code'].items():assert sha(root/item)==v
keys=['dataset','uid','batch','case','cell','db','spectrum','holdout']
items=['raw','MU','M','Wjoint']
orig_check=check(D/'resref')
base_ledger=pd.read_csv(D/'resref'/'reference_shapes.csv')
check_rows=base_ledger[base_ledger.source.eq('original')&base_ledger.pole.notna()].set_index(keys+['catalog','mode']).mac.to_dict()
budget=Counter()
log=[];peakerr=0.;rawerr=0.;gaperr=0.
def fill(tag,H,force,ref,sets,observed):
    global peakerr,rawerr,gaperr
    target=H[1]*force[:,None,:]
    energy=(abs(target)**2).sum()
    def compute(dim):
        R,fit,z=pf.fit(H,dim)
        assert not (z['deficient'] or z['ill'])
        budget['fits']+=3
        e=(abs(fit[[0,2]]*force[None,:,None,:]-target)**2).sum(axis=(1,2))/energy
        u,s,_=pf.factors(R)
        assert np.all(s[:,:,0]>0)
        return u[:,:,:,0],e
    for name in items:
        block=sets.get(name,[])
        ls=[dict(f=o.f,z=o.z) for o in block]
        mt={int(o.mode):o.pole for o in block if np.isfinite(o.mode)}
        assert p.pair(ref,ls,8)==mt
        full,pre=compute(ls)
        q=observed[name]
        assert len(ls)==q.P and len(mt)==q.paired and len(ref)==q.R
        if name=='raw':
            err=abs(pre[1].sum()-q.forecast)
            peakerr=max(peakerr,err)
            assert err<1.e-4
        if not mt:continue
        def corr(u,mode):
            return np.array([p.mac(z,ref[mode]['shape']) for z in u])
        memo={}
        def without(t):
            if t not in memo:memo[t]=compute([*ls[:t],*ls[t+1:]])
            return memo[t]
        for k,j in mt.items():
            loc=tuple(tag[r] for r in keys)+(name,k)
            prev=check_rows.pop(loc)
            z0=corr(full[:,j],k)
            gaperr=max(gaperr,abs(z0[0]-prev))
            assert abs(z0[0]-prev)<1.e-6
            if name=='raw':
                rawerr=max(rawerr,abs(z0[2]-block[j].mac))
                assert abs(z0[2]-block[j].mac)<1.e-4
            o=dict(tag,catalog=name,mode=k,fd=ref[k]['f'],selected=ls[j]['f'],pole=j,
                 possible=block[j].possible,actual_mac=block[j].mac,
                 actual=block[j].pass_joint,rawmac=z0[2],originalmac=z0[0],heldmac=z0[1])
            if len(ls)<2:
                budget['no_neighbor']+=1
                log.append(o)
                continue
            r=min((l for l in range(len(ls)) if l!=j),key=lambda l:abs(ls[l]['f']-ls[j]['f']))
            u,en=without(r);_,es=without(j)
            z1=corr(u[:,j-int(r<j)],k)
            o.update(nearest=ls[r]['f'],neighbor_index=r,neighbor_matched=int(np.isfinite(block[r].mode)),
                neighbor_within=int(abs(ls[r]['f']-ref[k]['f'])<=8),
                gap=abs(ls[r]['f']-ls[j]['f']),held_without=z1[1],held_delta=z1[1]-z0[1])
            band=abs(p.hz-ref[k]['f'])<=8
            for i,(k1,rank) in enumerate([('original',0),('raw',2)]):
                nm=en[i]-pre[i];self0=es[i]-pre[i]
                for a,x in dict(without=z1[rank],delta=z1[rank]-z0[rank],
                       changed=int(z1[rank]>=.8)-int(z0[rank]>=.8),
                       forecast=pre[i].sum(),drop_neighbor=nm.sum(),drop_selected=self0.sum(),
                       local_neighbor=nm[band].sum(),local_selected=self0[band].sum()).items():
                    o[k1+'_'+a]=x
            log.append(o)
def gather(i):
    name='F%02d'%i
    assert sha(D/name/'OK.json')==stats['input_archives'][name]
    base=check(D/name)
    case=p.ip.sf.CASES[i]
    reg=p.ip.take(case)
    F=p.load_forces(p.ip,case,reg)
    orig=np.stack([a[1] for a in reg]).reshape(4,3,3,2048)
    fd=p.resample(F,2048,axis=-1)
    spec=np.fft.rfft(fd,axis=-1)[...,p.bins]
    for j,b in enumerate('TKQ'):
        prior=p.site/f'{b}{i:02d}'
        assert sha(prior/'OK.json')==base['inputs'][prior.name]
        audit=check(prior)
        assert audit['drive']==p.sha_bytes(fd)
        physics={int(z['cell']):z for z in p.rows(prior/'physics.csv')}
        def read(n):
            d=pd.read_csv(D/name/f'{b}_{n}.csv.gz',float_precision='round_trip')
            return d[(d['fit']=='pooled')&(d.method==d.catalog)]
        archived=read('poles')
        met=read('metrics')
        rr=pd.read_csv(D/name/f'{b}_replayed.csv.gz')
        digest=rr[rr.method=='raw'].set_index(keys).digest.to_dict()
        groups={q:{a:list(g.sort_values('pole').itertuples(index=False))
                for a,g in sub.groupby('catalog')} for q,sub in archived.groupby(keys)}
        for cell in [*range(8),-1]:
            tgt=None
            if cell==-1:x=orig
            else:
                G=p.structure(100*j+i,cell)
                x,f,_,ck=p.response(F,G);tgt=G[-1]
                assert np.array_equal(f,fd)
                for key in ('force','clean','shape','eigen'):assert ck[key]==physics[cell][key]
            X=np.fft.rfft(x,axis=-1)[...,p.bins]
            idx=(9100+100*j+i if cell<0 else 17200+1000*j+8*i+cell)
            seed=(277131 if cell<0 else 277121)+200*j
            src={}
            for db in (0,5):
                for sp in p.ip.specs:
                    imp=3 if cell<0 else 2
                    y=np.empty((4,imp,3,261),complex)
                    for a in range(4):
                        for t in range(imp):
                            (w,_),_,_=p.ip.perturb(x[a,t],p.bins,idx,3*a+t,sp,db,seed)
                            y[a,t]=np.fft.rfft(w,axis=-1)[:,p.bins]
                    src[db,sp]=y
            for a,t,h in (p.folds if cell<0 else p.folds[:1]):
                H=np.stack([p.weighted(X,spec,[a,t]),p.weighted(X,spec,[h])])
                ref=p.detect(H[1]) if tgt is None else tgt
                sub=met[(met.cell==cell)&(met.holdout==h)]
                assert len(sub)==32
                for key,zz in sub.groupby(keys):
                    stamp=dict(zip(keys,key))
                    band=src[stamp['db'],stamp['spectrum']]
                    raw=p.weighted(band,spec,[a,t])
                    assert p.sha_bytes(raw)==digest.pop(key)
                    budget['waveforms']+=1
                    fill(stamp,np.concatenate([H,raw[None]]),spec[:,h],ref,groups.pop(key),{z.method:z for z in zz.itertuples(index=False)})
        assert not groups and not digest
        print('verified',name,b,len(log),peakerr,rawerr,gaperr,flush=True)
for i in range(6):gather(i)

assert not check_rows and budget['waveforms']==1584
g=pd.DataFrame(log)
assert not g.duplicated(keys+['mode','catalog']).any()
g['area']=np.where(g.spectrum.eq('W'),'W','color')
g['other_inside']=(g.possible==2)&(g.neighbor_within==1)
g.to_csv(out/'nearest.csv.gz',index=False,float_format='%.11g',lineterminator='\n',compression={'method':'gzip','mtime':0})
r=pd.read_csv(D/'resstats'/'matched_references.csv')
t=r[r.both.eq(True)&r.area.eq('color')][keys+['mode','event','evidence']]
assert len(t)==1090+6538
sets=t.merge(g[g.catalog=='M'],on=keys+['mode'],validate='1:1')
assert len(sets)==len(t)
sample=pd.read_csv(D/'resstats'/'switches.csv')
ind=['batch','holdout','db','spectrum','mode']
examples=sample[ind].merge(g[(g.uid==2)&(g.dataset=='field')&g.catalog.isin(['M','MU'])],on=ind,how='left')
save(examples,'neighbors_repeat')
def summarize(g,tags):
    a=g[g.nearest.notna()].copy()
    ans=[]
    for k,b in a.groupby(tags):
        for mode in ('original','raw'):
            y=b[mode+'_delta'];de=b[mode+'_drop_neighbor'];ds=b[mode+'_drop_selected']
            z=b[mode+'_changed']
            ans.append(dict(zip(tags,k),source=mode,n=len(b),parents=b.uid.nunique(),within=b.neighbor_within.sum(),
                gains=int((z==1).sum()),losses=int((z==-1).sum()),higher=int((y>1.e-9).sum()),
                needed=int((de>0).sum()),needed_local=int((b[mode+'_local_neighbor']>0).sum()),
                selected_needed=int((ds>0).sum()),higher_needed=int(((y>1.e-9)&(de>0)).sum()),
                gained_needed=int(((z==1)&(de>0)).sum()),gained_needed_local=int(((z==1)&(b[mode+'_local_neighbor']>0)).sum()),
                mean_mac_change=y.mean(),median_mac_change=y.median(),mean_forecast_change=de.mean(),
                median_forecast_change=de.median(),both_needed=int(((de>0)&(ds>0)).sum())))
    return pd.DataFrame(ans)
save(summarize(g,['dataset','area','catalog']),'neighbor_summary')
save(summarize(sets,['dataset','event']),'shared_events')
save(summarize(sets,['dataset','event','other_inside']),'competition')
save(summarize(sets[sets.dataset.eq('field')],['case','event']),'layouts')
save(summarize(sets,['dataset','event','evidence']),'by_evidence')
# Descriptive event counts are never treated as independent trials.
meta=dict(supplement=sha(D/'resref'/'OK.json'),main=sha(D/'resstats'/'OK.json'),
     code=sha(Path(__file__)),design=sha(root/'NEIGHBOR_CHECK.md'),
     budget=dict(budget),paired=len(g),updates=0,network_calls=0,
     recheck=dict(original_mac=float(gaperr),raw_forecast=float(peakerr),raw_modal_mac=float(rawerr)),
     files={k.name:sha(k) for k in out.iterdir() if k.suffix in ['.csv','.txt','.gz']})
(out/'OK.json').write_text(json.dumps(meta,allow_nan=False,indent=1,sort_keys=True)+'\n')
print('Completed',len(g),dict(budget))
