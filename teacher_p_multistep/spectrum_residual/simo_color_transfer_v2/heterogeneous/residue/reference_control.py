"""Post-hoc noiseless-input control of frozen pole lists. No training, inference or selection."""
from pathlib import Path
import sys,json,hashlib
import pandas as pd
import numpy as np
from scipy.optimize import linear_sum_assignment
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
pairs=[('M','MU'),('MU','Wjoint'),('M','Wjoint'),('M','raw')]
sources=['original','held']
def vecs(H,modes):
    R,_,info=pf.fit(H,modes)
    U,w,_=pf.factors(R)
    assert (w[:,:,0]>0).all()
    return U[:,:,:,0],w[:,:,0],info
def inner(v,sh):
    return np.minimum(1,abs(np.einsum('krc,c->kr',v,sh.conjugate()))**2/(np.real(np.vdot(sh,sh))))
def score(H,dic,ref):
    u,sv,info=vecs(H,dic)
    q=np.stack([x['shape'] for x in ref])
    z=abs(np.einsum('ic,klc->kil',q.conj(),u))**2/np.sum(abs(q)**2,axis=1)[None,:,None]
    df=np.abs(np.subtract.outer([x['f'] for x in ref],[x['f'] for x in dic]))
    return np.minimum(z,1),sv,df
def upper(z,df):
    feasible=(df<=8)&(z>=.8)
    l,r=linear_sum_assignment(-feasible.astype(int))
    return int(feasible[l,r].sum())
def extract(H,dic,k,v):
    u,s,cond=vecs(H,dic)
    d=[abs(a['f']-dic[k]['f']) for j,a in enumerate(dic) if j!=k]
    return inner(u[:,[k],:],v)[:,0],cond['cond'],min(d,default=np.inf),cond['deficient']
def hit(o):return float(o>=.8)
def meancols(group,cols):
    return group[cols].mean()
tables=[];modes=[];exchanges=[];verify_count=0;replay_err=0.;closure=0.
def control(tag,H,ref,sets,observed):
    global verify_count,replay_err,closure
    lists={};align={};aa={};now={}
    for name in items:
        block=sets.get(name,[])
        dic=[dict(f=o.f,z=o.z) for o in block]
        assert [e.pole for e in block]==list(range(len(block)))
        mt={int(o.mode):o.pole for o in block if np.isfinite(o.mode)}
        assert p.pair(ref,dic,8)==mt,(tag,name)
        v,sv,df=score(H,dic,ref)
        lists[name],align[name],aa[name]=dic,mt,v
        delta=observed[name]
        assert len(dic)==delta.P and len(mt)==delta.paired and len(ref)==delta.R
        for k,j in mt.items():
            o=block[j]
            assert abs(o.fd-ref[k]['f'])<1e-5 and abs(o.zeta-ref[k]['z'])<1e-7
            if tag['dataset']=='field':
                err=abs(sv[1,j]/o.ref_s1-1)
                replay_err=max(replay_err,err)
                assert err<1.e-4,(tag,name,k,err)
                verify_count+=1
        for i,source in enumerate(sources):
            results=[v[i,k,j] for k,j in mt.items()]
            hits=sum(hit(x) for x in results)
            best=upper(v[i],df)
            assert hits<=best<=len(mt)
            denom=len(ref)+len(dic)
            tables.append(dict(tag,source=source,catalog=name,R=len(ref),P=len(dic),
                paired=len(mt),J=hits,Jfree=delta.J,Jupper=best,
                f1=2*hits/denom,upper=2*best/denom,soft=2*sum(results)/denom,
                actual=delta.f1,actual_soft=delta.soft,
                gap=2*(best-hits)/denom))
        for k,x in enumerate(ref):
            j=mt.get(k)
            ids=np.where(df[k]<=8)[0]
            for i,source in enumerate(sources):
                good=ids[np.argmax(v[i,k,ids])] if len(ids) else None
                modes.append(dict(tag,mode=k,fd=x['f'],source=source,catalog=name,
                    pole=j,possible=len(ids),matched_f=dic[j]['f'] if j is not None else None,
                    mac=v[i,k,j] if j is not None else None,
                    matched_z=dic[j]['z'] if j is not None else None,
                    actual_mac=block[j].mac if j is not None else None,
                    same_fit=block[j].rmac if j is not None else None,
                    best=good,best_f=dic[good]['f'] if good is not None else None,
                    best_z=dic[good]['z'] if good is not None else None,
                    best_mac=v[i,k,good] if good is not None else None))
    if tag['spectrum']=='W':
        assert lists['M']==lists['MU']
        return
    B,A=lists['MU'],lists['M']
    for k in sorted(align['MU'].keys() & align['M'].keys()):
        jb=align['MU'][k];ja=align['M'][k];s=ref[k]['shape']
        bb=aa['MU'][:,k,jb];ab,ca,ga,ra=extract(H,[*B[:jb],A[ja],*B[jb+1:]],jb,s)
        aa1=aa['M'][:,k,ja];ba,cb,gb,rb=extract(H,[*A[:ja],B[jb],*A[ja+1:]],ja,s)
        sole_b=extract(H,[B[jb]],0,s)[0];sole_a=extract(H,[A[ja]],0,s)[0]
        first=(ab-bb+aa1-ba)*.5
        rest=(ba-bb+aa1-ab)*.5
        closure=max(closure,np.max(abs(aa1-bb-first-rest)))
        a=sets['M'][ja];b=sets['MU'][jb]
        for j,source in enumerate(sources):
            exchanges.append(dict(tag,fd=ref[k]['f'],mode=k,source=source,
                 f_mu=B[jb]['f'],f_m=A[ja]['f'],z_mu=B[jb]['z'],z_m=A[ja]['z'],
                 bb=bb[j],ab=ab[j],ba=ba[j],aa=aa1[j],mac_delta=aa1[j]-bb[j],
                 selected=first[j],neighbors=rest[j],isolated_b=sole_b[j],isolated_a=sole_a[j],
                 isolated_delta=sole_a[j]-sole_b[j],interaction=aa1[j]-ba[j]-ab[j]+bb[j],
                 changed=int(hit(aa1[j])-hit(bb[j])),actual=int(a.pass_joint)-int(b.pass_joint),
                 ambiguous=int(max(a.possible,b.possible)>1),actual_delta=a.mac-b.mac,
                 max_condition=max(ca,cb),gap=min(ga,gb),deficient=int(bool(ra+rb))))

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
            for a,t,h in (p.folds if cell<0 else p.folds[:1]):
                H=np.stack([p.weighted(X,spec,[a,t]),p.weighted(X,spec,[h])])
                ref=p.detect(H[1]) if tgt is None else tgt
                if cell<0:
                    # Applying the reference's own poles to the same trace should recover each reference shape.
                    vv,_,_=score(H,ref,ref)
                    assert np.all(np.diag(vv[1])>1-1e-9)
                sub=met[(met.cell==cell)&(met.holdout==h)]
                assert len(sub)==32
                for key,zz in sub.groupby(keys):
                    stamp=dict(zip(keys,key))
                    control(stamp,H,ref,groups.pop(key),{z.method:z for z in zz.itertuples(index=False)})
        assert not groups
        print('verified',name,b,len(tables),len(exchanges),replay_err,flush=True)
for i in range(6):gather(i)
assert closure<1.e-11
g=pd.DataFrame(tables);r=pd.DataFrame(modes);f=pd.DataFrame(exchanges)
assert len(g)==6336*2 and len(f)==(6538+1090)*2
for x in [g,r,f]:x['area']=np.where(x.spectrum.eq('W'),'W','color')
save(g,'input_control')
save(r,'reference_shapes')
save(f,'selected_neighbor')
examples=pd.read_csv(D/'resstats'/'switches.csv')
examples=examples[examples.batch.ne('T')]
subset=['batch','holdout','db','spectrum','mode']
def trace(x):
    return examples[subset].merge(x[(x.dataset=='field')&(x['case']=='M4')],on=subset,how='left',validate='1:m')
show=trace(r[r.catalog.isin(['M','MU'])])
assert len(show)==64
save(show,'repeat_shapes')
save(trace(f),'repeat_exchange')
# Exact decomposition across fixed original and held reference waveforms using the two precommitted catalogs.
rng=np.random.default_rng(278101)
w=np.zeros((4000,144))
for j in range(3):
    for cell in range(8):
        ix=48*j+8*np.arange(6)+cell
        w[:,ix]=rng.multinomial(6,[1/6]*6,size=len(w))
def interval(df,tags,cols):
    ans=[]
    for ix,z in df.groupby(tags):
        group=dict(zip(tags,ix))
        v=z.groupby('uid')[cols].mean()
        if group['dataset']=='sim':
            q=w[:,v.index.values];den=q.sum(axis=1)
            draws=q[den>0]@v.to_numpy()/den[den>0,None]
        for j,n in enumerate(cols):
            a,b=np.quantile(draws[:,j],[.025,.975]) if group['dataset']=='sim' else (None,None)
            ans.append(dict(group,metric=n,n=v.shape[0],rows=len(z),mean=v[n].mean(),lo=a,hi=b))
    return pd.DataFrame(ans)
ind=['dataset','area','source','method','base']
delta=[]
for method,base in pairs:
    cols=['f1','soft','upper','gap','actual','actual_soft']
    a,b=[g[g.catalog.eq(m)].set_index(keys+['area','source'])[cols] for m in (method,base)]
    diff=(a-b).reset_index().assign(method=method,base=base)
    diff['remainder']=diff.actual-diff.f1
    delta.append(diff)
dg=pd.concat(delta)
save(interval(dg,ind,cols+['remainder']),'input_differences')
save(dg[dg.dataset=='field'].groupby(ind+['case'])[cols+['remainder']].mean().reset_index(),'input_layout')
save(g.groupby(['dataset','area','source','catalog'])[cols].mean().reset_index(),'input_means')
for col in ['mac_delta','selected','neighbors','isolated_delta','interaction']:
    f[col+'_abs']=f[col].abs()
fd=['mac_delta','selected','neighbors','isolated_delta','interaction',
    'mac_delta_abs','selected_abs','neighbors_abs','isolated_delta_abs','interaction_abs']
save(interval(f,['dataset','source'],fd),'exchange_summary')
f['event']=f.actual.map({1:'gain',0:'unchanged',-1:'loss'})
save(f.groupby(['dataset','source','event','ambiguous'])[fd+['actual_delta','bb','aa','changed']].agg('mean').reset_index(),'exchange_events')
save(f.groupby(['dataset','source','event','ambiguous','changed']).size().rename('n').reset_index(),'exchange_counts')
save(f.groupby(['dataset','source','event'])[fd+['actual_delta','bb','aa','changed']].mean().reset_index(),'all_events')
save(f[f['case']=='M4'].groupby(['dataset','source','event'])[fd+['actual_delta','bb','aa','changed']].mean().reset_index(),'m4_events')
def controls(x):
    return dict(rows=len(x),deficient=int(x.deficient.sum()),ill=int((x.max_condition>1e8).sum()),gap_under4=int((x.gap<4).sum()),
                high=float(x.max_condition.max()),min_gap=float(x.gap.min()))
meta=dict(source=sha(D/'resstats'/'OK.json'),updates=0,network_calls=0,closure=float(closure),
          groups=len(g),refs=len(r),both=len(f),field_check=verify_count,max_relative_s1=float(replay_err),
          geometry=controls(f),code=sha(Path(__file__)),plan=sha(root/'REFERENCE_CHECK.md'),
          files={k.name:sha(k) for k in out.iterdir() if k.suffix in ['.csv','.txt']})
(out/'OK.json').write_text(json.dumps(meta,allow_nan=False,indent=1,sort_keys=True)+'\n')
print('Finished reference-only checks',meta['geometry'])
