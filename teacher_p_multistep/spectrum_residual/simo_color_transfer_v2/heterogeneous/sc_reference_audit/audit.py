"""Read-only full-denominator ledger. No inference, raw waveforms, or fitting."""
import hashlib, json, os
from pathlib import Path
from collections import defaultdict, Counter
from types import SimpleNamespace
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

SC=Path('../sc_joint_ema')
OLD=Path('../mc_pole_support')
OUT=Path('results')
PARTS=['T0','T1']+['F'+str(i) for i in range(4)]+[f'Q{i:02d}' for i in range(12)]
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p): return json.loads(p.read_text())
def load(d,k): return pd.read_csv(d/(k+'.csv.gz'),low_memory=False)
def save(k,x,compress=False):
    name=k+'.csv'+('.gz' if compress else '')
    pd.DataFrame(x).to_csv(OUT/name,index=False,float_format='%.15g',
        compression=dict(method='gzip',mtime=0,compresslevel=5) if compress else None)

def check():
    s=read(SC/'MANIFEST.json')
    cfg=read(SC/'INPUTS.json')
    assert cfg['head_seeds']==[294101,294102] and cfg['step']==512 and cfg['bootstrap']==[298021,4000]
    assert set(PARTS)=={k for k in cfg['parts'] if not k.startswith('S')}
    inputs={}
    def verify(p,h):
        assert sha(p)==h,p
        inputs[str(p)]=h
    for p in (SC/'MANIFEST.json',OLD/'MANIFEST.json'): verify(p,sha(p))
    for k,h in s['code'].items(): verify(SC/k,h)
    for k,h in s['summary'].items(): verify(SC/'summary'/k,h)
    for part in PARTS:
        d=SC/'artifacts'/part
        verify(d/'OK.json',s['blocks'][part]['sha256'])
        meta=read(d/'OK.json')
        assert meta['updates']==0
        for k,h in meta['code'].items(): verify(SC/k,h)
        for k,h in meta['files'].items(): verify(d/k,h)
        if part[0]!='Q':
            p=OLD/'artifacts'/part
            verify(p/'OK.json',read(OLD/'MANIFEST.json')['blocks'][part])
            for k,h in read(p/'OK.json')['files'].items():
                if k.endswith('/complex.npz'): verify(p/k,h)
    (OUT/'inputs.json').write_text(json.dumps(inputs,sort_keys=True,indent=2)+'\n')

def pair(a,b,tol):
    df=abs(np.subtract.outer(a,b))
    return {int(i):int(j) for i,j in zip(*linear_sum_assignment(np.where(df<=tol,df,1e6))) if df[i,j]<=tol}

def shape(r,v):
    mac=abs(np.vdot(r,v))**2/(np.vdot(r,r)*np.vdot(v,v)).real
    r=r/np.linalg.norm(r)
    v=v/np.linalg.norm(v)
    v=v*np.exp(-1j*np.angle(np.vdot(r,v)))
    ix=np.argsort(abs(r))
    z={}
    for key,i in [('node',ix[0]),('peak',ix[-1])]:
        z[key+'_complex']=abs(v[i]-r[i])
        z[key+'_amp']=abs(v[i])-abs(r[i])
        z[key+'_phase']=abs(np.angle(v[i]*r[i].conj())) if min(abs(r[i]),abs(v[i]))>1e-6*max(abs(r)) else np.nan
    return mac,z

def index(x,keys):
    out=defaultdict(dict)
    for r in x.itertuples(index=False):
        t=tuple(getattr(r,k) for k in keys)
        assert t[-1] not in out[t[:-1]]
        out[t[:-1]][t[-1]]=r
    return out

def endpoint(s,p,r,z,key,raw,tol):
    assert list(sorted(p))==list(range(s.P)) and list(sorted(r))==list(range(s.R))
    f=z[key+s.method+'_p'].reshape(-1,2)[:,0]
    assert len(f)==s.P and s.P+s.R>0
    assert all(abs(v.hz-f[j])<1e-8 for j,v in p.items())
    assert {(i,a.j,a.hit) for i,a in r.items() if pd.notna(a.j)}=={(a.ref,j,a.hit) for j,a in p.items() if pd.notna(a.ref)}
    e={j for j,a in p.items() if pd.isna(a.ref)}
    assert s.unmatched==len(e) and s.P-len(e)==s.paired==s.J+s.rejected
    assert s.J==sum(a.hit for a in r.values())==sum(a.hit for a in p.values())
    assert abs(2*s.J/(s.P+s.R)-s.f1)<1e-11
    links=pair(raw,f,tol)
    new=set(p)-set(links.values())
    assert new=={i for i,a in p.items() if a.new}
    assert (len(new),len(raw)-len(links),len(e&new))==(s.add,s.remove,s.extra)
    return SimpleNamespace(s=s,f=f,p=p,r=r,e=e,x=e&new,D=s.P+s.R)

def fixed(tag,t,i,table,end,j,z,key,V,store):
    a,b=table+'W',table+'U'
    assert pd.notna(getattr(t,a))==pd.notna(j)==pd.notna(getattr(t,b))
    if pd.isna(j): return 0.
    j=int(j)
    sep=np.delete(abs(end.f-end.f[j]),j)
    dist=sep.min()/(.25 if tag['panel']=='F' else 4) if len(sep) else np.inf
    row=dict(tag,ref=i,table=table,eligible=t.eligible,safe=t.safe,competition=t.competition,
             isolated=int(t.safe and not t.competition),distance=dist if len(sep) else np.nan,
             band='alone' if not len(sep) else 'near' if dist<2 else 'middle' if dist<=5 else 'far')
    for col,src,side in [(a,'Ws','B'),(b,'ST'+str(tag['seed']),'U')]:
        v=z[key+end.s.method+'@'+src+'_V'][j]
        mac,vals=shape(V[i],v)
        assert abs(mac-getattr(t,col))<1e-10 and (mac>=.8)==getattr(t,col+'hit')
        if src==end.s.method:
            assert abs(mac-end.r[i].mac)<1e-10
            for k,val in vals.items():
                old=getattr(end.r[i],k,np.nan)
                assert (np.isnan(val) and pd.isna(old)) or abs(val-old)<1e-10,(k,val,old)
        row[side]=mac
        for k,val in vals.items(): row[side+'_'+k]=val
    h0,h1=getattr(t,a+'hit'),getattr(t,b+'hit')
    row.update(delta=row['U']-row['B'],state=['reject','gain','loss','pass'][2*h0+h1],
               pp=100*(h1-h0)/end.D)
    store['fixed'].append(row)
    return row['pp']

FLOW=['born','to_free','persist','gone','to_paired']
CATS=['entry','switch','same']
def compare(tag,B,U,tol,store,T,cells,z,key,V):
    s,u=B.s,U.s
    assert s.R==u.R
    k=100*(1/B.D+1/U.D)
    v=100*(s.J+u.J)/(B.D*U.D)
    pairs=pair(B.f,U.f,tol)
    back={j:i for i,j in pairs.items()}
    flows=Counter()
    for i,j in list(pairs.items())+[(i,None) for i in B.p if i not in pairs]+[(None,j) for j in U.p if j not in back]:
        if i not in B.e and j not in U.e: continue
        if j in U.e: state='born' if i is None else 'persist' if i in B.e else 'to_free'
        else: state='gone' if j is None else 'to_paired'
        flows[state]+=1
        store['flows'].append(dict(tag,b=i,u=j,state=state,bHz=None if i is None else B.f[i],
            uHz=None if j is None else U.f[j],bExtra=int(i in B.x),uExtra=int(j in U.x),
            pp=v*(int(i in B.e)-int(j in U.e))))
    assert len(U.e)==flows['born']+flows['to_free']+flows['persist']
    assert len(B.e)==flows['gone']+flows['to_paired']+flows['persist']
    both=sum(i in B.x and j in U.x for i,j in pairs.items())
    d=dict(tag,base=s.method,method=u.method,R=s.R,k=k,v=v,baseF=100*s.f1,endF=100*u.f1,
           total=100*(u.f1-s.f1),hits=k*(u.J-s.J),size=-v*(u.P-s.P),free=-v*(len(U.e)-len(B.e)),
           common=both,onlyB=len(B.x)-both,onlyU=len(U.x)-both,
           dE=len(U.e)-len(B.e),forecastB=s.forecast,forecastU=u.forecast)
    for name,e in [('B',B),('U',U)]:
        d.update({name+x:getattr(e.s,x) for x in ['P','J','paired','unmatched','extra','weak','weak_joint']})
    d.update({x:flows[x] for x in FLOW})
    for c in CATS+['G','N','ambiguous','clear_same','clear_switch','input']: d[c]=0.
    for i,a in B.r.items():
        b=U.r[i]
        assert a.hz==b.hz
        m,n=int(pd.notna(a.j)),int(pd.notna(b.j))
        same=bool(m and n and pairs.get(a.j)==b.j)
        unique=bool(same and sum(abs(U.f-B.f[int(a.j)])<=tol)==1 and sum(abs(B.f-U.f[int(b.j)])<=tol)==1)
        cat=('same' if same else 'switch') if m and n else 'entry' if m+n else 'missing'
        cost=k*(b.hit-a.hit)-v*(n-m)
        if cat!='missing': d[cat]+=cost
        weak=int(tag['panel']=='Q' and a.weak==1)
        if tag['panel']=='Q': assert (a.weak==1)==(b.weak==1)
        d['G' if weak else 'N']+=cost
        row=dict(tag,ref=i,hz=a.hz,weak=weak,b=a.j,u=b.j,hB=a.hit,hU=b.hit,
                 macB=a.mac,macU=b.mac,category=cat,pp=cost,unique=int(unique),
                 bHz=B.f[int(a.j)] if m else None,uHz=U.f[int(b.j)] if n else None)
        if T is not None:
            t=T[i]
            assert (same,unique,a.hit,b.hit)==(t.same,t.eligible,t.WWhit,t.UUhit)
            assert (t.w==a.j or (not m and pd.isna(t.w))) and (t.u==b.j or (not n and pd.isna(t.u)))
            row.update(competition=t.competition,safe=t.safe)
            for table,end,j in [('W',B,a.j),('U',U,b.j)]:
                d['input']+=fixed(tag,t,i,table,end,j,z,key,V,store)
            if m and n:
                ambiguous=t.competition or not t.safe or (same and not unique) or (not same and
                    (sum(abs(U.f-B.f[int(a.j)])<=tol)>1 or sum(abs(B.f-U.f[int(b.j)])<=tol)>1))
                row['unresolved']=int(ambiguous)
                d['ambiguous' if ambiguous else 'clear_'+cat]+=cost
        store['references'].append(row)
    if T is not None:
        assert len(T)==s.R
        for c,r in cells.items():
            e=B if c[0]=='W' else U
            assert (r.P,r.R,r.J)==(e.s.P,s.R,sum(getattr(x,c+'hit') for x in T.values()))
            assert abs(r.f1-2*r.J/e.D)<1e-11
            d[c]=100*r.f1
        d['table']=(d['UW']-d['WW']+d['UU']-d['WU'])/2
        assert abs(d['input']+d['table']-d['total'])<1e-8
    else: d['input']=np.nan
    d.update(GE=d['G']+d['free'],GN=d['G']+d['N'])
    assert abs(d['total']-d['free']-sum(d[x] for x in CATS))<1e-8
    store['folds'].append(d)
def blocks(part,store):
    root=SC/'artifacts'/part
    sim=part.startswith('Q')
    tol=.5 if part.startswith('F') else 8.
    for path in sorted(root.iterdir()):
        if not path.is_dir():continue
        g=load(path,'scores')
        g=g[(g.archive==0)&(g.gate==3)]
        key=['case','holdout']
        S=index(g,key+['method'])
        P=index(load(path,'poles'),key+['method','j'])
        R=index(load(path,'reference'),key+['method','ref'])
        if not sim:
            def single(name):
                q=load(path,name)
                return q[q.family=='single'].copy()
            T=index(single('targets'),key+['seed','ref'])
            C=index(single('cells'),key+['seed','cell'])
            x=single('blocks')
            x['panel']=part[0]
            x['uid']=int(path.name)
            store['edits'].append(x)
            old=np.load(OLD/'artifacts'/part/path.name/'complex.npz')
        with np.load(path/'vectors.npz') as z:
            for (case,h),s in S.items():
                pre=f'{case}_{h}_'
                live=not sim and s['Ws'].spectrum!='W'
                # Keep only the arrays needed in this fold, never H1.
                bank={k:z[k] for k in z.files if k.startswith(pre) and k.endswith(('_p','_V'))}
                raw=bank[pre+'raw_p'].reshape(-1,2)[:,0]
                V=None if not live else old[pre+'held_v']
                ref=None if not live else old[pre+'held_p'][:,0]
                e={}
                probe=s['Ws'].kind=='Probe'
                choices=[('Ws','ST',0),('Ws','ST',1)]
                if probe: choices+=[('raw','ST',0),('raw','ST',1),('raw','Ws',-1)]
                elif sim: choices+=[('Ws','SA',0),('Ws','SA',1)]
                for base,model,seed in choices:
                    m=model+str(seed) if seed>=0 else model
                    tag={k:getattr(s[m],k) for k in ['panel','uid','site','cluster','case','holdout','batch','spectrum','kind','cal','db']}
                    assert tag['uid']==int(path.name)
                    assert (tag['db'],tag['cal'])==((30,'L16') if probe else (5,'L4'))
                    tag.update(seed=seed,contrast=model+'-'+base,fid=len(store['folds']))
                    for name in (base,m):
                        if name in e:continue
                        a=e[name]=endpoint(s[name],P[case,h,name],R[case,h,name],bank,pre,raw,tol)
                        if live:
                            assert len(ref)==len(a.r)
                            assert pair(ref,a.f,tol)=={i:r.j for i,r in a.r.items() if pd.notna(r.j)}
                    compare(tag,e[base],e[m],tol,store,T[case,h,seed] if live else None,
                            C[case,h,seed] if live else None,bank,pre,V)
        if not sim:old.close()
    print(part,len(store['folds']),flush=True)

def interventions(x,f):
    keys=['panel','uid','case','holdout','seed','ref','pole','source']
    assert not x.duplicated(keys+['op']).any()
    full=x[(x.op=='g111')&(x.pole=='W') | (x.op=='g000')&(x.pole=='U')].copy()
    keys2=keys[:-1]
    t=f[f.eligible==1].rename(columns={'table':'pole'})
    full=full.merge(t[keys2+['fid','B','U','delta','state','isolated','band']].rename(columns={'band':'nearest'}),on=keys2,validate='many_to_one')
    assert len(full)==2*len(t)
    assert np.max(abs(full.mac-np.where(full.source=='W',full.B,full.U)))<1e-10
    save('geometry',full,True)
    for c in ['sigma','gap','vif','valid','rank_loss']:
        f[c]=f.set_index(['fid','ref','table']).index.map(full.groupby(['fid','ref','pole'])[c].min() if c!='rank_loss' else full.groupby(['fid','ref','pole'])[c].max())
    a=x[x.op.str.contains(':')].copy()
    orig=x[x.op=='g000'][keys+['mac','valid']].rename(columns={'mac':'origin','valid':'ok'})
    a=a.merge(orig,on=keys,validate='many_to_one').merge(full[keys+['fid','state','isolated']],on=keys,validate='many_to_one')
    a['factor']=a.op.str[1]
    a['stable']=(a.valid==1)&(a.ok==1)
    a['change']=(a.mac-a.origin).where(a.stable)
    a['jump']=a.change.abs()
    a['flip']=((a.mac>=.8).astype(int)-(a.origin>=.8).astype(int)).where(a.stable)
    group=['panel','pole','source','factor','band','state','isolated']
    b=a.groupby(group+['fid','ref']).agg(n=('op','size'),usable=('change','count'),jump=('jump','mean'),
            change=('change','mean'),flip=('flip','mean')).reset_index()
    assert b.n.sum()==len(a)
    save('by_target',b,True)
    save('interventions',b.groupby(group).agg(targets=('fid','size'),rows=('n','sum'),valid=('usable','sum'),
          usable_targets=('jump','count'),jump=('jump','mean'),change=('change','mean'),flip=('flip','mean')).reset_index())

if __name__=='__main__':
    OUT.mkdir()
    check()
    print('Verified upstream inputs',flush=True)
    data=defaultdict(list)
    for part in PARTS: blocks(part,data)
    edits=pd.concat(data.pop('edits'),ignore_index=True)
    data={k:pd.DataFrame(a) for k,a in data.items()}
    interventions(edits,data['fixed'])
    for k,a in data.items():
        print(k,len(a),flush=True)
        save(k,a,True)
