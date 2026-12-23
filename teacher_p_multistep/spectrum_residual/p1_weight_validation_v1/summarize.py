"""Verify and summarize the prospectively locked confirmation, without P1 calls."""
from common_w import *
from size import arrays,design
from scipy.stats import beta
from collections import defaultdict,Counter
import matplotlib.pyplot as plt
D=dest('summary')
dev=dest('DEV')
meta=verify(dev)
size=read(dev/'design.json')
assert meta['code']==source()==size['code']
fresh=design(dev)
assert all(size[k]==fresh[k] for k in ('confirm_null','confirm_positive','nominal_required'))
n=size['confirm_positive'];n0=size['confirm_null']
assert 1024<=n<=1536 and n%128==0 and n0==512
ps=[];psd=[];sources={};rows_by_core={'H':[],'S':[]};budget=0
for i in range(16):
    part=f'C{i:02d}';d=dest(part);info=verify(d)
    r=read(d/'freeze.json')
    assert info['part']==part and r['design']==sha(dev/'design.json')
    assert r['teacher']==TEACHER and r['split']==272102 and info['code']==source()==r['code']
    assert r['waves']==sha(d/'observations.npz') and r['parents']==sha(d/'parents.json')
    p=read(d/'parents.json');ps.extend(p)
    assert r['nfe']==4*len(p) and info['updates']==0
    budget+=r['nfe'];psd.extend(rows(d/'psd.csv'));sources[part]=sha(d/'OK.json')
    with np.load(d/'observations.npz') as u:
        assert [a['id'] for a in p]==u['ids'].tolist()
        for j,x in enumerate(u['clean']):
            assert hashlib.sha256(x.tobytes()).hexdigest()==p[j]['clean']
        for spec in 'DL':
            k=u[spec+'k'];kh=u[spec+'hat']
            assert np.isfinite(kh).all() and (kh>0).all()
            for rep in '01':
                y=u[spec+rep+'y'];v=u[spec+rep+'P1']
                assert y.shape==v.shape==(len(p),2048) and np.isfinite(y).all() and np.isfinite(v).all()
    for core in 'HS':
        dat=rows(d/f'scores_{core}.csv')
        assert len(dat)==12*len(p) and all(q['core']==core for q in dat)
        rows_by_core[core].extend(dat)
unique(ps,read(dev/'parents.json'))
assert Counter(p['stratum'] for p in ps)=={1:n//4,2:n//4,3:n//4,4:n//4,5:n0}
assert budget==(n+n0)*4
tab(D/'parents.csv',[dict(id=p['id'],tier=p['stratum'],branch=p['branch'],order=p['order'],geometry=p['geometry'],clean=p['clean'],removed_hz=p.get('removed_hz')) for p in ps])
index=lambda r:(r['id'],r['spectrum'],int(r['rep']),r['rule'])
readouts={c:{index(r):r for r in data} for c,data in rows_by_core.items()}
assert set(readouts['H'])==set(readouts['S'])
def ids(r):return set(int(v) for v in r['targets'].split('|') if v!='')
for c,d in readouts.items():
    for key,r in d.items():
        assert abs(float(r['f1'])-2*int(r['hits'])/(int(r['reported'])+int(r['n_eligible'])))<1e-14
        assert len(ids(r))==int(r['hits'])==int(r['strong_hit'])+int(r['weak_hit'])==int(r['reported'])-int(r['extras'])
        ref=d[key[:-1]+('R00',)]
        assert (ref['frf'],ref['mse'])==(r['frf'],r['mse'])
        r['added']='|'.join(map(str,sorted(ids(r)-ids(ref))))
        r['lost']='|'.join(map(str,sorted(ids(ref)-ids(r))))
    tab(D/f'scores_{c}.csv',rows_by_core[c])
flips=[]
for k,r in readouts['H'].items():
    t=readouts['S'][k]
    flips.append(dict(id=k[0],noise=k[1],rep=k[2],rule=k[3],st=int(r['st']),matches=int(ids(r)!=ids(t)),
        extras=int(r['extras']!=t['extras']),window=int(r['nullwin']!=t['nullwin'])))
tab(D/'kernel.csv',flips)
counts={}
for group in ['positive','null']:
    counts[group]={}
    for rule in arm:
        v=[r for r in flips if r['rule']==rule and (r['st']==5)==(group=='null')]
        counts[group][rule]={k:sum(r[k] for r in v) for k in ('matches','extras','window')}
qual=[]
for spec in 'DL':
    g=[r for r in psd if r['spectrum']==spec and r['st']!='5']
    assert len(g)==n
    qual.append(dict(noise=spec,n=n,median_line_abs_db=np.median([float(r['mad_db']) for r in g]),
        mean_rmse_db=np.mean([float(r['rmse_db']) for r in g]),median_p95_abs_db=np.median([float(r['p95_db']) for r in g]),
        floor=sum(int(r['floor_lines']) for r in g)))
tab(D/'spectral_error.csv',qual)
def null_panel(c):
    d=readouts[c]
    null=[p['id'] for p in ps if p['stratum']==5]
    def window(i,rule):
        return {(s,j) for s in 'DL' for j in (0,1) if int(d[i,s,j,rule]['nullwin'])}
    base=[window(i,'R00') for i in null]
    ans=[]
    for rule in arm:
        cur=[window(i,rule) for i in null]
        add=sum(int(bool(x-y)) for x,y in zip(cur,base))
        ans.append(dict(core=c,rule=rule,parents=n0,records=4*n0,parent_any=sum(bool(x) for x in cur),
            window_records=sum(len(x) for x in cur),shared=sum(len(x&y) for x,y in zip(cur,base)),
            extra_window_records=sum(len(x-y) for x,y in zip(cur,base)),new_parents=add,
            new_upper=beta.ppf(.975,add+1,n0-add) if add<n0 else 1.,
            all_extras=sum(int(r['extras']) for r in d.values() if r['st']=='5' and r['rule']==rule)))
    return ans
nulls=null_panel('H')+null_panel('S')
tab(D/'removed.csv',nulls)
# Parent resampling uses the same draws for every spectrum, reader and core.
results=[];contrasts=[];byparent=[]
def bootstrap(z,tiers):
    rng=np.random.default_rng(272106)
    B=np.zeros((10000,len(z)),dtype=np.float64)
    for i in tiers:
        jj=np.flatnonzero(z==i)
        assert len(jj)==n//4
        B[:,jj]=rng.multinomial(len(jj),np.full(len(jj),1./len(jj)),len(B))
    return B
def metrics(a):
    return np.stack([a[x] for x in ['f1','hits','strong_hit','weak_hit','near_pairs_both','extras','duplicate_near_truth','n_eligible','strong_eligible','weak_eligible','near_pairs']],axis=1)
def ratio(s):
    res=s[:,:7].copy()
    with np.errstate(divide='ignore',invalid='ignore'):
        res[:,1:5]/=s[:,7:11]
    return res
def emit(row,data):
    for j,k in enumerate(['f1','recall','strong','weak','near','extras','duplicate']):
        v=data[:,j]
        if not np.isfinite(v[0]):
            row[k]=row[k+'_lo']=row[k+'_hi']=None
            continue
        row[k]=v[0]
        good=v[1:][np.isfinite(v[1:])]
        row[k+'_lo'],row[k+'_hi']=np.quantile(good,[.025,.975])
    return row
def subgroup(core,scope,arr,M):
    ids1,st,A=arr
    terms={}
    assert all(st<5)
    size1=len(st)
    select=set(ids1)
    specs='DL' if scope not in ('D','L') else scope
    valid=[r for r in rows_by_core[core] if r['id'] in select and r['spectrum'] in specs]
    for rule in arm:
        cells=[r for r in valid if r['rule']==rule]
        p=metrics(A[rule])
        C=np.r_[p.mean(0,keepdims=True),M@p/size1]
        terms[rule]=ratio(C)
        rec=dict(core=core,scope=scope,rule=rule,parents=size1,records=len(cells))
        r=emit(dict(rec),terms[rule])
        for k in ['hits','n_eligible','strong_hit','strong_eligible','weak_hit','weak_eligible','near_pairs_both','near_pairs','reported']:
            r[k]=sum(int(x[k]) for x in cells)
        r['extra_n']=sum(int(x['extras']) for x in cells)
        r['mse']=np.mean([float(t['mse']) for t in cells])
        r['frf']=np.mean([float(t['frf']) for t in cells])
        results.append(r)
        if rule=='R00':continue
        row=emit(dict(rec),terms[rule]-terms['R00'])
        for k in ['added','lost']:
            row[k]=sum(len(x[k].split('|')) if x[k] else 0 for x in cells)
        v=A[rule]['hits']-A['R00']['hits']
        row['net']=row['added']-row['lost']
        assert abs(row['net']-v.mean()*len(cells))<1e-7
        row['net_lo'],row['net_hi']=np.quantile((M@v)*len(cells)/size1,[.025,.975])
        df=A[rule]['f1']-A['R00']['f1']
        row.update(better=int((df>1e-12).sum()),worse=int((df< -1e-12).sum()),same=int((abs(df)<=1e-12).sum()))
        contrasts.append(row)
        if scope=='DL':
            for i,pid in enumerate(ids1):
                byparent.append(dict(core=core,rule=rule,id=pid,st=st[i],**{k:A[rule][k][i]-A['R00'][k][i] for k in ['f1','hits','strong_hit','weak_hit','near_pairs_both','extras']}))
for scope in ['DL','D','L',1,2,3,4]:
    M=None
    for core in 'HS':
        cells=[r for r in rows_by_core[core] if r['st']!='5' and (scope=='DL' or r['spectrum']==scope or int(r['st'])==scope)]
        arr=arrays(cells)
        if M is None:
            M=bootstrap(arr[1],sorted(set(arr[1])));ids0=arr[0]
        assert ids0==arr[0]
        subgroup(core,scope,arr,M)
tab(D/'metrics.csv',results);tab(D/'paired.csv',contrasts);tab(D/'parents_paired.csv',byparent)
def gate(x):
    q=next(r for r in nulls if r['core']==x['core'] and r['rule']==x['rule'])
    return dict(f1=x['f1_lo']>0,net=x['net']>0,strong=x['strong_lo']>-.005,near=x['near_lo']>-.02,
                extras=x['extras']<=0 and x['extras_hi']<.01,nullwin=q['new_upper']<.01)
gates={x['core']+'_'+x['rule']:gate(x) for x in contrasts if x['scope']=='DL'}
go=all(all(q.values()) for q in gates.values())
fig,ax=plt.subplots(1,4,figsize=(15,4.9),layout='constrained')
for a,k,title,unit in zip(ax,['f1','strong','near','extras'],['All-mode F1 (pp)','Strong recall (pp)','Close pair recall (pp)','Unmatched per 100'],[100]*4):
    a.axvline(0,color='0.6',lw=.9)
    for j,sc in enumerate(['DL','D','L',1,2,3,4]):
        for rule,c,offset in [('WK','#006680',-.12),('WE','#b74c1a',.12)]:
            x=next(r for r in contrasts if r['core']=='H' and r['rule']==rule and r['scope']==sc)
            if x[k] is None:continue
            a.plot([x[k+'_lo']*unit,x[k+'_hi']*unit],[j+offset]*2,c=c,lw=1.25)
            a.scatter([x[k]*unit],[j+offset],color=c,s=20,label=rule if j==0 else None)
    a.set_yticks(range(7),['Both','D','L','1-2','Separated','Close','7-10']);a.invert_yaxis()
    a.grid(axis='x',alpha=.15);a.set_title(title)
ax[0].legend()
fig.suptitle('Change from R00 on identical P1 records, 95% paired intervals')
fig.savefig(D/'contrast.png',dpi=148)
save(D/'brief.json',dict(n=n,n0=n0,go=go,gates=gates,flips=counts,noise=qual,nulls=nulls,
    means=[t for t in results if t['scope']=='DL'],diff=[t for t in contrasts if t['core']=='H' or t['scope']=='DL']))
write_ok(D,source=sources,nfe=budget,dev_nfe=meta['nfe'],updates=0,design=sha(dev/'design.json'),seed=272106,
          code=source(),aggregate=sha(Path(__file__)),go=go)
print('P1W complete',n,n0,go,gates,flush=True)
