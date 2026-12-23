"""Summarize disjoint white and colored panels. Unit = parent, not replicate, bin or pole."""
from lowband import *
import matplotlib.pyplot as plt
s=out/'summary'
s.mkdir()
co,digest=frozen()
count=Counter()
check=Counter()
inputs={}
def verify(tag,sim=True):
    p=out/tag;meta=m.read(p/'OK.json')
    for fn,h in meta['files'].items():assert m.sha(p/fn)==h
    inputs[tag]=m.sha(p/'OK.json')
    if sim:
        assert meta['teacher']==SHA and meta['law']==m.sha(m.base/'mechanical.py')
        if tag!='fit': assert meta['frozen']==digest
        count.update(meta['calls'])
    else:
        assert meta['NFE']==0
        check['frf_gap']=max(check['frf_gap'],meta['max_frf_gap'])
    return meta
dev=verify('fit');test=verify('white')
assert (dev['split'],test['split'])==(271601,271602)
ps=m.read(out/'white'/'parents.json')
clean_check(ps,known()+m.read(out/'fit'/'parents.json'))
ids=[p['id'] for p in ps];st=np.array([p['stratum'] for p in ps])
assert np.array_equal(st,np.repeat([1,2,3,4],32))
x=np.load(out/'white'/'inputs.npz')['x']
rng=np.random.default_rng(271607)
W=np.concatenate([rng.multinomial(32,np.ones(32)/32,10000) for _ in range(4)],1)/128
def ci(r,name,x):
    assert x.shape==(128,) and np.isfinite(x).all()
    r[name]=x.mean()
    r[name+'_lo'],r[name+'_hi']=np.quantile(W@x,[.025,.975])
def values(rs,k):
    assert [r['id'] for r in rs]==ids
    return np.array([float(r[k]) for r in rs])
ww=m.rows(out/'white'/'white.csv')
white=[]
for n in names:
    a=co['scales'][n]['alpha']
    sd=co['scales'][n]['sd']
    z=np.load(out/'white'/(n+'_pred.npz'))
    assert z['alpha']==a and z['sd']==sd
    c,g=z['cg'].T
    for b in dof:
        r=dict(level=n,band=b,alpha=a,sd=sd)
        rr=[q for q in ww if q['level']==n and q['band']==b]
        for k in ('risk','moment','mse'):
            v,t=[values([q for q in rr if q['method']==method],k) for method in ('P1','corrected')]
            for suffix,val in [('base',v),('new',t),('delta',t-v)]:ci(r,k+'_'+suffix,val)
            if b=='cal' and k=='risk':
                check['risk_identity']=max(check['risk_identity'],float(abs(t-v+2*a*c-a*a*g).max()))
                assert check['risk_identity']<1e-10
            if b=='cal' and k=='moment':
                assert np.allclose(c,v) and np.allclose(t,c-a*g)
            if b not in ('all','cal','below'):assert np.max(abs(t-v))<1e-9
        white.append(r)
m.table(s/'white.csv',white)
rs=[];mf=[];identities=[]
for n in 'DL':
    for rep in '01':
        for j in range(4):
            key=n+rep+str(j)
            a=verify(key)
            meta=verify('s'+key,False)
            assert meta['paired']==a['files']['waves.npz']
            assert a['alpha']==co['scales'][n]['alpha']
            for h in a['checks']:
                for k in ('leakage','drift_error','readout_error'):check[k]=max(check[k],h[k])
            sl=slice(32*j,32*(j+1))
            z=np.load(out/key/'waves.npz')
            assert z['ids'].tolist()==ids[sl] and np.array_equal(z['x'],x[sl])
            pp=m.read(out/key/'parents.json')
            for i,k in zip(pp,ps[sl],strict=True):
                # Retain exact hashes and compare every serialized physical quantity, even when hashes agree.
                row=dict(shard=key,id=i['id'],geometry=i['geometry'],white_geometry=k['geometry'],
                         same_geometry=int(i['geometry']==k['geometry']),clean=i['clean'],white_clean=k['clean'])
                assert set(i)==set(k) and i['clean']==k['clean']
                for field in i:
                    if field in ('f_hz','fd_hz','alpha','zeta','mpc','residue','impulse','direct_normalized','isolated_h_peak'):
                        r,t=(np.asarray(v[field]) for v in (i,k))
                        assert r.shape==t.shape
                        row[field]=float(np.max(abs(r-t)))
                        assert np.allclose(r,t,atol=1e-10,rtol=1e-10), (key,i['id'],field,row[field])
                    elif field not in ('geometry','shape_real','shape_imag'):assert i[field]==k[field],(i['id'],field)
                # Each eigenvector column has arbitrary complex phase. Test invariant shape.
                u,v=(np.array(t['shape_real'])+1j*np.array(t['shape_imag']) for t in (i,k))
                phase=np.sum(v.conj()*u,axis=0)
                row['raw_shape']=float(abs(u-v).max())
                row['shape_aligned']=float(abs(u-v*(phase/abs(phase))).max())
                assert row['shape_aligned']<1e-9
                def weak(t):
                    h=np.array(t['isolated_h_peak'])
                    return h<=.2*h.max()
                assert np.array_equal(weak(i),weak(k))
                assert np.array_equal(np.diff(i['fd_hz'])<=4,np.diff(k['fd_hz'])<=4)
                identities.append(row)
            rs.extend(m.rows(out/('s'+key)/'records.csv'))
            mf.extend(m.rows(out/('s'+key)/'matches.csv'))
assert len(identities)==512
m.table(s/'identity.csv',identities)
check['nonidentical_geometry_hashes']=sum(1-r['same_geometry'] for r in identities)
for field in ('f_hz','fd_hz','impulse','alpha','zeta','residue','isolated_h_peak','raw_shape','shape_aligned'):
    check['max_diff_'+field]=max(r[field] for r in identities)
assert count==dict(white=5120,center=512,transitions=196608)
assert len(rs)==6*512 and len(mf)==512
methods=['raw','P1','OO','OC','CO','CC']
fields=['e_'+b for b in dof]+['frf','local','f1','f1_R11','extras','extra10','hit10','hits','weak_hit',
'strong_hit','near_pairs_both','near_pairs','weak_eligible','strong_eligible','reported','recall','any_extra','complete']
main=[];pairs=[];flips=[];parents=[];strata=[]
for n in ['D','L','DL']:
    def per_parent(r,k):
        return np.mean([values([u for u in r if u['noise']==ni and u['rep']==j],k) for ni in n for j in '01'],axis=0)
    v={}
    for method in methods:
        r=[z for z in rs if z['noise'] in n and z['method']==method]
        vals={k:per_parent(r,k) for k in fields}
        v[method]=vals
        agg=dict(level=n,method=method,count=len(r))
        for k,a in vals.items():ci(agg,k,a)
        main.append(agg)
        for i,t in enumerate(ids):parents.append(dict(level=n,method=method,id=t,st=st[i],**{k:a[i] for k,a in vals.items()}))
        for j in range(1,5):strata.append(dict(level=n,method=method,st=j,**{k:a[st==j].mean() for k,a in vals.items()}))
    for lhs,rhs in [('CC','OO'),('OC','OO'),('CO','OO'),('CC','CO'),('CC','P1'),('OO','P1'),('P1','raw'),('CC','OC'),('interaction','')]:
        r=dict(level=n,contrast=lhs+('-'+rhs if rhs else ''))
        for k in fields:
            if rhs:d=v[lhs][k]-v[rhs][k]
            else:d=(v['CC'][k]-v['CO'][k])-(v['OC'][k]-v['OO'][k])
            ci(r,k,d)
            r[k+'_n_up']=int((d>0).sum())
            r[k+'_n_down']=int((d<0).sum())
        pairs.append(r)
    r=dict(level=n)
    for k in ['gained','lost','weak_gained','weak_lost','changed']:
        val=per_parent(mf,k)
        ci(r,k,val);r[k+'_total']=round(val.sum()*len(n)*2)
    assert abs(r['gained']-r['lost']-np.mean(v['CC']['hits']-v['OO']['hits']))<1e-9
    flips.append(r)
for key,data in dict(main=main,pairs=pairs,parent=parents,strata=strata,flips=flips).items():m.table(s/(key+'.csv'),data)

fig,axs=plt.subplots(1,2,figsize=(10,3.8),layout='constrained')
def panel(ax,rows,labels,cols,title,mult=1):
    for i,(k,label) in enumerate(cols):
        mid,lo,hi=np.array([[r[k],r[k+'_lo'],r[k+'_hi']] for r in rows]).T*mult
        offset=(i-(len(cols)-1)/2)*.27
        ax.errorbar(np.arange(len(labels))+offset,mid,yerr=np.maximum([mid-lo,hi-mid],0),fmt='o',capsize=4,
                    label=label,color=['#20598e','#c15412'][i])
    ax.axhline(0,color='#73808b',lw=.9)
    ax.set_xticks(range(len(labels)),labels)
    ax.set_title(title,fontsize=11)
    ax.grid(axis='y',alpha=.16)
    if len(cols)>1:ax.legend(frameon=False)
rows=[r for r in white if r['band']=='cal']
panel(axs[0],rows,names,[('moment_base','Original'),('moment_new','Calibrated')],'Residual–input moment per real dimension')
panel(axs[1],rows,names,[('risk_delta','')],'Change in scaled white risk (lower is better)')
fig.suptitle('White test at five scales   |   0.25–9.75 Hz',fontsize=13)
fig.savefig(s/'white.png',dpi=170)
plt.close(fig)
fig,axs=plt.subplots(2,3,figsize=(11,6.5),layout='constrained')
rows=[r for r in pairs if r['contrast']=='CC-OO']
for ax,(field,label,scale) in zip(axs.flat,[('e_below','MSE below 10 Hz',1),('e_all','Full MSE',1),('frf','Complex FRF error (pp)',100),
                                      ('extra10','Extra poles in 10–20 Hz / record',1),('weak_hit','Weak hits / record',1),('f1','All-mode F1 (pp)',100)]):
    panel(ax,rows,['D','L','Pooled'],[(field,'')],label,scale)
    ax.ticklabel_format(style='sci',axis='y',scilimits=(-3,3))
fig.suptitle('Both corrections minus original sampling   |   Paired parent differences, 95% intervals')
fig.savefig(s/'colored.png',dpi=170)
plt.close(fig)
m.done(s,calls=dict(count),checks=dict(check),inputs=inputs,teacher=SHA,calibration=digest,seed=271607,
       parents=128,observations=512,source={n:m.sha(root/n) for n in ['lowband.py','simulate.py','evaluate.py','aggregate.py']})
print('Verified',len(inputs),count,check)
