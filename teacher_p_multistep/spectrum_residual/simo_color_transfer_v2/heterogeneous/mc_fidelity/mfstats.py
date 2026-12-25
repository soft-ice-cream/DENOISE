"""Statistical units are sources or parents. Never bootstrap frequency bins or noise repeats."""
from mfbench import PARTS,concat,ROOT,read,dump,check,sha,BASE_FILES,BASE,SEEDS,TESTS,METHODS,restore
import numpy as np
import pandas as pd
import sys,time
OUT=ROOT/'mfstats'
PANELS=['Q','T','F','S','DEV']
BASELINES=['raw','Wjoint','MC','CC','M','CC_W','M_W']
DIRECT=['A0','A1','B0','B1']
SEEDLESS=BASELINES+['A','B','A_W','B_W']
KEYS=['panel','cluster','uid','db','spectrum','batch','holdout']
MODEKEY=KEYS+['mode']
INDEX=['panel','cluster','uid','db','spectrum','batch','method']
FIELDSET=['R','P','J','paired','recall','precision','false','unmatched','rejected','f1','freq_f1','weak_joint','weak','weak_mac_n','near_both',
          'df','dz','df_rel','dz_rel','mac_avg','residue','residue1','amp','amp1','cpx','cpx1','weak_cpx1','weak_amp1',
          'forecast','direct','wave_nmse','wave_mse','wave_rel','frf','held','modal_frf','fixed_error','window_error']
GEOM=['E','C','S','Cpar','Spar','Cperp','Sperp','proj']
def write(n,x):
    y=pd.DataFrame(x)
    assert len(y) and not np.isinf(y.select_dtypes(include=['number']).to_numpy()).any(),n
    y.to_csv(OUT/n,index=False,float_format='%.12g')
    return y
def extend(t,keys,cols):
    # First pool folds. Pool matched training seeds in *metrics*, never in predictions.
    pure=t.groupby(keys,dropna=False,as_index=False)[cols].mean()
    sub=pure[pure.method.str.match(r'^[AB][01](_W)?$')].copy()
    sub.method=sub.method.str.replace(r'[01]','',regex=True)
    assert sub.groupby(keys,dropna=False).size().eq(2).all()
    return pd.concat([pure,sub.groupby(keys,dropna=False,as_index=False)[cols].mean()],ignore_index=True)
def spectra(t,keys,cols):
    c=t[~t.spectrum.eq('W')].copy()
    c['spectrum']='Color'
    assert c.groupby(keys).size().eq(3).all()
    t=pd.concat([t,c.groupby(keys,as_index=False)[cols].mean()],ignore_index=True)
    if 'batch' in keys:
        pooled=t.copy();pooled['batch']='OV'
        assert pooled.groupby(keys).size().eq(2).all()
        t=pd.concat([t,pooled.groupby(keys,as_index=False)[cols].mean()],ignore_index=True)
    return t
def scores_at(x):
    t=spectra(extend(x,INDEX,FIELDSET),INDEX,FIELDSET)
    write('by_parent.csv.gz',t)
    g=t.groupby(['panel','db','spectrum','batch','method'])
    m=g[FIELDSET].mean()
    m['parents']=g.size()
    m['sources']=g.cluster.nunique()
    m['weak_recall']=m.weak_joint/m.weak.replace(0,np.nan)
    m['weak_coverage']=m.weak_mac_n/m.weak.replace(0,np.nan)
    write('blind.csv',m.reset_index())
    return t
def geometry(x):
    keys=[k for k in INDEX if k!='batch']+['target','focus']
    for i in [x.E-x.C-x.S,x.C-x.Cpar-x.Cperp,x.S-x.Spar-x.Sperp,x.proj-1.-(x.proj_o+x.proj_v-2)*.5]:
        assert (i.abs()/(1+x.E.abs())).max()<5.e-10
    ts=[]
    for name,filter_ in [('all',x.uid.notna()),('weak',x.weak==1),('other',x.weak==0),('near',x.near==1)]:
        a=x[filter_].copy();a['focus']=name
        # Reference catalogs can have unequal sizes on the three physical holdouts.
        # Reproduce the prespecified equal-fold operator used for every blind and fixed score.
        by_fold=a.groupby(keys+['holdout'],as_index=False)[GEOM].mean()
        if name=='all':
            old=a.groupby(keys).E.mean()
            new=by_fold.groupby(keys).E.mean()
            impact=(old-new).abs().groupby(level='panel').agg(['size','mean','max']).reset_index()
            write('fold_weight_audit.csv',impact)
            print('mode pool vs equal fold',impact.to_dict('records'),flush=True)
        ts.append(extend(by_fold,keys,GEOM))
    t=spectra(pd.concat(ts,ignore_index=True),keys,GEOM)
    names=['panel','db','spectrum','method','target','focus']
    g=t.groupby(names)
    scores=g[GEOM].mean()
    scores['parents']=g.size()
    write('fixed.csv',scores.reset_index())
    write('geometry_by_parent.csv.gz',t)
    return t
def summarize_modes(v):
    key=['panel','db','spectrum','batch','method','reason']
    counts=[]
    for name,sub in [('all',v),('weak',v[v.weak.eq(1)]),('near',v[v.near.eq(1)])]:
        a=sub.groupby(key).size().reset_index(name='items');a['focus']=name
        counts.append(a)
    write('attrition.csv',pd.concat(counts))
    # For paired tests keep the same reference identity. Common matched quantities are descriptive.
    comparisons=[('A0','CC'),('A1','CC'),('B0','A0'),('B1','A1'),('B0','CC'),('B1','CC')]
    comparisons += [(u,'Wjoint') for u in DIRECT+['CC','MC','M','CC_W','M_W']]
    comparisons += [(u+'_W',u) for u in DIRECT+['CC','M']]
    comparisons += [(u,'raw') for u in DIRECT]
    columns=['joint','mac','reason','j','rel_res','gain','cpx1','proj','fhat','zhat','fd','zeta','weak','near']
    tab={m:z.set_index(MODEKEY)[columns].sort_index() for m,z in v.groupby('method')}
    cases=[]
    for a,b in comparisons:
        q,r=tab[a],tab[b]
        assert q.index.equals(r.index) and q.index.is_unique
        both=q.j.notna()&r.j.notna()
        g=pd.DataFrame(index=q.index)
        g['hit_delta']=q.joint-r.joint
        g['frequency_delta']=q.j.notna().astype(int)-r.j.notna().astype(int)
        g['mac_rejection_delta']=q.reason.eq('mac').astype(int)-r.reason.eq('mac').astype(int)
        g['shared']=both.astype(int);g['win']=g.hit_delta.eq(1);g['loss']=g.hit_delta.eq(-1)
        g['weakhit_delta']=g.hit_delta*q.weak
        g['delta_mac_shared']=q.mac-r.mac
        g['delta_zeta_relative']=((q.zhat-q.zeta).abs()-(r.zhat-r.zeta).abs())/q.zeta
        g['delta_cpx1']=q.cpx1-r.cpx1;g['delta_cpx_shared']=g.delta_cpx1.where(both)
        g['delta_height_shared']=((q.gain-1).abs()-(r.gain-1).abs()).where(both)
        g['delta_amplitude_residue']=((q.rel_res-1).abs()-(r.rel_res-1).abs()).where(both)
        assert (g.hit_delta==g.frequency_delta-g.mac_rejection_delta).all()
        g=g.reset_index()
        units=['panel','db','spectrum','batch','uid']
        c=g.groupby(units)
        y=c[['hit_delta','frequency_delta','mac_rejection_delta','shared','win','loss','weakhit_delta']].sum(min_count=1)
        for feat in [j for j in g if j.startswith('delta_')]:y[feat]=c[feat].mean()
        y['reference_n']=c.size();y['arm']=a;y['base']=b;cases.append(y.reset_index())
    write('common_modes.csv.gz',pd.concat(cases,ignore_index=True))

def exact_deltas(x):
    # Split delta-F1 into exact changes of paired share and MAC rejection share, both with actual denominators.
    z=x.copy()
    z['freq_term']=2*z.paired/(z.P+z.R)
    z['reject_term']=-2*z.rejected/(z.P+z.R)
    assert abs(z.f1-z.freq_term-z.reject_term).max()<1e-9
    g=z.groupby(['panel','uid','db','spectrum','batch','method'])[['freq_term','reject_term','f1']].mean()
    write('f1_identity.csv.gz',g.reset_index())
    return g
def differences(t,u):
    names=['f1','recall','false','unmatched','rejected','weak_joint','near_both','mac_avg','df_rel','dz_rel','residue1',
        'cpx1','weak_cpx1','forecast','wave_nmse','frf','modal_frf']
    stats=[];rng=np.random.default_rng(294011)
    # Equal number (eight) of parents in every independent synthetic force source.
    pairs=[('A','CC'),('A','MC'),('B','CC'),('B','A'),('B','MC'),('CC','MC'),('M','MC')]
    pairs+=[(a,b) for a in ['A','B','CC','MC','M','M_W','CC_W','A_W','B_W'] for b in ['Wjoint','raw']]
    pairs+=[(a,b) for a,b in [('A_W','A'),('B_W','B'),('B_W','A_W'),('CC_W','CC'),('M_W','M'),('A','M_W'),('B','M_W')]]
    pairs+=[('B'+s,'A'+s) for s in '01']
    for panel,q in t[t.batch.eq('OV')].groupby('panel'):
        clusters=sorted(q.cluster.unique())
        if panel=='Q':assert len(clusters)==12 and q.uid.nunique()==96
        weights=rng.multinomial(len(clusters),np.ones(len(clusters))/len(clusters),size=4000) if panel in ['Q','S'] else None
        def compare(g,cols,kind):
            pivot={m:h.set_index('uid').sort_index() for m,h in g.groupby('method')}
            cl=pivot['MC'].cluster
            for a,b in pairs:
                if a not in pivot or b not in pivot:continue
                x,y=pivot[a],pivot[b]
                assert x.cluster.equals(cl) and y.cluster.equals(cl)
                q=x[cols]-y[cols]
                xa=x[cols].where(q.notna());yb=y[cols].where(q.notna())
                if 'weak_joint' in cols and panel in ('Q','S','DEV'):
                    # Pooled number of weak hits / all true weak modes, recomputed in each resample.
                    q['weak_recall']=q.weak_joint
                    xa['weak_recall']=x.weak_joint
                    yb['weak_recall']=y.weak_joint
                den=q.notna().astype(float)
                if 'weak_recall' in q:den['weak_recall']=x.weak
                base=den.sum().replace(0,np.nan)
                ca=xa.sum()/base;cb=yb.sum()/base
                delta=q.sum()/base
                if weights is not None:
                    def sums(df):return df.groupby(cl).sum().reindex(clusters,fill_value=0.).to_numpy()
                    total=weights@sums(den);num=weights@sums(q)
                    boot=np.divide(num,total,out=np.full_like(num,np.nan),where=total>0)
                for j,col in enumerate(q):
                    if not base.notna()[col]:continue
                    r=dict(panel=panel,db=db,spectrum=spec,kind=kind,metric=col,arm=a,base=b,
                         new=ca[col],old=cb[col],delta=delta[col],positive=int(q[col].gt(0).sum()),negative=int(q[col].lt(0).sum()),
                         defined=int(q[col].count()),clusters=len(clusters))
                    if weights is not None:
                        r['lo'],r['hi']=np.nanquantile(boot[:,j],[.025,.975])
                    stats.append(r)
        for (db,spec),g in q.groupby(['db','spectrum']):
            compare(g,names,'blind')
            if spec in ('Color','X','R','Mx','W'):
                h=u[(u.panel==panel)&(u.db==db)&(u.spectrum==spec)]
                for (target,focus),w in h.groupby(['target','focus']):
                    if focus=='all' or (focus=='weak' and spec=='Color'):compare(w,GEOM,target+'_'+focus)
    write('paired.csv',stats)
def gates(t):
    # Strict pointwise 5 dB rule on a panel-by-panel basis, O/V and both seeds.
    t=t[(t.db==5)&t.spectrum.eq('Color')&t.method.isin(['raw','Wjoint','CC','MC',*DIRECT])]
    m=t.groupby(['panel','batch','method']).f1.mean().unstack()
    z=[]
    for (panel,b),r in m.iterrows():
        for arm in DIRECT:
            z.append(dict(panel=panel,batch=b,arm=arm,f1=r[arm],raw=r.raw,Wjoint=r.Wjoint,CC=r.CC,MC=r.MC,
                  minus_raw=r[arm]-r.raw,minus_W=r[arm]-r.Wjoint,pass_raw=bool(r[arm]>=r.raw)))
    write('raw_gate.csv',z)
    # Hold out one physical configuration at a time to assess dependence on a single setup.
    detail=[]
    for (panel,b),w in t[t.panel.isin(['T','F'])].groupby(['panel','batch']):
        for i in sorted(w.uid.unique()):
            for name,v in [('only',w[w.uid.eq(i)]),('without',w[~w.uid.eq(i)])]:
                m=v.groupby('method').f1.mean()
                detail.append(dict(panel=panel,uid=i,batch=b,slice=name,**m.to_dict()))
    write('field_influence.csv',detail)

def identity_checks():
    src=ROOT/'mftrain';a=check(src);gate=check(ROOT/'mfpre')
    tr=read(src/'cache.json')
    assert len(tr)==256 and a['pre']==sha(ROOT/'mfpre/OK.json')
    cal=read(ROOT/'mfpre/calibration.json')
    source_hash=sha(src/'OK.json');ck=pd.read_csv(src/'checkpoints.csv')
    for row in ck.itertuples():
        path=src/row.file
        assert sha(path)==row.sha256
        m,k=restore(path)
        assert k['step']==row.step and k['seed']==row.seed and k['model_hash']==row.weights and k['initial']==row.initial
        assert k['teacher']==a['teacher'] and k['cache_manifest']==sha(src/'cache.json')
        assert k['calibration']==sha(ROOT/'mfpre/calibration.json') and k['c']==gate['c']
        assert k['lam']==(0 if row.arm=='A' else cal['lam'])
    assert len(ck)==8 and ck.groupby(['arm','seed']).step.sum().eq(768).all()
    logs=[];curve=[]
    for idx in [0,1]:
        tabs=[pd.read_csv(src/(m+str(idx))/'updates.csv') for m in 'AB']
        assert tabs[0][['seed','cache','step','parent_index']].equals(tabs[1][['seed','cache','step','parent_index']])
        for m,v in zip('AB',tabs):
            assert v.step.tolist()==list(range(1,513)) and v.seed.eq(SEEDS[idx]).all()
            assert v.cache.tolist()==[tr[i]['cache_sha'] for i in v.parent_index]
            assert np.allclose(v.loss,v.LA+v.Lm*(cal['lam'] if m=='B' else 0),rtol=2e-6,atol=1e-9)
            for epoch in [1,2]:
                assert sorted(v.parent_index[(epoch-1)*256:epoch*256])==list(range(256))
            logs.append(dict(arm=m+str(idx),seed=SEEDS[idx],steps=len(v),last_loss=v.loss.iloc[-1],
                       LA=v.LA.mean(),Lm=v.Lm.mean(),LA64=v.LA.tail(64).mean(),Lm64=v.Lm.tail(64).mean(),
                       grad=v.grad.mean(),clip=v.clipped.mean(),updates=v.step.max()))
            for j,g in v.groupby((v.step-1)//32):
                curve.append(dict(arm=m+str(idx),seed=SEEDS[idx],end=(j+1)*32,**g[['LA','Lm','loss','grad','clipped']].mean().to_dict()))
    write('fit.csv',logs);write('train_bins.csv',curve)
    audit={p:check(ROOT/p) for p in PARTS}
    assert all(k['updates']==0 and k['train']==source_hash for k in audit.values())
    sources=pd.concat([concat(ROOT/p,'systems') for p in PARTS],ignore_index=True)
    groups=[set(range(80400,80432)),set(range(80500,80502)),set(range(80600,80612))]
    assert len({m for g in groups for m in g})==46
    verify={}
    for col in ['clean','force']:
        prev=set(v[col] for v in tr)
        for panel,ng in [('DEV',2),('Q',12)]:
            arr=sources[sources.panel.eq(panel)]
            assert set(arr.group)==groups[1 if panel=='DEV' else 2]
            ids=set(arr[col])
            assert not ids&prev and len(ids)==(8*ng if col=='clean' else ng)
            prev|=ids
        verify[col]=len(prev)
    xs=pd.concat([concat(ROOT/p,'inputs') for p in PARTS],ignore_index=True)
    assert xs.observation.nunique()==len(xs)
    oldnoise=set(v['noise'] for r in tr for v in r['inputs'])
    assert oldnoise.isdisjoint(xs.noise)
    assert not set(xs[xs.batch.eq('O')].noise)&set(xs[xs.batch.eq('V')].noise)
    assert not set(xs[xs.panel.eq('Q')].noise)&set(xs[xs.panel.eq('DEV')].noise)
    new=xs[xs.panel.isin(['Q','DEV'])]
    assert new.groupby(['uid','drive','hit','batch']).noise.nunique().eq(1).all()
    assert new.groupby(['uid','drive','hit','spectrum','db']).CSD.nunique().eq(1).all()
    assert new.groupby(['uid','drive','hit']).base.nunique().eq(1).all()
    assert new[new.spectrum.eq('W')].apply(lambda s:all(s[k]==s.MC for k in ['CC',*DIRECT]),axis=1).all()
    desc=xs.groupby(['panel','db','spectrum']).actual_db.agg(['size','mean','min','max']).reset_index()
    write('SNR.csv',desc)
    for p in PARTS:
        row=audit[p]
        if row['regression']:
            print('regression',p,row['regression'])
    report=dict(preflight=sha(ROOT/'mfpre/OK.json'),training=source_hash,calibration=sha(ROOT/'mfpre/calibration.json'),
       updates=a['updates'],teacher=a['teacher'],legacy=a['legacy'],shards={p:sha(ROOT/p/'OK.json') for p in PARTS},
       scores=sum(v['scores'] for v in audit.values()),sources=verify,white_impacts=sum(v['white'] for v in audit.values()),
       identities=len(xs),validation_nfe=sum(v['nfe'] for v in audit.values()),training_nfe=a['cache_forwards'],
       additional_preflight=gate['teacher_forwards']-16*384,panels=sources.panel.value_counts().to_dict(),
       regressions={p:v['regression'] for p,v in audit.items() if v['regression']})
    dump(OUT/'checks.json',report);return report

def controls_on_output(t,g):
    # Independent closure of four identities after writing compressed results.
    err=abs(t.J+t.miss-t.R) if 'miss' in t else abs(t.paired-t.rejected-t.J)
    assert err.max()<1.e-8
    h=t[t.batch.eq('OV') & t.method.isin(DIRECT+['CC','MC','M','Wjoint','raw'])]
    i=['panel','uid','db','spectrum','method']
    u=h.set_index(i)[['window_error','fixed_error']].sort_index()
    error={}
    for which,c in [('window','window_error'),('reference','fixed_error')]:
        a=g[g.target.eq(which)&g.focus.eq('all')&g.method.isin(h.method)].set_index(i).E.sort_index()
        assert a.index.equals(u.index)
        z=(a-u[c]).abs()/(1+a)
        assert z.max()<1e-9,(which,z.idxmax(),z.max(),a.loc[z.idxmax()],u.loc[z.idxmax(),c])
        error[which]=z.max()
    for name,v in [('Q',96),('DEV',16),('T',6),('F',16),('S',48)]:
        assert h[h.panel==name].uid.nunique()==v
    return dict(E_rebuilt=error,count_identity=err.max())
def run():
    from mfdata import seal
    start=time.time()
    from mfendcheck import audit
    audit(OUT)
    proof=identity_checks();print('Verified training and panel identities',time.time()-start)
    def stack(n):return pd.concat([concat(ROOT/part,n) for part in PARTS],ignore_index=True)
    raw=stack('scores')
    assert len(raw)==proof['scores'] and not raw.duplicated(KEYS+['method']).any()
    exact_deltas(raw)
    t=scores_at(raw)
    g=geometry(stack('geometry'))
    print('Compiled parent panels',len(t),len(g),time.time()-start)
    clos=controls_on_output(t,g)
    summarize_modes(stack('modes'))
    print('Compiled common mode panel',time.time()-start)
    differences(t,g)
    gates(t)
    from mfsummary import sheet
    sheet(OUT)
    from mfplot import plots
    plots(OUT)
    seal(OUT,BASE_FILES+['mftrain.py','mfbench.py','mfscore.py','mfstats.py','mfplot.py','mfendcheck.py','mfsummary.py'],updates=0,teacher_forwards=0,
        checks=clos,inputs=proof['shards'],elapsed=time.time()-start)
    print('Verified all statistics',check(OUT)['checks'])
if __name__=='__main__':run()
