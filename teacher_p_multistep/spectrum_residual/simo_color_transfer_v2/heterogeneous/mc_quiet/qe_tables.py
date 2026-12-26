"""Aggregate over hammer rotations, matched seeds, spectrum and repeats before the parent."""
import json,os,sys,hashlib
from pathlib import Path
import numpy as np
import pandas as pd
BASE=Path(__file__).resolve().parent
PRE=BASE.parent/'mc_fidelity'
ART=BASE/'artifacts'
OUT=ART/'qestats'
PANELS=dict(Q=96,F=16,T=6)
PARTS=['T0','T1']+['F'+str(i) for i in range(4)]+['Q%02d'%i for i in range(12)]
CALS=['K','Inf','L1','L4','L16','L64']
PROD=['raw','Wjoint','MC','A0','A1','A0_W','A1_W']
FINAL=['raw','Wjoint','MC','A','A_W']
COMMON=['panel','kind','db','spectrum','batch','cal','gate','method']
UNITS=['uid','cluster','site']
FIELDS=['R','P','paired','J','rejected','unmatched','weak','weak_joint','weak_mac_n','near_both',
    'f1','freq_f1','soft','recall','precision','false','forecast','direct','wave_nmse','frf','modal_frf','held',
    'df','dz','df_rel','dz_rel','mac_avg','base_energy','err_energy','noise_energy','band_nmse','noise_nmse']
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text())
def save(name,q):
    def cv(x):return x.tolist()
    (OUT/name).write_text(json.dumps(q,default=cv,ensure_ascii=False,allow_nan=False,indent=2,sort_keys=True)+'\n')
def csv(p):return pd.read_csv(p,keep_default_na=False,na_values=[''],low_memory=False)
def load(n,panels='QTF'):
    rows=[csv(x) for part in PARTS if part[0] in panels for x in sorted((ART/part).glob(n+'_*.csv.gz'))]
    return pd.concat(rows,ignore_index=True)
def write(name,data,gz=False):
    t=pd.DataFrame(data)
    assert len(t) and not np.isinf(t.select_dtypes(include='number').to_numpy()).any(),name
    t.to_csv(OUT/(name+'.csv'+('.gz' if gz else '')),index=False,float_format='%.12g',
             compression=dict(method='gzip',mtime=0,compresslevel=5) if gz else None)
    return t
def validate_inputs():
    m=read(PRE/'MANIFEST.json')
    assert sha(PRE/'MANIFEST.json')=='222ef229f2960e016f3516ea540242b7c72a2bf4ea23e2973744db8d52c06e92'
    for k,h in m['sha256'].items():assert sha(PRE/k)==h,k
    entries=[];hashes={}
    for p in ['qecontrol','qesmoke',*PARTS]:
        f=ART/p;z=read(f/'OK.json')
        assert z['part']==p and z['updates']==0
        assert z['previous']==sha(PRE/'MANIFEST.json')
        for k,h in z['files'].items():assert sha(f/k)==h,k
        for k,h in z['code'].items():assert sha(BASE/k)==h,k
        hashes[p]=sha(f/'OK.json')
        if p in PARTS:
            assert z['controls']==hashes['qecontrol']
            entries+=read(f/'ledger.json')
    t=write('ledger',[{**{k:v for k,v in r.items() if k not in ['gap','rows']},**r['rows'],
            'max_gap':max(r['gap'].values())} for r in entries])
    assert t.groupby('panel').size().to_dict()==PANELS
    assert t.groupby(['panel','uid']).size().eq(1).all() and t.max_gap.max()<1e-7
    return hashes
def expand(df,keys,cols):
    a=df.groupby(keys,as_index=False,dropna=False)[cols].mean()
    v=a[a.method.str.startswith('A')].copy()
    v.method=v.method.str.replace(r'[01]','',regex=True)
    assert v.groupby(keys,dropna=False).size().eq(2).all()
    a=pd.concat([a,v.groupby(keys,as_index=False,dropna=False)[cols].mean()],ignore_index=True)
    v=a[a.spectrum.isin(['Mx','X','R'])].copy()
    v.spectrum='Color'
    assert v.groupby(keys,dropna=False).size().eq(3).all()
    a=pd.concat([a,v.groupby(keys,as_index=False,dropna=False)[cols].mean()],ignore_index=True)
    v=a[a.batch.isin(['O','V'])].copy()
    v.batch='OV'
    assert v.groupby(keys,dropna=False).size().eq(2).all()
    return pd.concat([a,v.groupby(keys,as_index=False,dropna=False)[cols].mean()],ignore_index=True)
def ratios(d):
    d['weak_recall']=d.weak_joint/d.weak.replace(0,np.nan)
    d['weak_coverage']=d.weak_mac_n/d.weak.replace(0,np.nan)
    d['rel_energy']=d.err_energy/d.noise_energy.replace(0,np.nan)
    d['rel_normalized']=d.band_nmse/d.noise_nmse.replace(0,np.nan)
    return d
def core():
    raw=load('scores')
    raw=raw[raw.method.isin(PROD)].copy()
    assert not raw.duplicated(COMMON+['uid','holdout']).any()
    assert np.max(abs(2*raw.J/(raw.P+raw.R)-raw.f1))<1e-9
    assert np.max(abs(raw.J+raw.rejected-raw.paired))==0
    z=raw[raw.kind=='Zero']
    assert z.wave_nmse.eq(0).all() and z.groupby(['panel','uid','holdout']).f1.nunique().eq(1).all()
    w=raw[(raw.spectrum=='W')&(raw.cal=='K')&raw.method.isin(['A0','A1','MC'])]
    assert w.groupby([x for x in COMMON if x!='method']+['uid','holdout']).f1.nunique().eq(1).all()
    u=expand(raw,COMMON+UNITS,FIELDS)
    sel=(u.batch.isin(['OV','Z'])) & u.method.isin(FINAL)
    write('parents',ratios(u[sel].copy()),True)
    g=u.groupby(COMMON)
    m=g[FIELDS].mean()
    m['n']=g.size()
    m['clusters']=g.cluster.nunique()
    m=ratios(m.reset_index())
    assert m.n.eq(m.panel.map(PANELS)).all()
    write('all_scores',m,True)
    d=m[(m.batch.isin(['OV','Z']))&m.method.isin(FINAL)]
    write('headline',d[d.spectrum.isin(['Color','None','Real'])])
    write('individual_spectra',d[d.spectrum.isin(['W','Mx','X','R'])])
    write('seeds_repeats',m[(m.db==5)&(m.gate==3)&(m.spectrum=='Color')&m.cal.isin(['K','L4'])])
    k=m[(m.db.isin([0,5]))&(m.gate==3)&(m.spectrum=='Color')&(m.cal=='K')&(m.batch=='OV')&m.method.isin(FINAL)]
    orig=csv(PRE/'artifacts/mfstats/headline.csv')
    track=['panel','method','db']
    pair=k.merge(orig,on=track,suffixes=('','_old'),validate='one_to_one')
    assert len(pair)==30
    gaps={}
    for c in ['f1','weak_recall','forecast','P','R','J','paired','frf','modal_frf','wave_nmse']:
        gaps[c]=float((pair[c]-pair[c+'_old']).abs().max())
        assert gaps[c]<1e-7,c
    save('replay.json',dict(cells=len(pair),max_error=gaps))
    field=u[(u.panel!='Q')&sel&u.spectrum.isin(['Color','None','Real'])&u.cal.isin(['K','L4','L16','Pre','None'])]
    write('field_units',field)
    return u,m

def spectrum_diagnostics():
    raw=load('csd')
    raw['L']=raw.cal.map(dict(Inf=0,L1=1,L4=4,L16=16,L64=64))
    assert len(raw)==(96*8+6*12+16*3)*8*5
    assert raw.groupby(['panel','uid','drive','hit','batch','spectrum']).quiet.nunique().eq(1).all()
    assert raw.groupby(['panel','uid','drive','hit','spectrum','cal']).truth.nunique().eq(1).all()
    assert raw.groupby(['panel','uid','drive','hit','batch']).seed.nunique().eq(1).all()
    assert raw.groupby(['panel','uid','drive','hit','spectrum','cal']).quiet.nunique().eq(2).all()
    assert raw.groupby(['panel','uid','drive','hit','spectrum','cal']).estimate.nunique().eq(
        raw.groupby(['panel','uid','drive','hit','spectrum','cal']).L.first().map(lambda L:2 if L else 1)).all()
    keys=['panel','spectrum','cal']
    d=raw[raw.spectrum!='W'].copy();d['spectrum']='Color'
    m=pd.concat([raw,d],ignore_index=True).groupby(keys)
    cols=['cov0','all_relF','all_small','band_relF','band_small','band_cond','band_ratio','band_epsilon50','band_epsilon95','band_epsilonMax',
        'band_white95','band_whiteMax']
    v=m[cols].median()
    v['small_fraction']=m.band_small.mean()
    v['small_all_fraction']=m.all_small.mean()
    v['p90_relF']=m.band_relF.quantile(.9)
    v['p90_white95']=m.band_white95.quantile(.9)
    v['mats']=m.size()
    write('spectrum_quality',v.reset_index())
    native=load('native','F')
    assert len(native)==16 and native.uid.nunique()==16 and native.sec.eq(2).all()
    write('native_frontend',native)
    calls=load('calls')
    assert len(calls)==118*193+16
    assert calls.groupby(['panel','uid','db','batch','spectrum','kind']).Y.nunique().eq(1).all()
    assert calls.groupby(['panel','uid','db','batch','spectrum','cal']).K_used.nunique().eq(1).all()
    a=calls[(calls.spectrum=='W')&(calls.cal=='K')]
    assert a.shift0.eq(0).all() and a.shift1.eq(0).all()
    b=calls[(calls.kind=='Added')&(calls.db.isin([0,5]))].copy()
    b['shift']=.5*(b.shift0+b.shift1)
    write('head_strength',b.groupby(keys+['db']).agg(mean=('shift','mean'),p50=('shift','median'),p95=('shift',lambda x:x.quantile(.95))).reset_index())
    data=load('inputs')
    assert len(data)==(96*8+6*12+16*3)*8*2
    write('realized_snr',data.groupby(['panel','spectrum','db']).actual_db.agg(['min','median','max','mean','std']).reset_index())
def chain(u):
    c=load('chain')
    keys=['panel','db','spectrum','batch','method']
    cols=['P3','P4','R','J3','Jk','Jf','J4','denominator','removed','reassign','lsfd','lost','gained']
    assert not c.duplicated(keys+['uid','holdout','cal']).any()
    keys+=['cal']
    d=expand(c,keys+UNITS,cols)
    a=d[(d.batch=='OV')&d.method.isin(FINAL)].groupby(keys,as_index=False)[cols].mean()
    a['sum_f1']=a.denominator+a.removed+a.reassign+a.lsfd
    sel=(u.batch=='OV')&u.method.isin(FINAL)&u.db.isin([0,5])&u.cal.isin(['K','L4'])
    fields=['f1','weak','weak_joint','forecast','paired','rejected']
    for gate in (3,4):
        t=ratios(u[sel&(u.gate==gate)].groupby(keys,as_index=False)[FIELDS].mean())
        a=a.merge(t[keys+fields+['weak_recall']].rename(columns={n:n+str(gate) for n in fields+['weak_recall']}),
            on=keys,validate='one_to_one')
    assert len(a)==3*2*5*5*2
    assert (a.f14-a.f13-a.sum_f1).abs().max()<1e-9
    write('chain_decomposition',a)
    b=a[(a.spectrum=='Color')&(a.db==5)&(a.cal=='K')].set_index(['panel','method'])
    tests=dict(T_vs_W=b.loc[('T','A'),'f14']>=b.loc[('T','Wjoint'),'f14'],T_gain=b.loc[('T','A'),'sum_f1']>0,
               Q=b.loc[('Q','A'),'sum_f1']>=0,F=b.loc[('F','A'),'sum_f1']>=0,
               Q_weak=b.loc[('Q','A'),'weak_recall4']>=b.loc[('Q','A'),'weak_recall3'])
    return tests
