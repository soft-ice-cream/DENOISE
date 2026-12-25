"""Hash-based replay gate. Summarize only after all 18 matched shards agree."""
from pathlib import Path
import json,os,sys,hashlib
import pandas as pd
import numpy as np
root=Path(__file__).resolve().parent
D=root/'artifacts'
prior=root.parent/'timing'/'artifacts'/'clockrepeat'
out=D/sys.argv[1]
sha=lambda f:hashlib.sha256(f.read_bytes()).hexdigest()
def verify(path):
    v=json.loads((path/'OK.json').read_text())
    for k,s in v['files'].items():assert sha(path/k)==s,(path,k)
    return v
def export(df,p):
    df.to_csv(out/(p+'.csv'),index=False,float_format='%.12g',lineterminator='\n')
def get(name):
    return pd.concat([pd.read_csv(f/(b+'_'+name+'.csv.gz'),float_precision='round_trip')
                      for f in parts for b in 'TKQ'],ignore_index=True)
parts=[D/f'F{i:02d}' for i in range(6)]
old=verify(prior)
controls=verify(D/'rescheck')
sp=['W','Mx','X','R']
arms=['raw','Wjoint','MU','M']
hashes={};nfe=0;checks=0;replay=0;gap=0.;count=0;seen={};commit=set()
collection=verify(D/'resdata')
for f in parts:
    t=verify(f)
    assert sha(f/'OK.json')==collection['parts'][f.name]
    commit.update([o['source'] for o in t['origin'].values()])
    assert t['check']==sha(D/'rescheck/OK.json') and t['repetition']==sha(prior/'OK.json')
    assert t['records']==9216 and t['updates']==0 and t['verified']==1056 and t['nfe']==43776
    for k,v in t['inputs'].items():
        assert k not in seen and v==old['inputs'][k] and v==sha(prior.parent/k/'OK.json')
        seen[k]=v
    if hashes:assert sig==(t['teacher'],t['bs'])
    sig=(t['teacher'],t['bs'])
    hashes[f.name]=sha(f/'OK.json')
    checks+=t['checks'];nfe+=t['nfe'];replay+=t['verified'];count+=t['modes']
    gap=max(gap,t['max_mac_closure'])
assert seen==old['inputs'] and len(commit)>=1 and checks==87552 and nfe==262656 and replay==6336
K=['dataset','uid','batch','case','cell','db','spectrum','holdout']
M=K+['method']
A=K+['fit','catalog','nom','fit_hit']
B=A+['method']
g=get('metrics');p=get('poles');l=get('links');x=get('cross');h=get('replayed')
assert len(g)==55296 and len(p)==count==g.P.sum() and len(h)==len(x)==replay
for o,k in [(g,B),(p,B+['pole']),(l,K+['mode']),(x,M+['base']),(h,M)]:
    assert not o.duplicated(k).any() and set(o.spectrum)==set(sp)
    assert not np.isinf(o.select_dtypes(include='number').to_numpy()).any()
assert g.groupby(A).size().eq(4).all()
assert g.groupby(A)[['R','P','paired']].nunique().eq(1).all().all()
assert g.groupby(K).R.nunique().eq(1).all() and (g.J<=g.paired).all()
assert (g.loc[g.fit.eq('known'),'P']==g.loc[g.fit.eq('known'),'paired']).all()
assert (g.R+g.P).min()>0
assert g.f1.notna().all()
assert abs(g.f1-2*g.J/(g.R+g.P)).max()<1e-12
pooled=g[g.fit.eq('pooled')]
free=pooled[pooled.catalog.eq(pooled.method)].copy()
check=free.merge(h,on=M,validate='1:1')
assert len(check)==6336
for k in ['R','P','J','paired','f1','soft','freq_f1','shape','df','dz']:
    assert np.allclose(check[k+'_x'],check[k+'_y'],atol=1e-8,rtol=0,equal_nan=True),k
assert len(l)==free[free.method.eq('M')].R.sum()
assert (g[g.fit.isin(['split','force'])][['holdout','nom','fit_hit']].apply(lambda z: sorted(z)==[0,1,2],axis=1)).all()
# Independent closure from one row per nominal pole, including unmatched proposals.
qc=p.groupby(B).agg(pp=('pole','size'),jj=('pass_joint','sum'),mm=('mac','count'),s=('mac','sum')).reset_index()
q=g.merge(qc,how='left',on=B,validate='1:1')
assert (q.pp.fillna(0)==q.P).all() and (q.jj.fillna(0)==q.J).all() and (q.mm.fillna(0)==q.paired).all()
gap_soft=abs(2*q.s.fillna(0)/(q.P+q.R)-q.soft).max()
assert gap_soft<2e-9
assert (p.r21.dropna()<=1+1e-9).all()
assert not p[p['mode'].notna()].duplicated(B+['mode']).any()
same=g[g.spectrum.eq('W')&g.method.isin(['M','MU'])]
for c in ('f1','soft','shape','forecast'):
    assert same.groupby(A)[c].agg(lambda a:a.max()-a.min()).max()<1e-8,c
assert (x[x.spectrum.eq('W')&x.method.eq('M')&x.base.eq('MU')].f1_delta.abs().max()<1e-12)
assert x.freq_f1_response.abs().max()<1e-12
gap_f1=abs(x.f1_delta-x.f1_response-x.f1_catalog).max()
assert gap_f1<1e-12
print('Replayed',len(g),'fits and',len(p),'residues. Max errors',gap,gap_soft,gap_f1,flush=True)
# One row per fit design, plus counts across all methods for diagnostics.
design=g.drop_duplicates(A)
ctl=design.groupby(['dataset','fit','catalog']).agg(fits=('P','size'),nominated=('P','sum'),matched=('paired','sum'),
    references=('R','sum'),no_poles=('empty','sum'),no_matches=('paired',lambda a:(a==0).sum()),
    duplicates=('duplicate','sum'),deficient=('deficient','sum'),ill=('ill','sum'),max_condition=('cond','max'),minimum_gap=('gap','min'))
bad=g.groupby(['dataset','fit','catalog']).agg(nearzero=('nearzero','sum'),refsmall=('refsmall','sum'),
    tied=('ties','sum'),phase_channels=('phase_count','sum'))
export(ctl.join(bad).reset_index(),'conditioning')
export(g[(g['empty']==1)|(g.paired==0)|(g['duplicate']>0)|(g['deficient']>0)|(g.ill>0)|(g.nearzero>0)|(g.refsmall>0)],
       'exceptions')
export(p[(p.tie==1)|(p.small==1)|(p.refsmall==1)],'unstable')
# Finish verification against the archived, independent field score differences.
r0=pd.read_csv(prior/'paired_scores.csv')
r0=r0[r0.anchor.eq('held')]
k0=['batch','case','holdout','db','spectrum','method','base']
a=r0.merge(x[x.dataset.eq('field')],on=k0,validate='1:1')
assert len(a)==432*4
assert abs(a.f1-a.f1_delta).max()<1e-10
assert abs(a.soft-a.soft_delta).max()<1e-8
# Explicit columns separate changing the response with a fixed pole set from changing that set.
def expand(df):
    df=df.copy()
    df['area']=np.where(df.spectrum.eq('W'),'W','color')
    df['kind']=np.where(df.fit=='pooled','fix'+df.catalog,df.fit)
    f=df[(df.fit=='pooled')&(df.method==df.catalog)].copy()
    f['kind']='free'
    return pd.concat([df,f],ignore_index=True)
G=expand(g)
G['nomatch']=(G.paired==0).astype(int)
G['single']=G.method.eq(G.catalog)
G['coverage']=G.paired/G.R.replace(0,np.nan)
G['recall']=G.J/G.R.replace(0,np.nan)
G['absphase']=G.phase
G['amplitude_rel']=G.amp+1.
G['flip']=G.J-G.paired
G['soft_recall']=G['shape'].fillna(0)*G.paired/G.R.replace(0,np.nan)
G['mw']=G.weak_joint/G.weak.replace(0,np.nan)
QG=['f1','soft','freq_f1','R','P','paired','J','unmatched','rejected','coverage','recall','shape','soft_recall',
    'rmac','short_mac','short_amp','short_physical','amp','ampabs','phase','highdim','rank1','forecast','unfit','df','dz','near_both','mw']
def summarize(table,by,cols=QG):
    z=table.groupby(by,dropna=False)
    v=z[cols].mean()
    v.insert(0,'n',z.size())
    if 'paired' in table.columns:
        v['n_nonempty']=z['shape'].count()
        v['denom']=z.R.sum();v['n_paired']=z.paired.sum();v['n_hits']=z.J.sum()
        v['n_reports']=z.P.sum()
        v['n_weak']=z.weak.sum(min_count=1);v['n_weak_hit']=z.weak_joint.sum(min_count=1)
        v['n_near']=z.near_both.count();v['n_near_hit']=z.near_both.sum(min_count=1)
    return v.reset_index()
A0=['dataset','area','kind','method']
export(summarize(G,A0),'summary')
parents=G.groupby(A0+['uid'])[QG].mean().reset_index()
export(parents,'parent_summary')
export(parents.groupby(A0)[QG].mean().reset_index(),'macro')
export(parents.groupby(A0)[QG].count().reset_index(),'macro_denominators')
export(summarize(G,A0+['db']),'by_snr')
export(summarize(G,A0+['db','spectrum']),'by_spectrum')
export(summarize(G[G.dataset.eq('field')],A0+['case']),'by_case')
export(summarize(G[G.dataset.eq('sim')],A0+['cell']),'by_physics')
export(summarize(G,A0+['batch']),'by_batch')
G['nmode']=np.where(G.cell%2==0,6,10)
x['area']=np.where(x.spectrum.eq('W'),'W','color')
QX=[k for k in x if k not in M+['id','base','area']]
DE=['dataset','area','method','base']
export(summarize(x,DE,QX),'decomposition')
export(summarize(x[x.dataset.eq('field')],DE+['case'],QX),'decomposition_by_case')
export(summarize(x,DE+['spectrum','db'],QX),'decomposition_by_noise')
export(summarize(x,DE+['batch'],QX),'decomposition_by_batch')
# Conditions joined at the observation level, then collapsed within each parent.
assert all(s==4 for s in G.groupby(K+['kind','fit_hit']).size())
contrasts=[('M','MU'),('M','Wjoint'),('MU','Wjoint'),('M','raw')]
pairs=[]
ZK=K+['area','kind','fit_hit']
for m,b0 in contrasts:
    z=G[G.method.eq(m)].set_index(ZK)[QG]-G[G.method.eq(b0)].set_index(ZK)[QG]
    pairs.append(z.reset_index().assign(method=m,base=b0))
pairs=pd.concat(pairs,ignore_index=True)
assert not pairs.duplicated(ZK+['method','base']).any()
export(summarize(pairs.drop(columns=['paired']),DE+['kind'],[v for v in QG if v!='paired']),'fixed_deltas')
def byparent(d0,idx,cols):
    return d0.groupby(idx+['uid'])[cols].mean().reset_index()
fp=byparent(pairs,DE+['kind'],QG)
cp=byparent(x,DE,QX)
export(fp,'parent_fixed')
export(cp,'parent_decomposition')
# Bootstrap parents within (batch, cell). No resampling of modes, folds or noise.
rng=np.random.default_rng(278101)
weights=np.zeros((4000,144))
for j in range(3):
    for cell in range(8):
        ix=48*j+8*np.arange(6)+cell
        weights[:,ix]=rng.multinomial(6,[1/6]*6,size=len(weights))
assert (weights.sum(axis=1)==144).all()
def bootstrap(df,key,meas):
    result=[]
    for indices,r in df.groupby(key):
        context=dict(zip(key,indices))
        assert len(r.uid.unique())==len(r)
        y=r[meas].to_numpy(float);ok=np.isfinite(y)
        values=np.nan_to_num(y)
        n=ok.sum(axis=0)
        if context['dataset']=='sim':
            ww=weights[:,r.uid.values]
            den=ww@ok;num=ww@values
            draws=np.divide(num,den,out=np.full_like(num,np.nan),where=den>0)
        for k,v in enumerate(meas):
            if n[k]==0:continue
            valid=y[ok[:,k],k]
            if context['dataset']=='sim':
                ds=draws[:,k];dd=ds[np.isfinite(ds)];lo,hi=np.percentile(dd,[2.5,97.5]);nn=len(dd)
            else:lo=hi=None;nn=0
            result.append(dict(context,metric=v,n=n[k],mean=valid.mean(),lo=lo,hi=hi,positive=(valid>1e-10).sum(),
                         negative=(valid< -1e-10).sum(),draws=nn))
    return pd.DataFrame(result)
ci=bootstrap(fp,DE+['kind'],QG)
decci=bootstrap(cp,DE,QX)
export(ci,'fixed_intervals')
export(decci,'decomposition_intervals')
def slices(t):
    t=t[t.dataset.eq('sim')&t.area.eq('color')]
    return dict(Mx=t[t.spectrum.eq('Mx')],X=t[t.spectrum.eq('X')],R=t[t.spectrum.eq('R')],
         snr0=t[t.db.eq(0)],snr5=t[t.db.eq(5)],sparse=t[(t.cell%2)==0],dense=t[(t.cell%2)==1],
         lowdamp=t[(t.cell%4)<2],highdamp=t[(t.cell%4)>=2],close=t[t.cell>=4],separated=t[t.cell<4])
def subgroup(t,labels,meas,name):
    ans=[]
    for section,subset in slices(t).items():
        res=bootstrap(byparent(subset,labels,meas),labels,meas)
        ans.append(res.assign(subset=section))
    export(pd.concat(ans),name)
subgroup(x,DE,['f1_delta','f1_response','f1_catalog','soft_response','soft_catalog'],'decomposition_slices')
subgroup(pairs[pairs.kind.isin(['free','fixraw','split','force','known'])],
         DE+['kind'],['f1','shape','soft','ampabs','phase','forecast','unfit'],'fixed_slices')
field=pairs[(pairs.dataset=='field')&(pairs.area=='color')]
omit=[]
for case in sorted(field.case.unique()):
    v=field[field.case.ne(case)].groupby(['kind','base','method'])[QG].mean().reset_index()
    omit.append(v.assign(omitted=case))
export(pd.concat(omit),'omit_one')
print('Paired effects ready',len(ci),len(decci),flush=True)
# For every reference explicitly encode the four crossed experiments, including non-nominations.
L=K+['mode']
r=l.copy()
first=p[p.fit.eq('pooled') & p.method.isin(['M','MU'])&p.catalog.isin(['M','MU']) & p['mode'].notna()]
for name,dic,method in [('bb','MU','MU'),('ab','MU','M'),('ba','M','MU'),('aa','M','M')]:
    row=first[(first.method==method)&(first.catalog==dic)]
    fields=['mac','f','z','pass_joint','r21','rmac','amp','phase_mae','s1','ref_s1','tie','small']
    z=row[L+fields].rename(columns={c:name+'_'+c for c in fields})
    r=r.merge(z,how='left',on=L,validate='1:1')
    r[name+'_pass_joint']=r[name+'_pass_joint'].fillna(0).astype('int8')
assert (r.MU.isna()==r.bb_f.isna()).all() and (r.M.isna()==r.aa_f.isna()).all()
r['both']=r.M.notna()&r.MU.notna()
r['ambiguous']=(r.nM>1)|(r.nMU>1)
r['delta']=r.aa_pass_joint-r.bb_pass_joint
r['fr_old']=r.ab_pass_joint-r.bb_pass_joint
r['fr_new']=r.aa_pass_joint-r.ba_pass_joint
r['response']=(r.fr_old+r.fr_new)/2
r['catalog']=r.delta-r.response
r['mac_response']=((r.ab_mac-r.bb_mac)+(r.aa_mac-r.ba_mac))/2
r['mac_catalog']=((r.ba_mac-r.bb_mac)+(r.aa_mac-r.ab_mac))/2
r['area']=np.where(r.spectrum.eq('W'),'W','color')
r['loss']=(r.delta<0).astype(int);r['gain']=(r.delta>0).astype(int)
r['missing']=r.M.isna()
r['class']=np.select([r.M.isna()|r.MU.isna(),~r.aligned.astype(bool),r.ambiguous],
                    ['unpaired','not_mutual','competitor'],default='unambiguous')
r['event']=np.select([r.delta==-1,r.delta==1,r.aa_pass_joint==1],['loss','gain','both'],default='neither')
r['evidence']=np.select([
   ~r.both,(r.ab_pass_joint==r.aa_pass_joint)&(r.ba_pass_joint==r.bb_pass_joint),
   (r.ab_pass_joint==r.bb_pass_joint)&(r.ba_pass_joint==r.aa_pass_joint)],
   ['unpaired','response','catalog'],default='mixed')
r.loc[r.delta.eq(0),'evidence']='unchanged'
r['margin']=np.minimum((r.aa_mac-.8).abs(),(r.bb_mac-.8).abs())
r['fragile']=((r.margin<=.02)&r.both) # descriptive margin only, never changes a decision
cross_hits=r.groupby(K)[['delta','response','catalog']].sum().reset_index()
cross_hits=x[x.method.eq('M')&x.base.eq('MU')].merge(cross_hits,on=K,validate='1:1')
assert len(cross_hits)==1584
for s in ['delta','response','catalog']:assert (cross_hits[s]==cross_hits['J_'+s]).all()
export(r,'matched_references')
export(r.groupby(['dataset','area','event','class','evidence']).agg(n=('fd','size'),aligned=('aligned','sum'),
    fragile=('fragile','sum'),amp_change=('fh_amp','median'),h_change=('fh_change','median'),
    response=('response','sum'),catalog=('catalog','sum')).reset_index(),'flip_types')
v=r[r.area.eq('color')&r.delta.ne(0)]
export(v.groupby(['dataset','event','evidence']).agg(n=('fd','size'),aligned=('aligned','sum'),close_to_cut=('fragile','sum'),
    sensitive=('ambiguous','sum'),unpaired_new=('missing','sum'),response=('response','sum'),catalog=('catalog','sum'),
    median_MAC_response=('mac_response','median'),median_MAC_catalog=('mac_catalog','median')).reset_index(),'flips')
def contrast_table(z,nm):
    export(z.groupby(['dataset','area','case','event','evidence']).size().rename('n').reset_index(),nm)
contrast_table(r,'flips_per_case')
# Only conditionally on both paired and on a one-to-one directly matched candidate pair.
rmatch=r[r.both & r.aligned.eq(1) & ~r.ambiguous]
export(rmatch.groupby(['dataset','area','case']).agg(n=('fd','size'),D_hit=('delta','sum'),losses=('loss','sum'),gains=('gain','sum'),
   d_response=('response','sum'),d_catalog=('catalog','sum'),soft_response=('mac_response','mean'),
   soft_catalog=('mac_catalog','mean'),base=('bb_mac','mean'),new=('aa_mac','mean')).reset_index(),'stable_matches')
field4=r[r.dataset.eq('field')&r.area.eq('color')&r.case.eq('M4')].copy()
rk=['case','holdout','db','spectrum','mode']
rep=field4[field4.batch.isin(['K','Q'])].groupby(rk).loss.sum().reset_index()
rep=rep[rep.loss.eq(2)][rk]
assert len(rep)==8
ex=field4.merge(rep,on=rk,validate='m:1').sort_values(rk+['batch'])
assert len(ex)==24
hist=pd.read_csv(prior/'paired_modes.csv')
hist=hist[(hist.anchor=='held')&(hist.area=='color')&(hist['case']=='M4')&(hist.method=='M')&(hist.base=='MU')&
          (hist.K==-1)&(hist.Q==-1)]
assert len(hist)==8
for b in ['K','Q']:
    q0=ex[ex.batch.eq(b)].merge(hist,on=rk,validate='1:1')
    assert len(q0)==8
    for new,orig in [('bb_mac','from_mac'),('aa_mac','to_mac'),('bb_f','from_freq'),('aa_f','to_freq')]:
        assert np.allclose(q0[new],q0[b+'_'+orig],atol=1e-6,rtol=0,equal_nan=True)
export(ex,'M4_repeated')
example_cols=['batch','holdout','db','spectrum','mode','fd','bb_f','aa_f','bb_mac','ab_mac','ba_mac','aa_mac',
           'evidence','aligned','nM','nMU','fh_mac','fh_change','bb_r21','ab_r21','ba_r21','aa_r21']
export(ex[example_cols],'switches')
extra=ex[K+['mode']].copy()
single=p[p['fit'].eq('split')&p.catalog.eq('raw')&p['mode'].notna()]
fm=extra.merge(single,on=L,how='left')
export(fm,'M4_swap')
print('Archived M4 losses recovered.',flush=True)
# Split the catalog channel again. This is accounting, not a causal effect.
parts2=[]
for new,base0 in contrasts:
    rows2=[]
    for s in [new,base0]:
        aa=pooled[(pooled.method==s)&(pooled.catalog==new)].set_index(K)
        bb=pooled[(pooled.method==s)&(pooled.catalog==base0)].set_index(K)
        D1=aa.R+aa.P;D0=bb.R+bb.P
        qsum=1/D1+1/D0
        t=pd.DataFrame(dict(denominator=(aa.J+bb.J)*(1/D1-1/D0),
          pairing=(aa.paired-bb.paired)*qsum,shape_cut=(bb.rejected-aa.rejected)*qsum,
          proposal_delta=aa.P-bb.P,matched_delta=aa.paired-bb.paired))
        rows2.append(t)
    c0=((rows2[0]+rows2[1])*.5).reset_index()
    parts2.append(c0.assign(method=new,base=base0))
cv=x.merge(pd.concat(parts2),on=K+['method','base'],validate='1:1')
spliterr=(cv.denominator+cv.pairing+cv.shape_cut-cv.f1_catalog).abs().max()
assert spliterr<1e-12
cvcols=['f1_delta','f1_response','f1_catalog','denominator','pairing','shape_cut','proposal_delta','matched_delta']
export(summarize(cv,DE,cvcols),'catalog_effects')
export(summarize(cv[cv.dataset.eq('field')],DE+['case'],cvcols),'catalog_by_case')
export(bootstrap(byparent(cv,DE,cvcols),DE,cvcols),'catalog_intervals')
# Evaluate true physical poles on observed frequency grids, retaining modal strata.
ph=p[(p.fit=='known')&(p.dataset=='sim')].copy()
ph['area']=np.where(ph.spectrum=='W','W','color')
ph['ampabs']=ph.amp.abs()
ph['damping']=np.where((ph.cell%4)<2,'low','high')
ph['count']=np.where((ph.cell%2)==0,'6_modes','10_modes')
assert len(ph)==1152*8*4 and ph['mode'].notna().all()
ph['bin']=np.where(ph.weak.eq(1),'weak',np.where(ph.level< -30,'below_weak','other'))
assert ph.groupby(['uid','mode']).size().eq(32).all()
ss=[]
for cut in ['near','damping','count','bin']:
    ans=ph.groupby(['area','method',cut]).agg(n=('mac','size'),joint=('pass_joint','sum'),recall=('pass_joint','mean'),
        mac=('mac','mean'),phase_mae=('phase_mae','mean'),amp=('amp','mean'),ampabs=('ampabs','mean'),
        median_amp=('amp','median'),fraction=('fraction','mean'),r21=('r21','mean'),
        short_mac=('short_mac','mean'),short_physical=('short_physical','mean')).reset_index()
    ss.append(ans.rename(columns={cut:'level'}).assign(group=cut))
export(pd.concat(ss),'physical_strata')
# Direction and phase error statistics for pre-specified subsets without inflating parent count.
pp=[]
for s,filt in [('all',ph.index==ph.index),('weak',ph.weak==1),('near',ph.near==1),('other',ph.near==0)]:
    pool=ph.loc[filt]
    ckeys=['dataset','area','uid','mode','db','spectrum']
    cols=['mac','pass_joint','r21','phase_mae','amp','ampabs','short_mac']
    for new,base0 in contrasts:
        q=pool[pool.method.eq(new)].set_index(ckeys)[cols]-pool[pool.method.eq(base0)].set_index(ckeys)[cols]
        q=q.reset_index().assign(method=new,base=base0)
        pp.append(bootstrap(byparent(q,DE,cols),DE,cols).assign(subset=s))
export(pd.concat(pp),'physical_intervals')
# Force-weighting has the same proposals. Compare per-hit paired response errors.
co=[]
for second,first0 in [('force','split')]:
    kk=K+['method','area','nom','fit_hit']
    t0=G[G.kind.eq(second)].set_index(kk)[QG]-G[G.kind.eq(first0)].set_index(kk)[QG]
    assert (t0[['freq_f1','P','R','paired','unfit']].abs().max()<1e-12).all()
    t0=t0.reset_index().assign(base=first0)
    co.append(bootstrap(byparent(t0,DE,QG),DE,QG))
export(pd.concat(co),'force_sensitivity')
# Cross-check discontinuous and continuous scores at the condition level.
disc=[]
for where,z in pairs.groupby(DE+['kind']):
    disc.append(dict(zip(DE+['kind'],where),n=len(z),both_better=((z.f1>1e-12)&(z.forecast<0)).sum(),
        better_prediction_worse_modes=((z.f1< -1e-12)&(z.forecast<0)).sum(),
        better_modes_worse_prediction=((z.f1>1e-12)&(z.forecast>0)).sum(),both_worse=((z.f1< -1e-12)&(z.forecast>0)).sum(),
        unchanged_score=(z.f1.abs()<=1e-12).sum()))
export(pd.DataFrame(disc),'tradeoff')
from channel_diagnostics import channel_checks
channel_checks(ph,p,prior,export,bootstrap,byparent,DE,contrasts)
from visualize_fit import plot
plot(out,G,ex,ci,decci)
ledger=json.loads((D/'resdata/budget.json').read_text())
s=dict(teacher=sig[0],head=sig[1],updates=0,nfe_selected=nfe,total_nfe_including_probes=ledger['total_nfe'],source=sorted(commit),
    files={f.name:sha(f) for f in out.iterdir() if f.is_file() and f.suffix not in ('.log',) and f.name!='OK.json'},
    input_archives=hashes,budget=sha(D/'resdata/budget.json'),checks=checks,input_digests=checks//8,verified=replay,records=len(g),
    proposals=count,matched=int(g.paired.sum()),max_mac_drift=float(gap),soft_closure=float(gap_soft),score_closure=float(gap_f1),
    catalog_closure=float(spliterr),bootstraps=4000,seed=278101,field_configurations=6,simulation_parents=144,
    code={n:sha(root/n) for n in ['aggregate.py','channel_diagnostics.py','visualize_fit.py','collect_replay.py','fixed_score.py','polefit.py','run_fixed.py','match_shard.py']})
print('Success',s['records'],s['proposals'],s['verified'],s['updates'],flush=True)
(out/'OK.json').write_text(json.dumps(s,indent=1,allow_nan=False,sort_keys=True)+'\n')
