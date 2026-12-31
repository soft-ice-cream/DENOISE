"""Retrospective, frozen scores only. No data reader, network or training code.

The exported ETH rows are summaries of complete first-eight Test groups. They
can also be regenerated from the Stage B workers with --from-folds DIR.
Run without arguments for a read-only numerical check of the released review.
"""
from pathlib import Path
import argparse
import hashlib
import io
import json
import os
import subprocess

for key in ('MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[key]='1'
import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
B=HERE.parent
H=B.parent
ROOT=HERE.parents[5]
A=B/'eth_multi_sensor'
E=B/'eb_calib'
RES=HERE/'results'
PIN='db3c865ffc92e48943bdd6e50f212bbea1be7029'
DRAW=4000
SEED=298021
EB='B2-TimeOnly+EB+Protect'
P='B2-TimeOnly+Protect'
ST='SC-Tune'
W='Wsingle'
RAW='Raw'
METRICS=['f1','J','U','rejected','df','dz','mac','mac_p10','loh','amp_db','phase_deg']
CI_METRICS=['f1','J','U','rejected','dz','mac','mac_p10','loh','amp_db','phase_deg']
KEY=['test','db','spectrum','K','method']
DATA='eth_gate3_tests.csv'
SOURCES={}


def digest(x):
    return hashlib.sha256(x).hexdigest()


def blob(path):
    name=path.relative_to(ROOT).as_posix()
    # Sparse checkouts may only have the historical Git object.
    raw=path.read_bytes() if path.is_file() else subprocess.check_output(
        ['git','show',PIN+':'+name],cwd=ROOT)
    SOURCES[name]=digest(raw)
    return raw


def readj(p):
    return json.loads(blob(p))


def csv(p):
    return pd.read_csv(io.BytesIO(blob(p)),float_precision='round_trip')


def sealed(p,seal,base=ROOT):
    assert digest(blob(p))==seal['sha256'][p.relative_to(base).as_posix()],p
    return csv(p)


def write_bytes(d):
    return d.to_csv(index=False,lineterminator='\n').encode()


def confirm(label,a,b,eps=1e-8):
    x,y=np.asarray(a,dtype=float),np.asarray(b,dtype=float)
    assert x.shape==y.shape and np.isfinite(x).all() and np.isfinite(y).all(),label
    gap=float(np.max(np.abs(x-y)))
    assert gap<eps,(label,gap)
    return gap


def boards():
    eb=readj(E/'EB_CALIB_SEAL.json')
    f=readj(B/'FULL25K_SEAL.json')
    vv=B/'b2_v2'
    v=readj(vv/'B2V2_STAGE1_SEAL.json')
    for name,h in eb['sha256'].items():
        assert digest(blob(ROOT/name))==h,name
    for prefix in ('M0','PROBE3K','ABLATION3K','FULL25K','DIAG25K','B2V2_STAGE1'):
        base=vv if prefix=='B2V2_STAGE1' else B
        seal=readj(base/('SEAL.json' if prefix=='M0' else prefix+'_SEAL.json'))
        report=base/(prefix+'_REPORT.md')
        key=report.relative_to(vv if base==vv else ROOT).as_posix()
        assert digest(blob(report))==seal['sha256'][key],key
    frozen=readj(A/'results/data_manifest.json')['frozen_sha256']
    for i in (0,1):
        path=B/'results/full25k'/f'B2-TimeOnly-s{i}-step25000-ema.pt'
        name=path.relative_to(ROOT).as_posix()
        assert digest(blob(path))==f['sha256'][name]==eb['sha256'][name]==frozen[name]
    for path in (E/'eb_core.py',H/'sc_joint_ema/single.py'):
        name=path.relative_to(ROOT).as_posix()
        assert digest(blob(path))==eb['sha256'][name]==frozen[name]
    for seal in (eb,f,v):
        assert seal['strict_single_channel'] and not seal.get('third_specimen_accessed',False)
    assert eb['training']==0 and eb['endpoint']=='outZ'
    tol=max(eb['baseline_errors_pp'].values())
    assert len(eb['baseline_errors_pp'])==18 and tol<.05
    b=sealed(E/'results/eb_5db.csv',eb)
    orig=sealed(B/'results/full25k_summary.csv',f)
    v2=sealed(vv/'results/stage1_summary.csv',v,vv)
    # stage_summary groups away db/cal after asserting Added, 5 dB and L4.
    # Validate the frozen reducer before restoring these omitted labels in memory.
    reducer=blob(vv/'verify_stage1.py')
    assert digest(reducer)==v['sha256']['verify_stage1.py']
    assert b'x.db.eq(5).all() and x.cal.eq("L4").all() and x.kind.eq("Added").all()' in reducer
    assert v2.db.dropna().eq(5).all() and v2.cal.dropna().eq('L4').all()
    v2=v2.fillna({'db':5,'cal':'L4'})
    hist=csv(H/'sc_joint_ema/summary/conditions.csv')
    hist=hist.query("kind=='Added' and db==5 and cal=='L4' and gate==3 and spectrum in ['W','Mx','X']")
    hist=hist.rename(columns={'model':'method','forecast':'loh_err','J':'matched'})
    hist['method']=hist.method.replace({'Ws':W,'SA':'SC-A','ST':ST,'C':'SC-MC','raw':RAW})
    primary=lambda d:d.query("gate==3 and db==5 and cal=='L4' and spectrum in ['W','Mx','X']")
    b=primary(b)
    common=['panel','spectrum','method']
    feats=['f1','matched','unmatched','loh_err']
    base=b[b.method.isin([W,'SC-MC','SC-A',ST])].set_index(common).sort_index()
    assert len(base)==36
    for df in (primary(orig),hist,primary(v2)):
        other=df.set_index(common).loc[base.index]
        confirm('historical baselines',base[feats],other[feats])
    d=pd.concat([b,primary(orig[orig.method.str.startswith('B2')]),
                 primary(v2[v2.method.str.startswith('B2-v2')]),hist[hist.method==RAW]])
    assert not d.duplicated(common).any()
    assert d.groupby('method').size().eq(9).all()
    d=d[common+feats+['weak_pct']].sort_values(common).reset_index(drop=True)
    rows=[]
    for (panel,m),a in d.groupby(['panel','method']):
        for spec in ['W','Mx','X','Mx+X','W+Mx+X']:
            sub=a[a.spectrum.isin(spec.split('+'))]
            rows.append(dict(panel=panel,method=m,spectra=spec,**sub[feats+['weak_pct']].mean()))
    out=pd.DataFrame(rows)
    for method in (RAW,W,ST):
        ref=out[out.method==method].set_index(['panel','spectra'])
        for k in ['f1','unmatched','loh_err']:
            out[k+'_minus_'+method]=out[k].to_numpy()-ref.loc[
                pd.MultiIndex.from_frame(out[['panel','spectra']]),k].to_numpy()
    def check(p,s,k,op,allow):
        block=out[(out.panel==p)&(out.spectra==s)].set_index('method')
        value=block.at[EB,k]
        baseline=block.at[W,k]
        limit=baseline+allow
        gap=limit-value if op=='<=' else value-limit
        return dict(panel=p,spectra=s,metric=k,candidate=value,Wsingle=baseline,
                    rule=op,limit=limit,signed_margin=gap,passed=gap>0 if op=='>' else gap>=0)
    gates=pd.DataFrame([check('T','Mx+X','f1','>',0),check('T','W','f1','>=',0),
        *[check(p,'W+Mx+X','f1','>=',0) for p in ('Q','F')],
        *[check(p,'W+Mx+X','unmatched','<=',.30) for p in ('T','Q')]])
    g=sealed(E/'results/eb_guard.csv',eb)
    gh=csv(H/'sc_joint_ema/summary/guard.csv')
    gh=gh[gh.spectrum.isin(['Mx','X'])].copy()
    gh['method']=gh.method.replace({'C':'SC-MC','ST':ST,'SA':'SC-A'})
    guards=pd.concat([g,gh,sealed(B/'results/full25k_guard.csv',f),
        sealed(vv/'results/stage1_guard.csv',v,vv)],ignore_index=True)
    assert set(guards.spectrum)=={'Mx','X'}
    assert not guards.duplicated(['method','db','kind','spectrum','cal','metric']).any()
    assert guards.groupby(['method','metric']).size().eq(10).all()
    for metric,side,limit in [('f1','lo',-1),('weak','lo',-2),('forecast','hi',5),('energy','hi',1.05)]:
        t=guards[guards.metric==metric]
        ok=t[side]>=limit if side=='lo' else t[side]<=limit
        assert (ok==t['pass'].astype(bool)).all()
    counts=guards.groupby(['method','metric'])['pass'].sum().unstack()
    counts['total']=counts.sum(axis=1)
    for kind in ('Probe','Added'):
        counts[kind]=guards[guards.kind==kind].groupby('method')['pass'].sum()
    failures=g[(g.method==EB)&(g['pass']==0)]
    assert len(failures)==1 and counts.at[EB,'total']==39
    stats=dict(max_baseline_error_pp=tol,eb_seal_files_verified=len(eb['sha256']),
               earlier_reports_verified=6,identical_timeonly_checkpoints=2,
               guard_failure=failures.iloc[0][
        ['db','cal','spectrum','metric','delta','lo','hi','limit']].to_dict())
    return {'qtf.csv':out,'b2_margins.csv':gates,'guard_counts.csv':counts.reset_index()},stats


def provenance():
    current=readj(A/'ETH_MULTI_SENSOR_SEAL.json')
    assert current['stage']=='B_complete' and current['third_specimen_sealed']
    assert current['training']==0 and current['third_specimen_accessed'] is False
    for key,h in current['sha256'].items():
        assert digest(blob(A/key))==h,key
    metadata=readj(A/'results/schema_audit.json')['tests']
    old=csv(ROOT/'outputs/eth_frame/impact_files.csv')
    prior=csv(H.parent/'artifacts/ethstats/unperturbed.csv')
    assert len(old)==32 and len(metadata)==32
    assert set(old.sha256)|set(old.txt_sha256)==set(current['external_files_sha256'].values())
    assert len(set(current['external_files_sha256'].values()))==64
    used=set(prior.test)
    assert used=={9,15,26}
    pairs={}
    for v in metadata:
        pairs.setdefault(tuple(v['nodes']),[]).append(v['test'])
    assert len(pairs)==16
    for ids in pairs.values():
        assert len(ids)==2 and {metadata[i-1]['input_axis'] for i in ids}=={'+x','+y'}
    clean=[i for i in range(1,33) if i not in used]
    held=[ids for ids in pairs.values() if not set(ids)&used]
    assert len(held)==13
    facets={'all32':[[i] for i in range(1,33)],
            'exact28':[[v['test']] for v in metadata if v['detected']==8],
            'layout16':list(pairs.values()),'omit3_tests29':[[i] for i in clean],
            'omit3_layout13':held}
    return facets,dict(old_and_current_hash_matches=64,prior_scored_tests=sorted(used),
                       prior_scored_hits=len(prior),stage_b_sha256_verified=len(current['sha256']))


def export(folder):
    rows=[]
    for stage in ('native','stress'):
        for i in range(1,33):
            d=json.loads((folder/f'{stage}_{i}.json').read_text(encoding='utf8'))
            for p,h in d['code'].items():
                assert digest(blob(A/p))==h
            for r in d['rows']:
                assert r['test']==i
                if r['gate']==3 and r['offset']==0:
                    rows.append({k:r.get(k) for k in KEY+METRICS})
    return pd.DataFrame(rows).sort_values(KEY).reset_index(drop=True)


def groups(x):
    assert len(x)==3712 and not x.duplicated(KEY).any()
    assert set(x.method)=={RAW,W,*[m+'-s'+i for m in (ST,P,EB) for i in '01']}
    assert x.groupby(KEY[1:]).size().eq(32).all()
    agg=[x]
    for m in (ST,P,EB):
        seeds=x[x.method.isin([m+'-s0',m+'-s1'])].groupby(KEY[:-1])
        assert seeds.size().eq(2).all()
        avg=seeds[METRICS].mean().where(seeds[METRICS].count()==2)
        agg.append(avg.reset_index().assign(method=m))
    d=pd.concat(agg,ignore_index=True)
    assert d.loc[d.K<8,'loh'].notna().all() and d.loc[d.K==8,'loh'].isna().all()
    return d


def weight(n):
    idx=np.random.default_rng(SEED).integers(n,size=(DRAW,n))
    return np.stack([np.bincount(r,minlength=n) for r in idx]).astype(float)


def ci(w,d):
    n=w@np.isfinite(d).astype(float)
    boot=np.divide(w@np.nan_to_num(d),n,out=np.full(n.shape,np.nan),where=n>0)
    return np.nanquantile(boot,[.025,.975],axis=0)


def validate(d,facets):
    # The worker files were temporary, not themselves the signed deliverable.
    # Cross-check the summarized rows against both original panels and frozen CIs.
    ref=pd.concat([csv(A/'results/eth_native.csv'),csv(A/'results/eth_khit_curve.csv')])
    ref=ref[ref.gate==3].set_index(['panel']+KEY[1:])
    diffs=[];bounds=[]
    for panel in ('all32','exact28'):
        ids=[i[0] for i in facets[panel]]
        w=weight(len(ids))
        by={k:x.sort_values('test').set_index('test') for k,x in d[d.test.isin(ids)].groupby(KEY[1:])}
        for key,a in by.items():
            assert list(a.index)==ids
            r=ref.loc[(panel,)+key]
            assert r.n==len(ids)
            cols=[k for k in METRICS if not (k=='loh' and key[2]==8)]
            diffs.append(confirm('published means',a[cols].mean(),r[cols]))
            if key[0]==0:continue
            base=by[key[:-1]+(RAW,)]
            cols=[k for k in cols if k in CI_METRICS]
            for prefix,vals in [('',a[cols]),('delta_',a[cols]-base[cols])]:
                lo,hi=ci(w,vals.to_numpy())
                for suffix,z in [('_lo',lo),('_hi',hi)]:
                    label=[prefix+c+suffix for c in cols]
                    bounds.append(confirm('published intervals',z,r[label]))
    assert len(diffs)==len(ref)==310
    return dict(eth_published_rows=len(ref),max_mean_error=max(diffs),
                max_interval_error=max(bounds),interval_endpoint_vectors=len(bounds))


def compare(d,facets):
    rows=[]
    indexed={k:t.set_index('test')[METRICS].sort_index() for k,t in d.groupby(KEY[1:])}
    for facet,clusters in facets.items():
        w=weight(len(clusters))
        for (db,sp,k,m),x in indexed.items():
            focus=db==5 and sp=='HetColor'
            if m!=EB and not (facet=='all32' and m in (EB+'-s0',EB+'-s1') and (focus or not db)):
                continue
            if facet not in ['all32','layout16'] and db and not focus:continue
            refs=[(k,b) for b in (RAW,W,ST,P)]
            if db:refs.extend((j,RAW) for j in [1,2,4,8] if j!=k)
            for j,b in refs:
                # LOH requires a hammer unused by the fit. No K8 observation exists.
                # For K<8 each original impact is held out equally often within
                # its Test. Cross-K contrasts compare the two CV means, not
                # identical held-out splits. Raw K=8 has no such measurement.
                cols=[c for c in METRICS if not (c=='loh' and j==8)]
                y=indexed[(db,sp,j,b)]
                diff=x[cols]-y[cols]
                z=diff.to_numpy()
                samples=z[np.array(clusters)-1].mean(axis=1)
                assert np.isfinite(samples).all()
                lo,hi=ci(w,samples)
                ids=sum(clusters,[])
                out=dict(panel=facet,clusters=len(clusters),tests=len(ids),db=db,spectrum=sp,
                    method=m,K=k,baseline=b,base_K=j,
                    f1_win_tests=int((diff.loc[ids,'f1']>1e-10).sum()),
                    f1_tie_tests=int((diff.loc[ids,'f1'].abs()<=1e-10).sum()))
                for c,mean,l,h in zip(cols,samples.mean(0),lo,hi):
                    out['d_'+c]=mean
                    out['lo_'+c]=l
                    out['hi_'+c]=h
                rows.append(out)
    paired=pd.DataFrame(rows)
    assert not paired.duplicated(['panel','db','spectrum','method','K','baseline','base_K']).any()
    # Reconstruct all twelve published primary F1 interpolations independently.
    eff=csv(A/'results/eth_keff_summary.csv')
    primary=eff[(eff.panel=='all32')&(eff.method==EB)&(eff.gate==3)&(eff.metric=='f1')]
    assert len(primary)==12
    checks=[]
    for r in primary.itertuples():
        key=(r.db,r.spectrum)
        raw=np.stack([indexed[key+(k,RAW)].f1.to_numpy() for k in [1,2,4,8]],axis=1)
        candidate=indexed[key+(r.K,EB)].f1.to_numpy()
        curve=raw.mean(axis=0)
        assert (np.diff(curve)>0).all() and curve[0]<candidate.mean()<curve[-1]
        point=2**np.interp(candidate.mean(),curve,np.arange(4))
        assert abs(float(r.K_eff)-point)<5.01e-5
        rec=dict(db=r.db,spectrum=r.spectrum,K=r.K,F1=candidate.mean(),K_eff=point)
        for j,k in enumerate([1,2,4,8]):
            row=paired[(paired.panel=='all32') & (paired.method==EB) & (paired.baseline==RAW) &
                       (paired.spectrum==r.spectrum) & (paired.db==r.db) &
                       (paired.K==r.K)&(paired.base_K==k)].iloc[0]
            rec[f'Raw{k}']=curve[j]
            rec[f'd{k}']=row.d_f1
            rec[f'lo{k}']=row.lo_f1
            rec[f'hi{k}']=row.hi_f1
        checks.append(rec)
    return {'eth_paired.csv':paired,'hit_targets.csv':pd.DataFrame(checks)}


def recovery(d):
    """Describe the price of recovering more nominations, without a new gate."""
    audit=readj(A/'results/ref_modal_audit.json')
    assert audit['choice']=='exp20'
    groups=audit['groups']
    nref=np.array([len(groups[str(i)]['reference']) for i in range(1,33)])
    assert nref.sum()==309 and sum(len(g['long']) for g in groups.values())==308
    assert sum(g['exp20']['matched'] for g in groups.values())==259
    lookup={k:x.set_index('test').sort_index()[METRICS] for k,x in d.groupby(KEY[1:])}
    native=lookup[(0,'native',1,RAW)]
    rows=[]
    w=weight(32)
    for (db,sp,k,m),x in lookup.items():
        if m not in (RAW,W,ST,P,EB) or k>2:
            continue
        y=lookup[(db,sp,k,RAW)]
        a=x-y
        assert (x.index==np.arange(1,33)).all() and np.isfinite(a).all().all()
        # U and rejected count different types of non-hit proposals.
        # These counts do not replace the frozen mean-of-folds F1.
        good=(a.f1>1e-10)&(a.loh<-1e-10)
        row=dict(db=db,spectrum=sp,K=k,method=m,tests=len(x),
                 f1_gain_tests=int((a.f1>1e-10).sum()),
                 loh_gain_tests=int((a.loh<-1e-10).sum()),
                 joint_gain_tests=int(good.sum()),
                 joint_gain_phase_worse=int((good&(a.phase_deg>1e-10)).sum()),
                 missed_reference_mean=float((nref-x.J).mean()),
                 nonhit_prediction_mean=float((x.U+x.rejected).mean()),
                 **x.mean().to_dict())
        # Only K=1 is observed for native; compare with the original native
        # raw single blow, not with a hypothetical noiseless experiment.
        if k==1:
            gap=x.f1.to_numpy()-native.f1.to_numpy()
            lo,hi=ci(w,gap)
            row.update(f1_minus_native=gap.mean(),lo_minus_native=lo,hi_minus_native=hi)
            if db:
                loss=native.f1.to_numpy()-y.f1.to_numpy()
                gains=a.f1.to_numpy()
                assert (w@loss>0).all()
                lo,hi=np.quantile(100*(w@gains)/(w@loss),[.025,.975])
                row.update(f1_lost_by_addition=loss.mean(),
                           lost_f1_recovered_pct=100*gains.mean()/loss.mean(),
                           recovered_lo=lo,recovered_hi=hi)
        rows.append(row)
    return {'eth_recovery.csv':pd.DataFrame(rows)}


def simultaneous(d,facets,paired):
    """Exploratory within-family F1 bands. All 12 settings share each draw."""
    table={key:t.set_index('test').f1.sort_index() for key,t in d.groupby(KEY[1:])}
    idx=np.array(facets['layout16'])-1
    assert idx.shape==(16,2) and sorted(idx.ravel())==list(range(32))
    w=weight(len(idx))
    rows=[]
    for control,factor in ((RAW,1),(RAW,2),(RAW,4),(W,1),(ST,1)):
        diffs={(db,sp,k):x-table[(db,sp,k*factor,control)]
               for (db,sp,k,m),x in table.items() if db>0 and m==EB}
        frame=pd.DataFrame(diffs)
        layout=frame.to_numpy()[idx].mean(axis=1)
        assert layout.shape==(16,12) and np.isfinite(layout).all()
        point=layout.mean(axis=0)
        boot=(w@layout)/len(idx)
        # One fixed bootstrap SD for each contrast, not a nested studentized CI.
        sd=boot.std(axis=0,ddof=1)
        assert (sd>0).all()
        cutoff=np.quantile(np.max(np.abs((boot-point)/sd),axis=1),.95)
        ref=paired[(paired.panel=='layout16') & (paired.method==EB) &
                   (paired.baseline==control) & (paired.base_K==paired.K*factor) &
                   (paired.db>0)].set_index(['db','spectrum','K']).loc[frame.columns]
        confirm('layout means',point,ref.d_f1)
        confirm('pointwise bounds',np.quantile(boot,[.025,.975],axis=0).T,
                ref[['lo_f1','hi_f1']])
        for j,(db,sp,k) in enumerate(frame.columns):
            rows.append(dict(baseline=control,factor=factor,db=db,spectrum=sp,K=k,
                base_K=k*factor,layouts=len(idx),family_size=len(diffs),d_f1=point[j],
                lo_pointwise=ref.iloc[j].lo_f1,hi_pointwise=ref.iloc[j].hi_f1,
                bootstrap_sd=sd[j],max_standardized_cutoff=cutoff,
                lo_simultaneous=point[j]-cutoff*sd[j],hi_simultaneous=point[j]+cutoff*sd[j]))
    return {'eth_f1_bands.csv':pd.DataFrame(rows)}


def main():
    assert __debug__
    ap=argparse.ArgumentParser()
    ap.add_argument('--from-folds',type=Path,help='Optional Stage B worker directory')
    ap.add_argument('--write',action='store_true',help='Only writes this review folder')
    args=ap.parse_args()
    results,stats=boards()
    facets,provenance_stats=provenance()
    if args.from_folds:
        raw=write_bytes(export(args.from_folds))
        if (RES/DATA).exists():assert raw==(RES/DATA).read_bytes()
    else:raw=(RES/DATA).read_bytes()
    d=groups(pd.read_csv(io.BytesIO(raw),float_precision='round_trip'))
    checks=validate(d,facets)
    results.update(compare(d,facets))
    results.update(recovery(d))
    results.update(simultaneous(d,facets,results['eth_paired.csv']))
    files={DATA:raw,**{name:write_bytes(t) for name,t in results.items()}}
    audit=dict(evidence_commit=PIN,training=0,model_calls=0,third_specimen_accessed=False,
               third_specimen_sealed=True,gate=3,post_hoc=True,bootstrap=dict(seed=SEED,reps=DRAW),
               **stats,**provenance_stats,**checks,
               source_sha256=dict(sorted(SOURCES.items())),script_sha256=digest(Path(__file__).read_bytes()),
               tables_sha256={k:digest(v) for k,v in files.items()})
    files['audit.json']=(json.dumps(audit,indent=2,sort_keys=True,allow_nan=False)+'\n').encode()
    if args.write:RES.mkdir(exist_ok=True)
    for name,data in files.items():
        path=RES/name
        if args.write:path.write_bytes(data)
        assert path.read_bytes()==data,name
    print('Verified historical comparators, original ETH tables, paired contrasts and F1 inversion.')
    print(checks)
    print(results['b2_margins.csv'].to_string(index=False))
    print({name:len(data) for name,data in files.items()})


if __name__=='__main__':main()
