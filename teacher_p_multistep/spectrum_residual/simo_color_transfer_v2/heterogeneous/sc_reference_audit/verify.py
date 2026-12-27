"""Independent reduction from sealed archives and exported ledgers in a clean job."""
from pathlib import Path
import json,sys,os,hashlib
import pandas as pd
import numpy as np

D=Path('results')
S=Path('../sc_joint_ema')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(k):return pd.read_csv(D/(k+'.csv.gz' if (D/(k+'.csv.gz')).exists() else k+'.csv'),low_memory=False)
def earlier(k):return pd.read_csv(S/'summary'/(k+'.csv'))
def close(a,b):
    np.testing.assert_allclose(a,b,atol=1e-8,rtol=0,equal_nan=True)
def compact(x,cols):
    return json.loads(x[cols.split()].to_json(orient='records',double_precision=8))

def verify():
    inputs=json.loads((D/'inputs.json').read_text())
    for k,h in inputs.items(): assert sha(Path(k))==h,k
    d,r,e,f=[read(k) for k in ['folds','references','flows','fixed']]
    assert d.fid.is_unique and not d.duplicated(['panel','uid','case','holdout','contrast','seed']).any()
    assert not r.duplicated(['fid','ref']).any() and not f.duplicated(['fid','ref','table']).any()
    assert set(d.seed)=={-1,0,1}
    ix=d.set_index('fid')
    g=r.groupby('fid')
    close(g.size().reindex(ix.index),ix.R)
    for side in 'BU':
        close(g[side.lower()].count().reindex(ix.index),ix[side+'paired'])
        close(g['h'+side].sum().reindex(ix.index),ix[side+'J'])
        close(ix[side+'P']-ix[side+'paired'],ix[side+'unmatched'])
        close(e.groupby('fid')[side.lower()].count().reindex(ix.index,fill_value=0)-
              e[e.state==('to_free' if side=='B' else 'to_paired')].groupby('fid').size().reindex(ix.index,fill_value=0),
              ix[side+'unmatched'])
        close(ix[side+'extra'],ix['only'+side]+ix.common)
    pp=200*(d.UJ/(d.R+d.UP)-d.BJ/(d.R+d.BP))
    close(pp,d.total)
    close(pp,d.G+d.N+d.free)
    close(pp,d.hits+d['size'])
    close(pp,d.same+d.switch+d.entry+d.free)
    close(g.pp.sum().reindex(ix.index)+e.groupby('fid').pp.sum().reindex(ix.index,fill_value=0),ix.total)
    close(d.dE,d.born+d.to_free-d.gone-d.to_paired)
    close(d.free,-100*d.dE*(d.UJ+d.BJ)/(d.R+d.UP)/(d.R+d.BP))
    # Audit original per-method endpoints independently of the pairing code.
    src=[]
    for path in sorted((S/'artifacts').glob('[QTF]*/*/scores.csv.gz')):
        a=pd.read_csv(path)
        src.append(a[(a.gate==3)&(a.archive==0)])
    a=pd.concat(src)
    key=['panel','uid','case','holdout']
    for method,c in [('base','B'),('method','U')]:
        z=d.merge(a[key+['method','P','J','f1','unmatched','weak_joint','weak','extra','R','forecast']].rename(
            columns={'method':'name','R':'refs'}),left_on=key+[method],right_on=key+['name'],validate='m:1')
        assert len(z)==len(d)
        for k in ['P','J','unmatched','weak_joint','weak','extra']:close(z[k],z[c+k])
        close(z.refs,z.R)
        close(z.forecast,z['forecast'+c])
        close(100*z.f1,z.baseF if c=='B' else z.endF)
    phys=d[d.panel!='Q']
    q=d[d.panel=='Q']
    assert len(q)==384*4*2+1152*2+576
    assert q.uid.nunique()==96 and q.cluster.nunique()==12
    core=phys[phys.spectrum!='W']
    events={}
    for pn,n,nr,nlost,ngain,unique,sites in [('T',216,1356,92,55,21,6),('F',576,7872,222,385,130,16)]:
        v=core[core.panel==pn]
        assert len(v)==n and v.site.nunique()==sites and len(phys[phys.panel==pn])==n*4//3
        b=r[r.fid.isin(v.fid)]
        assert len(b)==nr
        common=b[b.category.isin(['switch','same'])]
        loss=common[common.hB>common.hU]
        assert (len(loss),sum(common.hB<common.hU),loss.unique.sum())==(nlost,ngain,unique)
        events[pn]=[nr,nlost,ngain,unique]
        for col in ['WW','WU','UW','UU']:
            t=earlier('cells')
            close(v[col].mean(),100*t[(t.family=='single')&(t.panel==pn)&(t.cell==col)].f1.item())
    close(core.WW,core.baseF)
    close(core.UU,core.endF)
    close(core['input'],(core.WU-core.WW+core.UU-core.UW)/2)
    close(core['table']+core['input'],core.total)
    close(core['input'],f.groupby('fid').pp.sum().reindex(core.fid,fill_value=0))
    close(core.ambiguous+core.clear_same+core.clear_switch,core.same+core.switch)
    for table,side in [('W','B'),('U','U')]:
        x=f[f.table==table]
        close(x.groupby('fid').size().reindex(core.fid,fill_value=0),core[side+'paired'])
        close(x.pp,100*((x.U>=.8).astype(int)-(x.B>=.8).astype(int))/(x.fid.map(ix.R)+x.fid.map(ix[side+'P'])))
    t=read('tails')
    m=t[(t.subset=='all')&(t.spectrum=='color')]
    for row in earlier('continuous').query("family=='single'").itertuples():
        v=m[(m.panel==row.panel)&(m.table==row.table)&(m.scope==row.scope)&(m.seed==str(row.seed))].iloc[0]
        for k in ['mean','n','loss','gain']: close(v[k],getattr(row,k))
        close(v.p50,row.median)
        a=f[(f.panel==row.panel)&(f.seed==row.seed)&(f.table==row.table)]
        if row.scope=='isolated':a=a[a.isolated==1]
        a=a.sort_values('delta')
        w=np.clip(.05*len(a)-np.arange(len(a)),0,1)
        neg=(-a.delta).clip(lower=0)
        close(w@neg/neg.sum(),v.tail5_share)
    conditions=earlier('conditions')
    for (pn,spec),x in phys.groupby(['panel','spectrum']):
        for method,k in [('ST','endF'),('Ws','baseF')]:
            a=conditions[(conditions.panel==pn)&(conditions.gate==3)&(conditions.spectrum==spec)&(conditions.model==method)]
            close(a.f1.item(),x[k].mean())
    ci=read('intervals')
    old=earlier('intervals')
    matched=0
    for row in ci[ci.spectrum!='color'].itertuples():
        metric={'total':'f1','weak':'weak','dE':'unmatched','forecast_rel':'forecast'}.get(row.metric)
        if metric is None:continue
        model,base=row.contrast.split('-')
        a=old[(old.method==model)&(old.baseline==base)&(old.kind==row.kind)&(old.spectrum==row.spectrum)&
              (old.metric==metric)&(old.db==(5 if row.kind=='Added' else 30))&(old.cal==('L4' if row.kind=='Added' else 'L16'))]
        v,=a.itertuples()
        close([row.value,row.lo,row.hi,row.valid],[v.delta,v.lo,v.hi,v.valid])
        matched+=1
    assert matched==68,matched
    w=q[q.kind=='Added']
    for side in 'BU':
        weak=r[r.fid.isin(w.fid)&(r.weak==1)].groupby('fid')
        close(weak.size().reindex(w.fid,fill_value=0),w[side+'weak'])
        close(weak['h'+side].sum().reindex(w.fid,fill_value=0),w[side+'weak_joint'])
    probe=q[(q.kind=='Probe')&(q.contrast=='ST-Ws')]
    # Eight is a panel mean. Each parent has its own truth set.
    assert len(probe)==1152 and probe.R.mean()==8
    all_probe=q[q.kind=='Probe']
    close(all_probe.UJ,all_probe.R)
    close(all_probe.BJ,all_probe.R)
    truth_counts=probe.groupby('uid').R.first().value_counts().sort_index()
    assert probe.groupby('uid').R.nunique().eq(1).all()
    for row in earlier('all_probe').itertuples():
        if row.model in ['ST','Ws','raw']:
            x=q[(q.kind=='Probe')&(q.contrast==('ST-raw' if row.model=='ST' else 'Ws-raw'))]
            c='B' if row.model=='raw' else 'U'
            close([x[c+'unmatched'].mean(),x[c+'extra'].mean()],[row.unmatched,row.extra])
    err=abs(pp-(d.same+d.switch+d.entry+d.free)).max()
    return dict(folds=len(d),references=len(r),flow_rows=len(e),fixed_rows=len(f),events=events,
                probe_parents_by_R={str(k):int(n) for k,n in truth_counts.items()},
                input_files=len(inputs),original_intervals=matched,max_abs_error_pp=float(err))

if __name__=='__main__':
    assert __debug__
    check=verify()
    print('::notice::Independent checks passed '+str(check),flush=True)
    seal=Path('SEAL.json')
    files={str(p):sha(p) for p in sorted(D.iterdir())}
    code={str(p):sha(p) for p in [Path('PLAN.md'),*sorted(Path().glob('*.py')),
          Path('../../../../../.github/workflows/audit-spectrum-simoc2-ref.yml')]}
    if sys.argv[1]=='release':
        assert not seal.exists()
        data=dict(run=os.environ['GITHUB_RUN_ID'],attempt=os.environ['GITHUB_RUN_ATTEMPT'],
                  commit=os.environ['GITHUB_SHA'],teacher=0,forward=0,training=0,lsfd=0,plscf=0,
                  files=files,code=code,checks=check)
        seal.write_text(json.dumps(data,sort_keys=True,indent=2)+'\n')
    else:
        data=json.loads(seal.read_text())
        assert files==data['files'] and code==data['code'] and check==data['checks']
