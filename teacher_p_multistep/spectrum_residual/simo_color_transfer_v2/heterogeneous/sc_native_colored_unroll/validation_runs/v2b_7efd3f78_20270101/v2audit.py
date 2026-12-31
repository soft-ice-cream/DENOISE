"""Reconstruct paired estimates and the four-column family from audited layout tables only."""
from pathlib import Path
from collections import defaultdict
import hashlib
import json
import csv
import numpy as np


def sensitivity(a,tests,layout_rows,tab):
    """Second implementation of all V2c stratifications, from the committed Test rows."""
    numeric=lambda row: (int(row['test']),int(row['realization']))
    old=defaultdict(list)
    labels=('condition','candidate','baseline')
    for r in tests:
        old[tuple(r[k] for k in labels)].append(r)
    assert len(old)==42
    data={}
    for case,group in old.items():
        group.sort(key=numeric)
        assert [numeric(v) for v in group]==[(i,j) for i in range(1,33) for j in range(1,5)]
        assert all(v['layout']=='L%02d'%((int(v['test'])+1)//2) for v in group)
        code,x,y=case
        linked=sorted(tab[(code,'3','R4_short',x,y)],key=lambda z:z['layout'])
        for key in ('f1','loh','J','U','rejected','bad'):
            vec=[]
            for letter in ('x','y'):
                col=key+'_'+letter
                block=np.array([float(r[col]) for r in group]).reshape(32,4)
                expected=np.array([float(r[col]) for r in linked])
                assert np.max(abs(block.reshape(16,8).mean(1)-expected))<1e-9
                vec.append(block)
            data[case+(key,)]=vec[0]-vec[1]
    hits=defaultdict(list)
    for r in layout_rows:
        hits[r['condition'],r['candidate'],r['block']].append(r)
    assert len(hits)==48 and len(layout_rows)==6144
    for seq in hits.values():
        seq.sort(key=numeric)
        assert [numeric(v) for v in seq]==[(i,j) for i in range(1,33) for j in range(1,5)]
    with (a.parents[1]/'validation_plan_20261231/design/eth_layouts.csv').open(encoding='utf-8-sig',newline='') as f:
        layout=list(csv.DictReader(f))
    use={k:np.array([r[k]==v for r in layout]) for k,v in [('exact8','1'),('prior_test','0'),('prior_layout','0')]}
    splits={'exact28':use['exact8'],'omit_prior29':use['prior_test'],'omit_layout13':use['prior_layout']}
    assert [sum(v) for v in splits.values()]==[28,29,26]
    with (a/'v2c_sensitivity.csv').open(encoding='utf-8-sig',newline='') as f:
        rows=list(csv.DictReader(f))
    assert len(rows)==936 and len({tuple(r[k] for k in (*labels,'selection','metric','label')) for r in rows})==936
    indices={}
    high=0.
    for t in rows:
        case=tuple(t[k] for k in labels)
        axis=t['metric']
        m=data[case+(axis,)]
        u=m.mean(1)
        name=t['selection']
        k=t['label']
        if name=='hit_sequence':
            records=hits[case[0],case[1],k]
            assert all(r['edges']==t['edges_per_test'] and r['rotations']==t['rotations_per_test'] for r in records)
            u=np.array([float(r[axis]) for r in records]).reshape(32,4).mean(1)
        elif name=='delete1':
            u=u[np.arange(32)//2!=int(k[1:])-1]
        elif name=='test_sequence':
            u=u[:16] if k=='01-16' else u[16:]
        elif name in splits:
            u=u[splits[name]]
        elif name in ('realization','worst_realization'):
            selected=int(k[1:])-1
            if name=='worst_realization':
                w=m.mean(0)
                assert abs(w[selected]-(min(w) if axis=='f1' else max(w)))<1e-9
            u=m[:,selected]
        else:
            assert name in ('all16','all32')
        assert len(u)==int(t['n_tests'])
        testlevel=name in ('exact28','omit_prior29','all32')
        assert t['unit']==('test' if testlevel else 'layout')
        if not testlevel:
            u=u.reshape(-1,2).mean(1)
        n=len(u)
        assert n==int(t['n_units']) and int(t['draws'])==4000
        if n not in indices:
            indices[n]=np.random.default_rng(298021).integers(n,size=(4000,n),dtype=np.int64)
        point=u.mean()
        lo,hi=np.percentile(u[indices[n]].mean(1),[2.5,97.5])
        high=max(high,*[abs(float(t[k])-v) for k,v in zip(('delta','lo','hi'),(point,lo,hi))])
    assert high<1e-9,high
    print('Reconstructed V2c sensitivity intervals',len(rows),high)
    return high


def verify(a):
    def data(k):
        with (a/(k+'.csv')).open(encoding='utf-8-sig',newline='') as f:
            return list(csv.DictReader(f))
    def js(k):
        return json.loads((a/(k+'.json')).read_bytes())
    s=js('snapshot')
    assert s['training']==s['model_updates']==0 and not s['third_specimen_accessed']
    c=js('decision')
    assert c['count']==dict(K1=12288,K2_Raw=7168,pLSCF=19456,regular_LSFD=38912,diagnostic_LSFD=12288,LSFD=51200)
    assert s['roles']['leaks']==0 and s['roles']['rotations']==280
    assert js('flightcheck')['passed'] and js('flightcheck')['serial_parallel_bytes']
    assert js('fits')['pLSCF']==19456 and js('fits')['LSFD']==38912
    assert js('readout')['pLSCF']==0 and js('readout')['LSFD']==12288
    assert len(js('edges')['shards'])==384
    assert all(x['same_held_LOH'] for x in js('edges')['shards'])
    q=data('input_checks')
    assert len(q)==256 and len({r['observation_and_psd'] for r in q})==256
    assert {int(r['seed']) for r in q}==set(s['new_paired_seeds'])
    assert not set(s['new_paired_seeds'])&set(s['old_fresh_seeds'])
    assert all(float(r['error'])<1e-10 for r in q)
    assert len({r['force'] for r in q})==32
    for cond in ('W5','H10'):
        records=[r for r in q if r['condition']==cond]
        gamma=c['calibration'][cond]
        assert len(records)==128 and gamma['rows']==6144
        assert gamma['unit']==sum(int(v['gamma_one']) for v in records)
        assert gamma['bypass']==sum(int(v['gamma_zero']) for v in records)
        assert gamma['unit']+gamma['bypass']+gamma['reduced']==6144
        assert gamma['max_abs_snr_db_error']==max(float(v['error']) for v in records)
    pri=data('v2b_primary')
    dec=data('decoupled_readout_diag')
    assert len(pri)==96 and len(dec)==72 and all(r['role']=='secondary_post_V1_not_a_decision' for r in dec)
    key=lambda r:tuple(r[k] for k in ('condition','gate','reference','candidate','baseline'))
    tbl=defaultdict(list)
    for r in data('layout_pairs'):
        tbl[key(r)].append(r)
    assert len(tbl)==len(set(key(r) for r in pri+dec))==168
    gen=np.random.default_rng(298021)
    idx=gen.integers(16,size=(4000,16),dtype=np.int64)
    assert hashlib.sha256(idx.tobytes()).hexdigest()==s['roles']['bootstrap_sha256']
    mx=0
    n=0
    all0={}
    for r in pri+dec:
        seq=sorted(tbl[key(r)],key=lambda t:t['layout'])
        assert [z['layout'] for z in seq]==[f'L{t:02}' for t in range(1,17)]
        for k in ('f1','loh','J','U','rejected','bad','mac_Cpair','mac_Chit','phase_common','amp_common',
                  'df_bins_Chit','dz_pp_Chit','df_hz_Chit','df_pct_Chit','dz_pct_Chit','phase_Chit','amp_Chit',
                  'n_pred','n_ref'):
            if not r[k+'_lo']:
                assert k not in ('f1','loh','J','U','bad','rejected')
                continue
            v=np.array([float(x[k+'_x'])-float(x[k+'_y']) for x in seq])
            delta=v.mean()
            lo,hi=np.quantile(v[idx].mean(1),[.025,.975])
            err=max(abs(float(r[k+'_'+name])-value) for name,value in zip(('delta','lo','hi'),[delta,lo,hi]))
            assert err<1e-9,(key(r),k,err)
            mx=max(mx,err)
            n+=1
            all0[key(r),k]=v
    for (id0,k),values in all0.items():
        if k=='loh' and id0[2]=='R4_long':
            assert np.array_equal(values,all0[(*id0[:2],'R4_short',*id0[3:]),k])
    family=data('v2b_simultaneous')
    assert [(r['condition'],r['metric']) for r in family]==[(c,m) for c in ('W5','H10') for m in ('f1','loh')]
    v=np.stack([all0[key(r),r['metric']] for r in family],axis=1)
    means=v.mean(0)
    sims=v[idx].mean(1)
    sd=sims.std(axis=0,ddof=1)
    if np.all(sd>0):
        critical=np.percentile(np.abs((sims-means)/sd).max(1),95)
        for j,r in enumerate(family):
            assert abs(critical-float(r['critical']))<1e-9
            for col,sign in [('sim_lo',-1),('sim_hi',1)]:
                assert abs(float(r[col])-(means[j]+sign*critical*sd[j]))<1e-9
            ok=float(r['sim_lo'])>0 if r['metric']=='f1' else float(r['sim_hi'])<0
            assert ok==(r['passed']=='True')
    else:
        assert all(not r['sim_lo'] and not r['sim_hi'] and r['passed']=='False' for r in family)
    for code in ('W5','H10'):
        assert bool(c['engineering'][code])==all(r['passed']=='True' for r in family if r['condition']==code)
    tests=data('test_pairs')
    assert len(tests)==5376
    mx=max(mx,sensitivity(a,tests,data('time_pairs'),tbl))
    print('V2b and secondary readouts PASS',n,'paired intervals, max error',mx)
    return mx


if __name__=='__main__':
    verify(Path(__file__).resolve().parent)
