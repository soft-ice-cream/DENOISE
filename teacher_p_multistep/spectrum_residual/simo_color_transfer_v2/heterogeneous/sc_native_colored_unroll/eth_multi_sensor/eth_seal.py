"""Seal the lightweight release, or verify it without rerunning inference."""
import os,sys,platform,json,hashlib
from collections import Counter
from pathlib import Path
import scipy
import pandas as pd
import numpy as np
import eth_ref_check as ref
from eth_tables import collect, MAIN, PANELS, CELL
from eth_curve import equivalent

FILE=ref.OUT/'ETH_MULTI_SENSOR_SEAL.json'
A=['eth_intake_audit.py','ETH_INTAKE_AUDIT.md','results/data_manifest.json',
   'results/schema_audit.json','results/hit_segmentation.csv']
B=['eth_'+n+'.py' for n in ['ref_check','models','invariants','run','noise','score','tables','curve','report','seal']]
B+=['ETH_MULTI_SENSOR_REPORT.md']+['results/'+n for n in (
    'ref_modal_audit.json','invariants_eth.json','eth_native.csv','eth_native_gamma.json',
    'eth_khit_curve.csv','eth_keff_summary.csv','eth_9hit_sensitivity.json')]


def ensure():
    assert __debug__
    ref.check()
    a=ref.read(ref.RES/'ref_modal_audit.json')
    inv=ref.read(ref.RES/'invariants_eth.json')
    assert inv['passed'] and a['training']==a['model_calls']==inv['training']==0
    assert a['ref_code_sha256']==ref.sha(ref.OUT/'eth_ref_check.py')
    assert a['choice']=='exp20' and a['gate_2_1b']=='PASS'
    assert a['calls']=={'pLSCF':192,'LSFD':192}
    assert a['min_margin']>6000 and a['force_hits']==256
    for w in ref.WINDOWS:
        trace=a['test26_mode1_trace'][w]
        assert [r['order'] for r in trace]==ref.ORDERS
        for row in trace:
            assert bool(row['candidates'])==(row['reason'] is None)
            for c in row['candidates']:
                assert c['reason'] in (None,'track_len<3','debiased_nonpositive','dedup_merged')
                assert c['continued']==(c['position']>1) and 1<=c['position']<=c['track_len']
                assert 1.55<=c['hz']<=1.85 and c['real']+a['windows'][w]==c['debiased_real']
        misses=[[i,c] for i,g in a['groups'].items() for c in ref.CENTERS
            if not any(abs(v['f']-c)<=2*ref.DF for v in g[w]['modes'])]
        assert misses==a['missing'][w] and a['score'][w]['coverage']==128-len(misses)
        s=a['score'][w]
        assert s['cost']==s['df_pct']+s['dz_pct']/100+1-s['stable4_rate']
    assert a['choice']==min([w for w in ref.WINDOWS if not a['missing'][w] and
        a['score'][w]['cost']<a['score']['rect']['cost']],key=lambda w:a['score'][w]['cost'])
    assert len(a['groups'])==32 and all(g['reference']==g['exp20']['modes'] for g in a['groups'].values())
    for name in ['eth_models.py','eth_invariants.py','results/ref_modal_audit.json']:
        assert ref.sha(ref.OUT/name)==inv['sha256'][Path(name).name]
    assert set(inv['seeds'])=={'0','1'}
    for s in inv['seeds'].values():
        assert s['passed'] and max(s['relative_scale'].values())<1e-5 and min(s['gamma'])>0
        assert all(s[k]==0 for k in ('cross_sensor_leakage','sensor_permutation_err','odd_max','zero_noise_max'))
    n=pd.read_csv(ref.RES/'eth_native.csv')
    c=pd.read_csv(ref.RES/'eth_khit_curve.csv')
    e=pd.read_csv(ref.RES/'eth_keff_summary.csv',dtype={'K_eff':str,'K_eff_LOH_acquired8_CV':str})
    assert (len(n),len(c),len(e))==(44,576,1920)
    for d in [n,c]:
        assert not d.duplicated(['panel']+CELL).any()
        assert d.f1.between(0,100).all() and d.mac.between(0,1).all()
        assert (d.U>=0).all() and set(d.gate)=={3,4}
        assert set(d.panel)==set(PANELS) and (d.n==d.panel.map({p:len(t) for p,t in PANELS.items()})).all()
        assert set(d.method)==set(MAIN+[m+'-s'+s for m in MAIN[2:] for s in '01'])
    assert c[c.K==8].loh.isna().all() and c[c.K==8].loo7.notna().all()
    assert set(c.db)=={5,10} and set(c.spectrum)=={'W','Mx','HetColor'}
    assert (c.groupby(['panel','db','spectrum','gate']).size()==24).all()
    for k in ['f1','mac','dz','loh','delta_f1','delta_dz','delta_mac','delta_loh']:
        u=c if 'loh' not in k else c[c.K!=8]
        assert (u[k+'_lo']<=u[k+'_hi']).all() and u[k].notna().all()
    rebuilt=equivalent(c)
    for k in ['panel',*CELL,'metric','status','K_eff']:
        assert list(e[k])==list(rebuilt[k]),k
    g=ref.read(ref.RES/'eth_native_gamma.json')
    assert len(g['records'])==1536 and all(0<=v['gamma']<=1 for v in g['records'])
    sens=ref.read(ref.RES/'eth_9hit_sensitivity.json')
    assert len(sens['by_test'])==280 and len(sens['mean_delta'])==70
    for r in sens['by_test']:
        assert r['test'] in ref.EXTRA
        assert np.isclose(r['last_f1']-r['first_f1'],r['delta_f1'])
    return a,inv


def publish():
    a,inv=ensure()
    prev=ref.read(FILE)
    assert set(A)<=set(prev['sha256'])
    for f in A:assert ref.sha(ref.OUT/f)==prev['sha256'][f]
    _,_,n,_=collect('native')
    _,_,s,noise=collect('stress')
    assert n['pLSCF']==2304 and s['pLSCF']==196*107
    for counts,rows in [(n,1728),(s,9408)]:
        assert counts['input_rows']==counts['Wsingle_rows']==rows
        assert counts['C_rows']==counts['eb_rows']==counts['protect_B2_rows']==2*rows
        assert counts['Tune_rows']==4*rows and counts['gamma_active']+counts['gamma_zero']==2*rows
        assert counts['eb_network_rows']==counts['gamma_active']
        assert counts['LSFD']==2*counts['pLSCF']
    import eth_models as models
    import eth_noise
    dependencies={}
    for name,module in list(sys.modules.items()):
        # Torch's dynamic namespaces advertise synthetic filenames without a module spec.
        if name in ('torch.ops','torch.classes') and module.__spec__ is None:continue
        path=getattr(module,'__file__',None)
        if not path:continue
        p=Path(path).resolve()
        if p.is_relative_to(ref.ROOT) and not p.is_relative_to(ref.OUT) and p.suffix=='.py':
            assert p.is_file(),(name,p)
            dependencies[p.relative_to(ref.ROOT).as_posix()]=ref.sha(p)
    for p in [ref.H.parent.parent/'templates.json',ref.ROOT/'scripts/ippt_plscf.py']:
        dependencies[p.relative_to(ref.ROOT).as_posix()]=ref.sha(p)
    totals=Counter(a['calls'])+Counter(inv['counts'])+n+s
    files={f:ref.sha(ref.OUT/f) for f in A+B}
    manifest=ref.read(ref.RES/'data_manifest.json')
    release=dict(stage='B_complete',stage_B_authorized=True,decision='STOP_FOR_REVIEW',
        baseline='4aec98f643063e4fa2dafa14720a1a2e2b1adc3c',training=0,strict_single_channel=True,
        third_specimen_sealed=True,third_specimen_accessed=False,window=a['choice'],alpha=a['alpha'],
        frozen_sha256=prev['frozen_sha256'],external_sha256=prev['external_sha256'],
        external_files_sha256={k:v for group in manifest['impacts'] for k,v in group['files'].items()},
        dependencies_sha256=dict(sorted(dependencies.items())),sha256=files,
        native_main=dict(groups=32,impacts=256,channels=1536),bootstrap=dict(seed=298021,reps=4000),
        exposure=dict(seed=20261230,conditions=len(noise),max_db_error=max(v['max_db_error'] for v in noise)),
        counts=dict(reference=a['calls'],invariants=inv['counts'],native=n,stress=s,release=totals,
            release_order_fits=17*totals['pLSCF'],extra_native_replay_excluded=dict(input_rows=1728,
            pLSCF=2304,LSFD=4608),including_native_repeat=dict(input_rows=totals['input_rows']+1728,
            pLSCF=totals['pLSCF']+2304,LSFD=totals['LSFD']+4608)),
        software=dict(python=platform.python_version(),numpy=np.__version__,pandas=pd.__version__,
            scipy=scipy.__version__,torch=str(models.torch.__version__),device='cpu'))
    assert len(release['external_files_sha256'])==64 and len(release['frozen_sha256'])==12
    assert release['exposure']['max_db_error']<1e-10
    ref.save(FILE,release)


def verify():
    a,inv=ensure()
    seal=ref.read(FILE)
    assert seal['stage']=='B_complete' and seal['strict_single_channel'] and seal['training']==0
    assert seal['third_specimen_sealed'] and not seal['third_specimen_accessed']
    assert set(seal['sha256'])==set(A+B)
    for k,h in seal['dependencies_sha256'].items():assert ref.sha(ref.ROOT/k)==h,k
    manifest=ref.read(ref.RES/'data_manifest.json')
    assert seal['external_files_sha256']=={k:v for g in manifest['impacts'] for k,v in g['files'].items()}
    assert seal['external_sha256']=={k:v['sha256'] for k,v in manifest['downloads'].items()}
    assert seal['counts']['release']['pLSCF']==192+2304+196*107
    assert seal['counts']['release']['LSFD']==192+2*(2304+196*107)
    assert all((ref.OUT/f).stat().st_size<5000000 for f in A+B)
    print('PASS',len(A+B),len(seal['dependencies_sha256']),seal['counts']['release'],seal['exposure'])

if __name__=='__main__':
    if len(sys.argv)==1:publish()
    else:assert sys.argv[1:] == ['verify']
    verify()
