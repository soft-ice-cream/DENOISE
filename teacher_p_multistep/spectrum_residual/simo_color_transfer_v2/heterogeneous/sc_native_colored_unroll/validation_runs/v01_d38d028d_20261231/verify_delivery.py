"""Independent lightweight verification from committed hashes and paired Test estimates.

Uses the Python standard library and NumPy. It does not open raw records or import
the scoring or model stack. The Linux run is a summary-only verification.
"""
import csv
from pathlib import Path
import json
import hashlib
import sys
import numpy as np

A=Path(__file__).resolve().parent
R=A/'results'
PLAN=A.parents[1]/'validation_plan_20261231'
REPO=A.parents[6]
PIN='d38d028d46479fe63d2c90649469a1200508a432'


def check(ok,*note):
    if not ok:
        raise RuntimeError(str(note))


def sha(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()


def read(file):
    def bad(value):raise ValueError(value)
    return json.loads(file.read_bytes(),parse_constant=bad)


def data(file):
    with file.open(encoding='utf-8-sig',newline='') as fd:
        vals=list(csv.DictReader(fd))
    check(vals and all(None not in row and not any(v is None or v.lower() in
        ('inf','-inf','+inf','nan','-nan') for v in row.values()) for row in vals),file.name)
    return vals


def equal(u,v,key):
    if u is None or u=='':
        check(v is None or v=='',key,u,v)
        return
    check(v not in (None,'') and np.isfinite(float(u)) and np.isfinite(float(v))
          and abs(float(u)-float(v))<1e-10,key,u,v)


def verify_qtf(doc):
    v0=read(A/'V0.json')
    receipt=read(R/'qtf_status.json')
    old=A/'evidence/bc45da56'
    diag=read(R/'qtf_diag_fx.json')
    check(sha(R/'qtf_diag_fx.json')==receipt['qtf_diag_fx_sha256']==
          'bb0b9b6ff90454a44b84202f5e2c73d0e2ffaa4bb27fd893f2090ca2022ef3b5','diagnostic')
    check(sha(old/'HOLD.json')==v0['released_HOLD']==receipt['prior_hold_sha256']==
          diag['provenance']['source_integrity']['HOLD_sha256'] and
          sha(old/'results/qtf_status.json')==receipt['prior_receipt_sha256']==
          read(old/'HOLD.json')['original_receipt_sha256'],'released evidence')
    check(sha(old/'SEAL.json')==diag['provenance']['source_integrity']['V0c_seal_sha256'] and
          sha(A/'qtf_v0.py')==receipt['reducer_sha256'] and
          sha(R/'qtf_status.json')==v0['receipts']['qtf_status.json'],'scope hashes')
    for key in ('cross_cpu_max_abs','continuous_limits_strict','exact_fields','qtf_diag_fx_sha256'):
        check(v0[key]==doc[key]==receipt[key],key)
    limits={'5dB':{'loh_err':1e-5},'guard':{'energy':1e-6,'forecast':1e-3}}
    check(receipt['continuous_limits_strict']==limits and receipt['run']=='52968759314'
          and receipt['artifacts_verified']==43 and receipt['new_shards']==0,'no additional shard')
    check(receipt['ordered_gamma_rows']==129312 and receipt['shared_rows']==26976 and
          receipt['guard_rows']==240 and receipt['guard_flips']==0,'cross-run identity')
    maxima=receipt['cross_cpu_max_abs']
    check(maxima['baseline_f1_pp']==max(receipt['baseline_errors_pp'].values())<.05,
          'baseline absolute deviation')
    for block,label in [('main','5dB'),('gamma','gamma'),('guard','guard')]:
        source=diag['tables'][block]
        check(set(maxima[label])==set(source['fields']),label)
        for k,d in maxima[label].items():
            if isinstance(d,dict):
                check(set(d)=={'energy','forecast','f1','weak'} and k in ('delta','lo','hi'),k)
                for m,z in d.items():
                    check(z==source['per_metric'][m]['max_and_over_by_field'][k][0] and
                          (0<=z<limits[label][m] if m in limits[label] else z==0),label,k,m,z)
            else:
                check(d==source['fields'][k]['max_abs'] and
                      (0<=d<limits[label][k] if k in limits.get(label,{}) else d==0),label,k,d)
    width=data(R/'qtf_width.csv')
    flags=data(R/'qtf_flips.csv')
    check(len(width)==76 and len(flags)==120 and all(int(r['flip'])==0 for r in flags)
          and sum(int(r['ref_count']) for r in width)==98328 and
          maxima['gamma_rows']==maxima['width_guard_flips']==doc['QTF_flips']==0 and
          all(v==0 and all(int(r[k])==0 for r in width) for k,v in maxima['width_pair_checks'].items()),
          'width identity')


def seal():
    doc=read(A/'SEAL.json')
    check(doc['plan']==PIN and doc['training']==0 and doc['strict_single_channel']
         and doc['third_specimen_sealed'] and not doc['third_specimen_accessed'],'scope')
    for key in ('V2_started','V3_started','V4_started','V5_started'):
        check(doc[key] is False,key)
    names={p.relative_to(A).as_posix() for p in A.rglob('*') if p.is_file()
           and '__pycache__' not in p.parts and p!=A/'SEAL.json'}
    check(names==set(doc['sha256']),'unexpected/missing files',names^set(doc['sha256']))
    for name,h in doc['sha256'].items():
        file=A/name
        check(file.suffix in ('.py','.md','.csv','.json') and file.stat().st_size<=3000000
              and sha(file)==h, name)
        if file.suffix=='.json':read(file)
        if file.suffix=='.csv':data(file)
    for rel,h in doc['workflow_sha256'].items():check(sha(REPO/rel)==h,rel)
    for line in (PLAN/'SHA256SUMS.txt').read_text(encoding='utf8').splitlines():
        h,rel=line.split('  ',1)
        check(sha(PLAN/rel)==h,rel)
    check(sha(PLAN/'protocol.json')==read(A/'run_manifest.json')['protocol_sha256'],'protocol')
    check(not (A/'HOLD.json').exists() and sha(A/'evidence/67e1a44b/HOLD.json')==
          read(A/'V0.json')['approved_change']['previous_hold'],'historical HOLD')
    check(sha(A/'snapshot.json')==read(A/'V0.json')['snapshot'],'snapshot')
    for name,h in read(A/'snapshot.json')['source_hashes'].items():
        check(sha(A/name)==h,'locked implementation',name)
    for fn in ('run_manifest.json','flightcheck.json','V0.json','results/channel.json','results/eth_v0c.json',
               'results/qtf_status.json','results/gate_V1_0.json','results/fits.json','results/free.json',
               'results/fixed.json','results/recovery.json','results/legacy_phase.json','results/aggregate.json'):
        proof=read(A/fn)
        check(proof['passed'] and proof['plan']==PIN,fn)
    verify_qtf(doc)
    q=data(R/'qtf_alignment.csv')
    check(len(q)==18 and max(float(r['abs_diff_pp']) for r in q)<.05,'18 baselines')
    eth=read(R/'eth_v0c.json')
    check(eth['identity_audit']['mismatches']==0 and eth['eth_published_rows']==310 and
          eth['interval_endpoint_vectors']==1152 and eth['totals']['pLSCF']==23468,'ETH')
    print('Hashes, immutable design and V0 gates verified:',len(names),'files')


def budget():
    import itertools
    refs=data(R/'reference_quality.csv')
    gate=read(R/'gate_V1_0.json')
    masks={}
    for key in ('R4_short','R4_long'):
        block=[r for r in refs if r['reference']==key]
        index={(int(r['test']),r['A']):r for r in block}
        want={(t,''.join(a)) for t in range(1,33) for a in itertools.combinations('12345678',4)}
        check(set(index)==want and len(block)==2240,key)
        for (t,a),r in index.items():
            comp=index[t,r['complement']]
            check(set(a).isdisjoint(r['complement']) and comp['complement']==a,key,t,a)
            check(r['covered']==str(r['cover_bits'].count('1')) and
                  int(r['complete4'])==int(r['covered']=='4'),t,a)
        stat=gate['windows'][key]
        masks[key]={i for i,r in index.items() if r['complete4']=='1'}
        check(sum(int(r['covered']) for r in block)==stat['covered'] and
              len(masks[key])*4==stat['complete4_folds'] and stat['all_folds']==8960,key)
        f=np.array([float(r['complement_f1']) for r in block if r['complement_f1']])
        equal(f.mean(),stat['complement_f1'],key)
    check(4*len(set.intersection(*masks.values()))==gate['both_complete_folds'],'common fold count')
    empty={t:0 for t in range(1,33)}
    for r in refs:
        if r['reference']=='R4_short':
            empty[int(r['test'])]+=4*int(r['empty'])
    fits=read(R/'fits.json')
    audit=data(R/'input_audit.csv')
    cells={(int(r['test']),r['exposure']) for r in audit}
    check(len(cells)==len(audit)==192 and all(int(r['rows'])==48 and r['hammer_unchanged']=='True'
         for r in audit),'inputs')
    check(fits['network']['gamma_cross_seed_equal_rows']==9216,'gamma seed equality')
    for g in (3,4):
        for r in data(R/f'groups_gate{g}.csv'):
            test=int(r['test'])
            check(int(r['loh_folds'])==280 and int(r['f1_folds'])==280-empty[test],test,g)
    methods=read(PLAN/'protocol.json')['planned']['contrasts']['full_arms']
    want=[[m,[h]] for m in methods for h in range(1,9)]
    want.extend([['Raw',list(x)] for x in itertools.combinations(range(1,9),2)])
    check(fits['order']==want and len(methods)==14,'whitelist')
    check([fits['counts'][k] for k in ('K1','K2','pLSCF','LSFD')]==[21504,5376,26880,53760],
          'fit counts')
    check(gate['pLSCF']+fits['pLSCF']==31360 and gate['LSFD']+fits['LSFD']==58240,'budget')
    fixed=read(R/'fixed.json')
    check(fixed['pLSCF']==0 and all(v==108*(2240-gate['windows'][k]['empty'])
          for k,v in fixed['calls'].items()),'fixed')
    check(all(float(r['loh_change'])==0 for r in data(R/'overlap.csv')),'overlap invariant')
    check(all(sum(int(r[f't{a}{b}']) for a in range(3) for b in range(3))==int(r['ref_instances'])
          for r in data(R/'transitions.csv')),'state accounting')
    check(all(not r['phase_max_test_closure'] or float(r['phase_max_test_closure'])<1e-8
          for r in data(R/'common_modes.csv')),'phase decomposition')
    check(len(data(R/'groups_gate4.csv'))==3840,'diagnostic')
    print('R4, role denominators, free/fixed budgets and phase identities verified')


def infer(a,b,draws):
    # Group by paired layouts after averaging four noise realizations in each test.
    x,y=[v.reshape(16,2,4).mean(2).mean(1) for v in (a,b)]
    deltas=x-y
    if not np.isfinite(deltas).all():
        return [None]*5
    t=np.sort(deltas[draws].mean(1))
    def linear(p):
        rank=p*(len(t)-1)
        i=int(rank)
        return t[i]+(rank-i)*(t[i+1]-t[i])
    return x.mean(),y.mean(),deltas.mean(),linear(.025),linear(.975)


def recompute():
    p=data(A/'primary.csv')
    decision=read(A/'decision.json')
    table=decision['primary']
    check(len(p)==len(table)==4 and [r['baseline'] for r in p]==
          ['Raw2','W-EBP','Wsingle','SC-Tune.s0'],'four mandatory comparisons')
    z=data(R/'groups_gate3.csv')
    check(len(z)==3840 and all(r['gate']=='3' and r['reference']=='R4_short' for r in z),'primary table')
    index={(int(r['test']),r['exposure'],r['method']):r for r in z}
    check(len(index)==3840,'group IDs')
    groups={(int(r['test']),r['exposure'],r['base']):r for r in data(R/'paired_groups.csv')}
    check(len(groups)==512,'paired group IDs')
    draws=np.random.default_rng(298021).integers(16,size=(4000,16),dtype=np.int64)
    check(hashlib.sha256(draws.astype('<i8').tobytes()).hexdigest()==decision['indices_sha256'],
          'bootstrap identity')
    cases=[(i,'fresh'+str(j)) for i in range(1,33) for j in range(1,5)]
    def raw(m,k):
        return np.array([float(index[i,e,m][k] or np.nan) for i,e in cases])
    for frame,stored in zip(p,table,strict=True):
        m,b=frame['candidate'],frame['baseline']
        check(m=='B11.s0' and frame['gate']=='3' and frame['K']=='1' and
              frame['base_K']==('2' if b=='Raw2' else '1'),'design')
        check(frame.keys()==stored.keys(),'decision columns')
        for k,v in stored.items():
            if v is None or type(v) in (float,int):equal(frame[k],v,(m,b,k))
            else:check(str(v)==frame[k],k)
        for k in ('f1','loh','J','U','rejected','bad','mac_Cpair','phase_common',
                  'amp_common','dz_pp_Chit','df_bins_Chit'):
            if k in ('f1','loh','J','U','rejected','bad'):
                a,y=raw(m,k),raw(b,k)
            else:
                a,y=(np.array([float(groups[i,e,b][k+'_'+u] or np.nan) for i,e in cases])
                     for u in ('x','y'))
            if not np.isfinite(a+y).all():
                check(frame[k+'_lo']==frame[k+'_hi']=='','missing denominator',k)
                continue
            for name,target in zip(('candidate','baseline','delta','lo','hi'),infer(a,y,draws),strict=True):
                equal(frame[k+'_'+name],target,(b,k,name))
        print(b,'F1',frame['f1_delta'],'LOH',frame['loh_delta'])
    full=not read(R/'gate_V1_0.json')['windows']['R4_short']['empty'] and all(int(x['draws'])==4000 for x in p)
    joint=bool(full and p[0]['f1_lo'] and p[0]['loh_hi'] and float(p[0]['f1_lo'])>0 and float(p[0]['loh_hi'])<0)
    learn=bool(joint and p[1]['f1_lo'] and float(p[1]['f1_lo'])>0)
    check((joint,learn)==(decision['screening_pass'],decision['independent_learning_criterion']),
          'decision matrix')
    check(decision['primary_pairs']==215040 and not decision['trigger_V2'] and
          not decision['confirmed_replacement'],'scope')
    print('Summary verification only. No model or raw-data replay.',decision['scientific_status'])


if __name__=='__main__':
    seal()
    budget()
    recompute()
