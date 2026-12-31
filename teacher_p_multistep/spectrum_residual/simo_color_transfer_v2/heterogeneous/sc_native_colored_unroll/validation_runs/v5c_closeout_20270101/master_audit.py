"""Portable cross-check. Requires only the sparse evidence directories and numpy 2.2.6."""
import hashlib
import json
import subprocess
from pathlib import Path
import sys
import csv
from collections import Counter,defaultdict
import numpy as np

A=Path(__file__).resolve().parent
DIR=A.parent
B=DIR.parent
ROOT=B.parents[4]
PHASES=('v5a_7efd3f78_20270101','v4_qtf_7efd3f78_20270101','v2b_7efd3f78_20270101','v5c_closeout_20270101')
V=DIR/'v01_d38d028d_20261231'
P=DIR/'v3b_7efd3f78_20270101'
S,Q,X,L=[DIR/k for k in PHASES]
WORKFLOW=ROOT/'.github/workflows/closed-evidence-20270101.yml'
NODES={'V0':V,'V1':V,'V3b':P,'V5a':S,'V4':Q,'V2b_V2c':X,'V5c':A}


def read(f):
    return json.loads(f.read_bytes(),parse_constant=lambda _:1/0)


def sha(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()


def rows(f):
    with f.open(encoding='utf-8-sig',newline='') as h:
        return list(csv.DictReader(h))


def node_records():
    book={}
    for name,p in NODES.items():
        seal=read(p/'SEAL.json')
        file=p/('V0.json' if name=='V0' else 'decision.json')
        assert seal['training']==0 and seal['model_updates']==0 and seal['strict_single_channel']
        assert seal['third_specimen_sealed'] and not seal['third_specimen_accessed']
        assert sha(file)==seal['sha256'][file.name]
        if p.name in PHASES:
            verdict=read(file)
            assert verdict['training']==verdict['model_updates']==0
            assert not verdict['third_specimen_accessed'] and verdict['third_specimen_sealed']
            assert verdict['strict_single_channel']
            assert verdict['plan']==seal['plan'] and verdict['route']==seal['route']
            for run,h in seal['upstream'].items():
                assert sha(DIR/run/'SEAL.json')==h,(name,run)
            plan=read(p/'snapshot.json')
            assert all(sha(p/f)==value for f,value in plan['code'].items()),name
        book[name]=dict(run=p.name,decision_file=file.name,decision_sha256=sha(file),
                        shared_seal='V1' if name=='V0' else None,seal_sha256=sha(p/'SEAL.json'),
                        members=len(seal['sha256']))
    return book


def accounting():
    v=read(V/'SEAL.json')
    d=read(V/'flightcheck.json')
    eth=v['V0c_ETH_counts']
    align=v['V0c_QTF_baseline']
    wid=v['V0c_QTF_width']
    old=v['V1']
    b=read(P/'SEAL.json')['counts']
    a=read(S/'SEAL.json')['counts']
    q=read(Q/'SEAL.json')['counts']
    x=read(X/'SEAL.json')['counts']
    l=read(A/'timing.json')['counts']
    assert d['debug_plscf']==v['V0b_extra_plscf']
    def cost(p,r,s=0):
        return dict(pLSCF=p,regular_LSFD=r,secondary_LSFD=s,LSFD=r+s,training_steps=0)
    items={
       'V0b_proof':cost(d['debug_plscf'],d['debug_lsfd']),
       'V0c_ETH':cost(eth['pLSCF'],eth['LSFD']),
       'V0c_QTF_base':cost(align['plscf'],align['lsfd']),
       'V0c_QTF_live':cost(wid['plscf'],wid['lsfd']),
       'V1':cost(old['pLSCF'],old['free_LSFD_total'],old['fixed_LSFD_total']),
       'V3b':cost(b['pLSCF'],b['regular_LSFD'],b['fixed_LSFD']),
       'V5a_noiseless':cost(a['clean_pLSCF'],a['clean_LSFD']),
       'V5a_scored':cost(a['scored_pLSCF'],a['scored_LSFD']),
       'V4':cost(q['pLSCF'],q['LSFD']),
       'V2b_V2c':cost(x['pLSCF'],x['regular_LSFD'],x['diagnostic_LSFD']),
       'V5c':cost(l['pLSCF'],l['LSFD'])}
    assert a['pLSCF']==items['V5a_noiseless']['pLSCF']+items['V5a_scored']['pLSCF']
    assert x['LSFD']==items['V2b_V2c']['LSFD']
    total=Counter()
    current=Counter()
    sums=defaultdict(Counter)
    for k,values in items.items():
        total.update(values)
        if k.startswith(('V5a','V4','V2b','V5c')):
            current.update(values)
        stage='V0' if k.startswith('V0') else 'V5a' if k.startswith('V5a') else k
        sums[stage].update(values)
    assert set(NODES)==set(sums)
    return dict(parts=items,nodes={k:dict(v) for k,v in sums.items()},current_four_phases=dict(current),
                whole_chain=dict(total),count_basis='Per archived counters. One sweep across orders per pLSCF. '
                    'Gate LSFD, fixed/decoupled solves, pilots and V5c warmups counted once; reuse excluded.')


def bench():
    s=read(A/'snapshot.json')
    assert len(s['cases'])==14 and s['warmups']==5 and s['timed']==50 and s['setup']['threads']==1
    c=read(A/'timing.json')
    assert c['passed'] and sum(x['pLSCF'] for x in c['shards'])==sum(x['LSFD'] for x in c['shards'])==55
    assert c['counts']==read(A/'SEAL.json')['counts']==s['count']
    assert c['first_row_byte_match'] and len(c['rows_per_method'])==6
    for m,n in c['rows_per_method'].items():
        assert n==385
        q=[v for v in c['shards'] if v['method']==m]
        assert {r['width'] for r in q}=={1,6} and len({r['first_row'] for r in q})==1
    assert c['exact_v1_rows']==36
    assert s['v1_native_index']==read(V/'results/fits.json')['manifest']['T01_native']
    assert {r['method']:r['v1_response'] for r in c['shards'] if r['v1_response']}==s['v1_response']
    assert len(s['v1_response'])==6
    tab=rows(A/'timings.csv')
    assert len(tab)==700
    info=rows(A/'latency.csv')
    assert len(info)==14
    for t in info:
        a=[r for r in tab if (r['method'],r['width'])==(t['method'],t['width'])]
        assert len(a)==50 and len(set(v['rep'] for v in a))==50
        for k,pct in [('p50_ms',50),('p95_ms',95),('max_ms',100)]:
            assert abs(np.percentile([float(r['elapsed_ms']) for r in a],pct)-float(t[k]))<1e-9
        assert float(t['peak_RSS_MB'])>=max(float(r['peak_MB']) for r in a)>0
        for parent,source in [('EB','EB'),('estimator','estimator'),('protect','protect'),
                              ('H1','FFT_H1'),('modal','pLSCF_LSFD')]:
            for pct in (50,95):
                field=parent+'_p'+str(pct)+'_ms'
                if t.get(field):
                    quant=np.percentile([float(r[source+'_ms']) for r in a],pct)
                    assert abs(float(t[field])-quant)<1e-9
        if t['active']:
            assert all(r['EB_active']==t['active'] for r in a)
            for r in a:
                parts=sum(float(r[k+'_ms']) for k in ('EB','estimator','protect','decomposition_overhead'))
                assert abs(parts-float(r['elapsed_ms']))<1e-9
        if t['pct_of_sum']:
            duration=float(t['p50_ms'])
            extra={j['method']:float(j['p50_ms']) for j in info if j['method'] in ('Welch','downstream')}
            total=duration+extra['downstream']
            assert abs(100*duration/total-float(t['pct_of_sum']))<1e-9
            if t['method']!='Raw':
                total+=extra['Welch']
            assert abs(100*duration/total-float(t['pct_with_Welch']))<1e-9
    print('Rebuilt latency quantiles for all 14 jobs.')


def figures():
    figs=read(A/'figure_sources.json')
    for name,meta in figs.items():
        assert sha(A/name)==meta['sha256'] and len(rows(A/name))==meta['rows']
        expect=[]
        for part in meta['inputs']:
            f=DIR/part['run']/part['file']
            assert sha(f)==part['source_sha256']
            for x in rows(f):
                if all(x[k] in values for k,values in part['filters'].items()):
                    expect.append({k:x[k] for k in part['fields']})
        assert rows(A/name)==expect,name
    print('Rebuilt',len(figs),'figure tables using the pinned parent results.')


def execute():
    assert __debug__ and np.__version__=='2.2.6'
    x=read(A/'MASTER_SEAL.json')
    assert x['training_steps']==x['training']==x['model_updates']==0
    assert x['third_specimen_sealed'] and not x['third_specimen_accessed']
    assert x['nodes']==node_records() and x['ledger']==accounting()
    assert sha(WORKFLOW)==x['workflow_sha256']
    final=read(A/'decision.json')
    assert final['status']==x['status']=='STOP_FOR_REVIEW'
    assert not any(final[k] for k in ('deployment_approved','training_authorized','real_time_field_claim',
                     'third_specimen_unseal_authorized','V5b_started','more_experiments'))
    assert final['engineering']==read(X/'decision.json')['levels']
    assert final['q_guard']==read(Q/'decision.json')['passed_guard']
    assert final['six']==read(Q/'decision.json')['passed_six']
    assert final['V3b']==read(P/'decision.json')['decision']
    assert final['v5a_pure']==read(S/'decision.json')['primary_pure']
    assert sha(A/'PAPER_EVIDENCE_SUMMARY.md')==x['paper_sha256']
    assert sha(A/'REPORT.md')==x['report_sha256'] and sha(A/'figure_sources.json')==x['figures_sha256']
    assert x['source_commits']==read(A/'SEAL.json')['extra']['source_commits']
    for r in rows(A/'cost_ledger.csv'):
        assert {k:int(v) for k,v in r.items() if k!='node'}==x['ledger']['nodes'][r['node']]
    assert len(rows(A/'cost_ledger.csv'))==7
    for p in dict.fromkeys(NODES.values()):
        blob=read(p/'SEAL.json')
        for file,h in blob['sha256'].items():
            target=p/file
            assert target.is_file() and target.resolve().is_relative_to(p) and sha(target)==h,(p.name,file)
        for file,h in blob.get('workflow_sha256',{}).items():
            assert sha(ROOT/file)==h
        if p.name in PHASES:
            files={f.name for f in p.iterdir() if f.is_file()}
            assert files==set(blob['sha256'])|{'SEAL.json'}|({'MASTER_SEAL.json'} if p==A else set())
            for f in p.iterdir():
                if f.is_file():
                    assert f.stat().st_size<5_000_000 and f.suffix in ('.py','.csv','.md','.json')
    for file in (V/'verify_delivery.py',S/'audit_v5a.py',Q/'qtf_audit.py',X/'v2audit.py'):
        subprocess.run([sys.executable,'-B',str(file)],check=True)
    # Invoke V3b's read-only verification entry, never its historical HOLD writer.
    subprocess.run([sys.executable,'-B','-c','import verify_delivery as q; q.verify()'],cwd=P,check=True)
    bench()
    figures()
    import paper
    import figpack
    cases=[{k:str(v) for k,v in row.items()} for row in figpack.atlas(False)]
    assert cases==rows(A/'failure_atlas.csv') and len(cases)==read(A/'decision.json')['failure_rows']
    assert paper.build().encode()==(A/'PAPER_EVIDENCE_SUMMARY.md').read_bytes()
    print('MASTER CHECK PASSED',x['ledger']['whole_chain'],sha(A/'MASTER_SEAL.json'))


if __name__=='__main__':
    execute()
