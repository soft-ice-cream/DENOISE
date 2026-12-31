"""Recompute the sealed six decisions and all 120 protected-guard intervals on Ubuntu."""
from pathlib import Path
import csv
import json
import numpy as np
from collections import Counter,defaultdict


def verify(p):
    def data(key):
        with (p/(key+'.csv')).open(encoding='utf-8-sig',newline='') as f:
            return list(csv.DictReader(f))
    def read(key):
        return json.loads((p/(key+'.json')).read_bytes())
    d=read('decision')
    assert d['training']==0 and d['model_updates']==0 and d['third_specimen_sealed'] and not d['third_specimen_accessed']
    assert read('flightcheck')['serial_parallel_bytes'] and read('flightcheck')['passed']
    import hashlib
    err=p/'preview_tooling_HOLD.json'
    assert hashlib.sha256(err.read_bytes()).hexdigest()==d['preview']['original_sha256']=='835046794d143eda51e9b405640ca2195ff133b2cd054dfe165dbf5a950a6b38'
    assert read('preview_tooling_HOLD')['stage']=='V4.live_diagnostic'
    # Witnesses from the interrupted summary reader, before separating its row variable.
    assert hashlib.sha256((p/'audit_index_HOLD.json').read_bytes()).hexdigest()=='75c3685544cca5c4be223df0caef45248e66737efe24795fb7fea11e77122255'
    digest=''.join(v.name+':'+hashlib.sha256(v.read_bytes()).hexdigest()+'\n' for v in sorted(p.glob('*.csv')))
    assert hashlib.sha256(digest.encode()).hexdigest()=='e62cf26924f30086063becb5a1ebba8a60b638e448247dea7634ab673cd280df'
    assert hashlib.sha256((p/'decision.json').read_bytes()).hexdigest()=='d1d7bb62060c6d16769a93cb1f904df5c1a8926a74a4452b5d47c7630b7855f5'
    cases=data('native_archive_cases')
    assert sum(int(t['n']) for t in data('cpu_input_rollup'))==len(data('input_receipts'))==2628
    assert sum(int(t['n']) for t in data('native_archive_bridge') if t['metric']=='f1')==d['platform_rows']
    assert len(d['discrete_affected'])==d['discrete_cross_platform']
    assert sum(t['discrete_changed']=='True' for t in cases)==d['discrete_cross_platform']+d['text_only_rows']
    for r in cases:
        assert (r['all_same']=='True')==all(r[k+'_local']==r[k+'_archive'] for k in ['raw','force','Y','S'])
        if r['archive_text_only']=='True':
            assert r['discrete_changed']=='True' and float(r['f1_from_archive_counts'])==float(r['f1'])
            assert all(float(r['delta_'+k])==0 for k in ['weak_hit','unmatched','matched'])
    z=read('budget_actual')
    assert z['passed'] and len(z['shards'])==118
    count=Counter()
    for j in z['shards']:
        count.update(j['counts'])
    assert dict(count)==z['physical']
    assert count['pLSCF']+count['reuse_plscf']==count['H1']==23472
    assert count['LSFD']+count['reuse_lsfd']==29088
    main_rows=data('archived_main')
    assert len(main_rows)==270 and set(r['spectrum'] for r in main_rows)=={'W','Mx','X'}
    assert {r['spectrum'] for r in data('appendix_R')}=={'R'}
    totals=Counter()
    six=data('frozen_6_inequalities')
    assert len(six)==36
    for r in six:
        def mean(m):
            vals=[float(t[r['metric']]) for t in main_rows if t['method']==m and t['gate']==r['gate'] and
                  t['panel']==r['panel'] and t['spectrum'] in r['spectra'].split('+')]
            assert len(vals)==len(r['spectra'].split('+'))
            return np.mean(vals)
        rule=r['rule']
        observed=mean(r['method'])
        threshold=mean('Wsingle')+(.3 if rule=='<=' else 0.)
        margin=(threshold-observed) if rule=='<=' else (observed-threshold)
        passed=margin>0 if rule=='>' else margin>=0
        assert abs(float(r['signed_margin'])-margin)<1e-10 and passed==(r['passed']=='True')
        if r['gate']=='3':
            totals[r['method']]+=int(passed)
    assert dict(totals)==d['passed_six']
    cells=defaultdict(list)
    cols=['spectrum','kind','db','cal']
    for r in data('q_guard_clusters'):
        cells[tuple(r[k] for k in cols)+(r['method'],)].append(r)
    mat=np.random.default_rng(298021).multinomial(12,[1/12]*12,4000)
    def point(k,metric):
        import operator
        tr=sorted(cells[k],key=operator.itemgetter('cluster'))
        assert [int(t['cluster']) for t in tr]==list(range(80700,80712))
        def v(field):
            return np.array([float(t[field]) for t in tr])
        if metric=='weak':
            n=v('weak_hit')
            b=v('weak')
            den=mat@b
            return 100*n.sum()/b.sum(),np.divide(100*(mat@n),den,out=np.full(len(den),np.nan),where=den>0)
        return v(metric).mean(),(mat@v(metric))/12
    def compare(metric,est,truth,i):
        v=sum(r[i] for r in est)/len(est)
        if metric=='energy':
            return v
        if metric=='forecast':
            return 100*(v/truth[i]-1)
        return v-truth[i]
    seen=Counter()
    guard=data('q_guard_40_by_seed')
    assert len(guard)==120
    worst=0
    for t in guard:
        label=tuple(t[k] for k in cols)
        metric=t['metric']
        method=t['method']
        est=[point(label+(m,),metric) for m in (['B11.s0','B11.s1'] if method=='B11.avg' else [method])]
        truth=point(label+('raw',),metric)
        mid=compare(metric,est,truth,0)
        a=compare(metric,est,truth,1)
        a=a[np.isfinite(a)]
        assert len(a)==int(t['valid'])
        low,high=np.quantile(a,[.025,.975])
        gap=max(abs(u-float(t[k])) for k,u in zip(['delta','lo','hi'],[mid,low,high]))
        worst=max(gap,worst)
        ok=low>=float(t['limit']) if t['bound']=='lo' else high<=float(t['limit'])
        assert int(t['pass'])==int(ok) and gap<1e-9,(t,gap)
        seen[method]+=int(ok)
    assert d['passed_guard']==dict(seen)
    bridge=data('q_guard_bridge')
    assert len(bridge)==120 and d['native_guard_flips']==sum(r['pass_native']!=r['pass_archive'] for r in bridge)
    cells.clear()
    for r in data('q_native_guard_clusters'):
        assert int(r['n'])==16
        cells[tuple(r[k] for k in cols)+(r['method'],)].append(r)
    assert len(cells)==90
    native=data('q_native_branch_guard')
    assert len(native)==320
    native.extend(r for r in data('q_native_guard_40_by_seed') if r['method']=='B11.avg')
    assert len(native)==360
    quiet=Counter()
    for t in native:
        label=tuple(t[k] for k in cols)
        metric=t['metric']
        method=t['method']
        est=[point(label+(m,),metric) for m in (['B11.s0','B11.s1'] if method=='B11.avg' else [method])]
        truth=point(label+('raw',),metric)
        delta,a=compare(metric,est,truth,0),compare(metric,est,truth,1)
        a=a[np.isfinite(a)]
        assert len(a)==int(t['valid'])
        lo,hi=np.quantile(a,[.025,.975])
        gap=max(abs(float(t[k])-v) for k,v in zip(['delta','lo','hi'],[delta,lo,hi]))
        assert gap<1e-9 and int(t['pass'])==int(lo>=float(t['limit']) if t['bound']=='lo' else hi<=float(t['limit']))
        worst=max(worst,gap)
        quiet[method]+=int(t['pass'])
    assert {m:quiet[m] for m in seen}==d['native_guard_pass']
    partition=data('q_x30_partition')
    events=data('q_x30_events')
    assert len(events)==1728 and len(d['x30'])==9
    for r in d['x30']:
        def cells_for(tab):
            return [z for z in tab if (z['method'],z['cal'])==(r['method'],r['cal'])]
        v=cells_for(events)
        assert len(v)==192 and len({(a['uid'],a['batch']) for a in v})==192
        den=sum(float(x['raw']) for x in v)
        assert abs(sum(float(x['contribution_pp']) for x in v)-r['native_delta_pp'])<1e-9
        for row in v:
            g='weak_loss' if float(row['delta_weak_hit'])<0 else ('other_J_loss' if float(row['delta_matched'])<0
               else ('U_up' if float(row['delta_unmatched'])>0 else 'remaining'))
            assert g==row['block']
            assert abs(100*(float(row['candidate'])-float(row['raw']))/den-float(row['contribution_pp']))<1e-9
        for part in cells_for(partition):
            group=[x for x in v if x['block']==part['block']]
            assert len(group)==int(part['n'])
            assert abs(sum(float(x['contribution_pp']) for x in group)-float(part['contribution_pp']))<1e-9
    fields=['U_competition','U_representative_boundary','U_short3','U_unsupported_long','U_supported_long']
    t=data('t_folds')
    assert len(t)==864 and sum(int(r['unmatched']) for r in t)==len(data('t_unassigned'))
    assert all(sum(int(r[k]) for k in fields)==int(r['unmatched']) for r in t)
    assert len(data('q_4branch_frf'))==144 and len(data('q_native_branch_guard'))==320
    f=data('f_reference_events')
    split=data('f_archive_f1_split')
    details=data('f_archive_folds')
    assert len(split)==32 and len(details)==1728
    for line in details+split:
        assert abs(float(line['numerator_pp'])+float(line['denominator_pp'])-float(line['delta_f1']))<1e-9
        assert abs(sum(float(line[k]) for k in ('U_delta','rejected_delta','J_delta'))-float(line['P_delta']))<1e-9
    for line in split:
        def value(m):
            return np.mean([float(r['f1']) for r in main_rows if r['method']==m and r['gate']=='3' and
                       r['panel']=='F' and line['spectrum'] in ('all',r['spectrum'])])
        assert abs(value(line['method'])-value(line['baseline'])-float(line['delta_f1']))<1.e-9
    summary=data('f_mode_attribution')
    for r in summary:
        assert int(r['lost'])==int(r['lost_unpaired'])+int(r['lost_rejected'])
        if r['axis']=='all':
            k={'Wsingle':'Ws','SC-Tune.s0':'ST0','SC-Tune.s1':'ST1'}[r['baseline']]
            assert len(f)==int(r['n'])
            assert sum(m[k]=='hit' and m[r['method']]!='hit' for m in f)==int(r['lost'])
            assert sum(m[k]!='hit' and m[r['method']]=='hit' for m in f)==int(r['gained'])
    print('Q/T/F guard and threshold replay PASS',dict(seen),dict(totals),worst)
    return float(worst)


if __name__=='__main__':
    verify(Path(__file__).resolve().parent)
