"""Independent reconstruction from paired records only, also used in Ubuntu."""
from pathlib import Path
import csv
import json
import hashlib
import numpy as np
from collections import defaultdict


def verify(a):
    def data(name):
        with (a/(name+'.csv')).open(encoding='utf-8-sig',newline='') as f:
            return list(csv.DictReader(f))
    def js(name):
        return json.loads((a/(name+'.json')).read_bytes())
    pairs=data('target_pairs')
    summary=data('v5a_summary')
    null=data('v5a_pure_noise')
    ci=data('v5a_intervals')
    lookup=['gate','kind','spectrum','method']
    def tab(rows,cols):
        out={tuple(r[k] for k in cols):r for r in rows}
        assert len(out)==len(rows)
        return out
    s=tab(summary,lookup)
    p=tab(null,lookup)
    c=tab(ci,lookup+['baseline','metric'])
    assert len(pairs)==13824 and s.keys()==p.keys() and len(s)==216 and len(c)==2592
    assert 'f1' not in p[next(iter(p))]
    assert len(tab(pairs,['gate','parent','rep','spectrum','method']))==13824
    fields=('tpr','fpr','fpr_mac','net','roots','any_root')
    groups=defaultdict(list)
    for row in pairs:
        assert int(row['parent'])//8==int(row['cluster'])
        assert row['kind']==('isolated' if int(row['parent'])%8<4 else 'near')
        assert int(row['tpr'])==int(float(row['target_mac'] or '0')>=.8)
        assert int(row['fpr_mac'])==int(float(row['max_false_mac'] or '0')>=.8)
        assert int(row['fpr'])==int(int(row['all_window_before_pairing'])>int(row['window_assigned']))
        assert int(row['net'])==int(row['tpr'])-int(row['fpr'])
        assert int(row['any_root'])==int(int(row['roots'])>0)
        for kind in ('all',row['kind']):
            for spectrum in ('all',row['spectrum']):
                groups[row['gate'],kind,spectrum,row['method'],int(row['cluster'])].append(
                    [int(row[k])*(1 if k=='roots' else 100) for k in fields])
    draws=np.random.default_rng(298021).integers(16,size=(4000,16),dtype=np.int64)
    def averages(key):
        a0=np.array([groups[(*key,j)] for j in range(16)],float)
        assert int(s[key]['n_pairs'])==a0.shape[1]*16
        return a0.mean(axis=1)
    peak=0.
    for key,row in s.items():
        z=averages(key)
        result=[float(row[k]) for k in ('TPR_target_pct','FPR_removed_pct','FPR_MAC_pct','TPR_minus_FPR_pp')]
        result.extend(float(p[key][k]) for k in ('stable_roots_mean','at_least_one_pct'))
        peak=max(peak,float(np.max(abs(z.mean(0)-result))))
        for base in ('Wsingle','Init-EBP'):
            d=z-averages((*key[:3],base))
            samples=d[draws].mean(1)
            calc=np.vstack([d.mean(0),np.percentile(samples,[2.5,97.5],axis=0)])
            target=np.array([[float(c[(*key,base,m)][x]) for m in fields] for x in ('delta','lo','hi')])
            peak=max(peak,float(np.max(abs(calc-target))))
    assert peak<1e-10,peak
    proof=js('flightcheck')
    assert proof['passed'] and proof['serial_parallel_bytes']
    assert proof['clean']['present']==128 and proof['clean']['removed']==0
    assert proof['arithmetic']['max_error']<1e-12
    assert len(data('parents'))==128 and len(data('exposures'))==768
    gam=data('gamma_by_event')
    assert len(gam)==2304
    for r in data('v5a_gamma'):
        v=np.array([float(x['g%02d'%j]) for x in gam if x['state']==r['state']
                    and r['kind'] in ('all',x['kind']) and r['spectrum'] in ('all',x['spectrum'])
                    for j in range(24)])
        assert len(v)==int(r['n_inputs']) and np.all((0<=v)&(v<=1))
        assert abs(v.mean()-float(r['mean']))<1e-12
        assert abs((v==0).mean()-float(r['frac_zero']))<1e-12
    rec=js('decision')
    assert rec['training']==0 and not rec['third_specimen_accessed'] and rec['no_empty_truth_f1']
    assert js('shards')['pLSCF']==20736 and js('shards')['LSFD']==41472
    assert hashlib.sha256((a/'preflight_import_HOLD.json').read_bytes()).hexdigest()=='648df3d005e0a1f9537aef1f88b81abab82609cecd075de97f592ab75c015455'
    assert rec['tradeoff_primary']==any(r['tpr'][0]>0 and r['fpr'][1]>0 for r in rec['primary_contrasts'])
    print('V5a verification PASS 13824 pairs, 2592 intervals, maximum error',peak)
    return peak


if __name__=='__main__':
    verify(Path(__file__).resolve().parent)
