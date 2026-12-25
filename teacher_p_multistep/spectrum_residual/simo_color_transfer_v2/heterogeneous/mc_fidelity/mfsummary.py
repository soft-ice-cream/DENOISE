"""Compact decision tables. The two real specimens are never pooled into a pass rate."""
from pathlib import Path
import pandas as pd
import numpy as np
from mfdata import dump
def sheet(dest):
    def load(n):return pd.read_csv(dest/(n+'.csv'))
    t=load('blind')
    fixed=load('fixed')
    gate=load('raw_gate')
    pairs=load('paired')
    d=pd.read_csv(dest/'common_modes.csv.gz')
    idx=['panel','db','spectrum','batch','method']
    y=pd.read_csv(dest/'f1_identity.csv.gz').groupby(idx)[['freq_term','reject_term']].mean().reset_index()
    # Each layout has the same number of folds and perturbations for every spectrum.
    e=y[y.spectrum.ne('W')].copy();e.spectrum='Color'
    y=pd.concat([y,e],ignore_index=True)
    e=y.copy();e.batch='OV'
    y=pd.concat([y,e],ignore_index=True).groupby(idx)[['freq_term','reject_term']].mean().reset_index()
    v=y[y.method.str.match(r'^[AB][01](_W)?$')].copy()
    v.method=v.method.str.replace(r'[01]','',regex=True)
    y=pd.concat([y,v.groupby(idx)[['freq_term','reject_term']].mean().reset_index()])
    b=t.merge(y,how='left',on=idx,validate='1:1')
    assert b.freq_term.notna().all() and abs(b.f1-b.freq_term-b.reject_term).max()<1e-8
    cols=['f1','freq_term','reject_term','recall','false','forecast','mac_avg','df_rel','dz_rel','residue1',
          'cpx1','weak_recall','near_both','weak_cpx1','wave_nmse','frf','modal_frf','weak_coverage','R','P','J','paired','rejected']
    def tab(n,u,fields):
        u[fields].to_csv(dest/(n+'.csv'),index=False,float_format='%.10g')
    primary=b[b.batch.eq('OV')&b.spectrum.eq('Color')]
    tab('headline',primary,['panel','db','method']+cols)
    subset=['A','B','Wjoint','raw','CC','CC_W','MC','A_W','B_W','M','M_W']
    tab('by_spectrum',b[b.batch.eq('OV')&b.method.isin(subset)],['panel','db','spectrum','method']+
        ['f1','freq_term','reject_term','forecast','false','weak_recall','near_both','cpx1'])
    tab('by_repeat',b[b.panel.isin(['T','F','Q'])&b.spectrum.isin(['Color','X'])&b.db.eq(5)&b.batch.ne('OV')&
        b.method.isin(subset)],['panel','batch','spectrum','method','f1','freq_term','reject_term','forecast','false','weak_recall'])
    tab('fixed_key',fixed[fixed.db.eq(5)&fixed.spectrum.eq('Color')&fixed.focus.isin(['all','weak'])&
        fixed.panel.isin(['Q','S'])&fixed.method.isin(subset)],
        ['panel','target','focus','method','parents','E','C','S','Cpar','Sperp','Cperp','Spar','proj'])
    tab('paired_key',pairs[(pairs.panel=='Q')&(pairs.db==5)&(pairs.spectrum=='Color')&
        pairs.arm.isin(['A','B','A_W','B_W','CC'])&pairs.base.isin(['A','Wjoint','CC','raw','MC'])],
        ['arm','base','kind','metric','new','old','delta','lo','hi','positive','negative','defined'])
    rows=[]
    for (pnl,arm,base),v in d[d.db.eq(5)&d.spectrum.ne('W')].groupby(['panel','arm','base']):
        r=dict(panel=pnl,arm=arm,base=base)
        for key in ['win','loss','frequency_delta','mac_rejection_delta','reference_n','shared']:r[key]=int(v[key].sum())
        for key in ('delta_mac_shared','delta_cpx_shared','delta_height_shared','delta_zeta_relative'):r[key]=v[key].mean()
        rows.append(r)
    pd.DataFrame(rows).to_csv(dest/'common_key.csv',index=False,float_format='%.10g')
    decisions={}
    for main in ['A','B']:
        out={}
        for panel in ['Q','T','F']:
            g=gate[(gate.panel==panel)&(gate.batch!='OV')&gate.arm.str.startswith(main)]
            s=primary[(primary.panel==panel)&(primary.db==5)].set_index('method')
            assert len(g)==4
            out[panel]=dict(raw_all=bool(g.pass_raw.all()),raw_passes=int(g.pass_raw.sum()),worst_raw=float(g.minus_raw.min()),
               raw=s.loc[main,'f1']-s.loc['raw','f1'],Wjoint=s.loc[main,'f1']-s.loc['Wjoint','f1'],
               CC=s.loc[main,'f1']-s.loc['CC','f1'],mean=s.loc[main,'f1'])
        q=pairs[(pairs.panel=='Q')&(pairs.arm==main)&(pairs.base=='Wjoint')&
                (pairs.spectrum=='Color')&(pairs.kind=='blind')&(pairs.metric=='f1')&(pairs.db==5)].iloc[0]
        decisions[main]=dict(panels=out,sim_interval=[q.lo,q.hi],simulation_advantage=bool(q.lo>0),
             raw_gate=all(g['raw_all'] for g in out.values()),
             physical_advantage=all(out[pn]['Wjoint']>0 for pn in ['T','F']),
             truss_stop=bool(out['T']['raw']<0 or out['T']['Wjoint']<-.03))
    stop=all(a['truss_stop'] and not a['simulation_advantage'] for a in decisions.values())
    shortlist=[m for m,a in decisions.items() if a['raw_gate'] and a['physical_advantage'] and a['simulation_advantage']]
    dump(dest/'screen.json',dict(arms=decisions,formal_stop_1=stop,necessary_conditions_only=shortlist,
          comment='The mechanical protection test and adverse-event review remain necessary. No automatic release.'))
