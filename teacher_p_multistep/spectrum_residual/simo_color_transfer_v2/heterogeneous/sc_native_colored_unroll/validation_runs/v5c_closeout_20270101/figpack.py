"""Figures are projections of sealed table rows, not extra analysis runs."""
import sys
from pathlib import Path
sys.path.insert(1,str(Path(__file__).resolve().parent.parent/'v5a_7efd3f78_20270101'))
from phasekit import *

import master_audit as audit
S,Q,X,_=audit.S,audit.Q,audit.X,audit.L


def package():
    tic=time.monotonic()
    result={}
    def copy(name,inputs,keep=None):
        records=[]
        tags=[]
        for path,f,filters in inputs:
            src=path/f
            orig=rows(src)
            cols=keep.split() if keep else list(orig[0])
            doc=[{k:x[k] for k in cols} for x in orig if all(x[k] in options for k,options in filters.items())]
            need(doc,'empty figure projection',name,path.name,f,filters)
            records.extend(doc)
            tags.append(dict(run=path.name,file=f,fields=cols,filters=filters,source_sha256=sha(src)))
        dst=A/(name+'.csv')
        table(dst,records)
        result[dst.name]=dict(rows=len(records),inputs=tags,sha256=sha(dst))
    def proj(name,path,f,keep=None,**filters):
        copy(name,[(path,f+'.csv',{k:v.split('|') for k,v in filters.items()})],keep)
    proj('fig1_primary',X,'v2b_primary',gate='3',reference='R4_short',candidate='B11.s0')
    print('projection pilot',time.monotonic()-tic)
    proj('fig1_s1',X,'v2b_primary',gate='3',reference='R4_short',candidate='B11.s1')
    proj('fig1_reference',X,'v2b_primary',candidate='B11.s0',baseline='Raw2')
    proj('fig1_simultaneous',X,'v2b_simultaneous')
    proj('fig1_sensitivity',X,'v2c_sensitivity',candidate='B11.s0|B11.s1',baseline='Raw2')
    proj('fig1_layouts',X,'layout_pairs',gate='3',reference='R4_short',candidate='B11.s0',baseline='Raw2')
    copy('fig2_PSD',[(P,k+'.csv',dict(gate=['3'],method=['B11.s0'],axis=['all']))
          for k in ('psd_tail','psd_flat','psd_stress')],
         'variant population stratum n_events f1 loh J U rejected mac phase amp gamma s_f1 s_loh s_gamma raw_f1 raw_loh')
    proj('fig2_simultaneous',P,'intervals',method='B11.s0',gate='3',population='H2-8',axis='all',
         stratum='all',metric='f1|loh',base='S',variant='A|B')
    proj('fig2_EB_Protect',V,'results/EBxP',gate='3',reference='R4_short',input='fresh4_mean|native')
    proj('fig2_effective',P,'telemetry',method='B11.s0',axis='all',band='1.70|2.58')
    proj('fig2_tracks',P,'pole_tracks',method='B11.s0',axis='all',band='1.70|2.58')
    proj('fig2_transitions',P,'mode_transitions',gate='3',method='B11.s0',axis='all')
    proj('fig3_target',S,'v5a_summary',gate='3')
    proj('fig3_noise',S,'v5a_pure_noise',gate='3')
    proj('fig3_intervals',S,'v5a_intervals',gate='3')
    proj('fig4_fixed',V,'results/fixed_poles',
         'input reference population arm base phase_candidate phase_baseline phase_delta phase_lo phase_hi amp_candidate amp_baseline amp_delta amp_lo amp_hi mac_delta loh_delta',
         input='fresh4_mean|native',population='all',arm='B11.s0')
    proj('fig4_secondary',X,'decoupled_readout_diag',gate='3')
    proj('fig4_x30',Q,'q_x30_risk')
    proj('fig4_x30_partition',Q,'q_x30_partition')
    proj('fig4_four_branch',Q,'q_native_branch_guard')
    proj('fig4_guard',Q,'q_guard_40_by_seed')
    proj('fig4_Q_errors',Q,'q_4branch_frf',gate='3')
    proj('fig4_T',Q,'t_u_decomposition',gate='3')
    proj('fig4_F',Q,'f_mode_attribution')
    proj('fig4_F_ledger',Q,'f_archive_f1_split')
    proj('fig4_sites',Q,'field_leave_one',gate='3',spectra='W|W+Mx+X',method='B11.s0')
    proj('fig4_six',Q,'frozen_6_inequalities',gate='3')
    save(A/'figure_sources.json',result)
    audit.figures()
    print(len(result),'projection tables')
    return result


def atlas(publish=True):
    cases=[]
    def add(source,key,label,value,unit,where):
        cases.append(dict(source=source,key=key,criterion=label,value=value,unit=unit,evidence=where))
    x=rows(A/'fig1_layouts.csv')
    for code in ('H5','W5','H10'):
        for name in ('f1','loh'):
            parts=[z for z in x if z['condition']==code]
            delta={r['layout']:float(r[name+'_x'])-float(r[name+'_y']) for r in parts}
            worst=(min if name=='f1' else max)(delta,key=delta.get)
            for k in dict.fromkeys([worst,'L15','L09']):
                add('ETH '+code,k,('worst layout ' if k==worst else 'named layout ')+name,
                    delta[k],'pp' if name=='f1' else 'LOH','fig1_layouts.csv')
    p=read(P/'decision.json')
    for z in p['family']['columns']:
        add('ETH native '+z['variant']+' minus S',z['worst_layout'],'worst layout '+z['metric'],
            z['worst_delta'],z['unit'],'V3b decision.json / family')
    for m in ('f1','unmatched'):
        for method in ('B11.s0','B11.avg'):
            t=[r for r in rows(Q/'field_leave_one.csv') if r['panel']=='T' and r['gate']=='3' and
               r['spectra']=='W' and r['method']==method and r['baseline']=='Wsingle']
            record=(min if m=='f1' else max)(t,key=lambda r:float(r['delta_'+m]))
            add('T W '+method,record['site'],'worst vs Wsingle '+m,float(record['delta_'+m]),
                'pp' if m=='f1' else 'U','V4 field_leave_one.csv')
    f=[r for r in rows(Q/'field_leave_one.csv') if r['panel']=='F' and r['gate']=='3' and r['spectra']=='W+Mx+X'
       and r['method']=='B11.s0' and r['baseline']=='SC-Tune.s0']
    x=min(f,key=lambda z:float(z['delta_f1']))
    add('F B11.s0','uid='+x['uid'],'lowest delta F1 vs SC-Tune.s0',float(x['delta_f1']),'pp','V4 field_leave_one.csv')
    q=read(Q/'decision.json')
    for y in q['x30']:
        if y['passed']:
            continue
        add('Q X30 '+y['cal']+' '+y['method'],str(y['top1'])+' / '+str(y['top2']),'full forecast upper 95',
             float(y['hi']),'%','V4 q_x30_influence.csv')
    s=read(S/'decision.json')
    for r in s['highest_MAC_false_events']:
        add('V5a removed B11.s0',f"P{r['parent']:03} {r['spectrum']} {r['rep']} {r['f_star']:.3f} Hz",
            'MAC of unassigned root in target window',r['max_false_mac'],'MAC','V5a target_pairs.csv')
    for kind in ('isolated','near'):
        coll=[z for z in rows(A/'fig3_target.csv') if z['method']=='B11.s0' and z['kind']==kind and z['spectrum']!='all']
        worst=max(coll,key=lambda v:float(v['FPR_removed_pct']))
        add('V5a '+kind,worst['spectrum'],'highest removed-window FPR',float(worst['FPR_removed_pct']),'%','fig3_target.csv')
    if publish:
        table(A/'failure_atlas.csv',cases)
    return cases
