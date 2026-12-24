"""Post hoc cross-check on the immutable pole ledger. No response regeneration or model selection."""
from crio import rows, tab
import numpy as np
from collections import defaultdict
def audit(D,out):
    clean=0
    tr=defaultdict(dict)
    poles=defaultdict(dict)
    targets=['M1','MU1','M2','MU2','raw1','raw2','raw3','raw5','raw10','raw20','S1','Wjoint1','Wpool1']
    for p in range(12):
        src=D/f'E{p:02d}'
        for pole in [False,True]:
            for r in rows(src/('poles.csv' if pole else 'metrics.csv')):
                tag=r['method']+r['n']
                if tag=='clean1':
                    assert r['db']=='native' and r['spectrum']=='-1'
                    clean+=int(not pole)
                    continue
                if r['spectrum']=='W' or tag not in targets:continue
                k=(int(r['id']),int(r['drive']),r['spectrum'],int(r['db']))
                if not pole:
                    assert tag not in tr[k]
                    tr[k][tag]=r
                else:
                    i=int(r['mode'])
                    v=poles[k,tag]
                    assert i not in v
                    v[i]=r
    assert len(tr)==576 and clean==96 and all(set(v)==set(targets) for v in tr.values())
    keys=list(sorted(tr))
    assert np.array_equal(np.bincount([k[0] for k in keys]),np.full(48,12))
    b=np.zeros((4000,48))
    rng=np.random.default_rng(275091)
    for i in range(4):
        b[:,i::4]=rng.multinomial(12,np.full(12,1/12),size=4000)
    comparisons=[('M1','MU1'),('M2','MU2'),('M2','M1'),('M1','Wjoint1'),('M1','Wpool1'),('S1','M1')]
    comparisons+=[(model,'raw'+str(k)) for model in ['M1','M2'] for k in (1,2,3,5,10,20)]
    summary=[];detail=[];parts=[]
    def boot(a,z,n,m,A,B,weight='opportunities'):
        x=np.bincount(a,weights=A,minlength=48)
        y=np.bincount(a,weights=B,minlength=48)
        c=np.bincount(a,minlength=48)
        den=b@c
        vals=(b@(x-y))[den>0]/den[den>0]
        lo,hi=np.percentile(vals,[2.5,97.5]) if len(vals) else (None,None)
        if len(A):
            summary.append(dict(first=z,second=n,metric=m,unit=weight,total=len(A),parents=(c>0).sum(),
                mean_A=np.mean(A),mean_B=np.mean(B),delta=np.mean(A)-np.mean(B),low=lo,high=hi,valid=len(vals)))
    for z,n in comparisons:
        data=defaultdict(list)
        for k in keys:
            a,r=tr[k][z],tr[k][n]
            u,v=poles[k,z],poles[k,n]
            assert u.keys()==v.keys()
            h1,h2=int(a['joint']),int(r['joint'])
            q1,q2=len(u)+int(a['reported']),len(v)+int(r['reported'])
            base=dict(first=z,second=n,id=k[0],drive=k[1],spectrum=k[2],db=k[3])
            for met in ('joint_f1','rel_frf','drive_frf','extras'):
                data['panel_'+met].append((k[0],float(a[met]),float(r[met])))
            freq=mac=rise=fall=0
            for i,p in u.items():
                t=v[i]
                for field in ['natural','fd','zeta','level_db','weak','beta']:
                    assert p[field]==t[field]
                m,j=int(p['matched']),int(t['matched'])
                ha,hb=int(p['passed']),int(t['passed'])
                if m and j:
                    mac+=ha-hb
                    rise+=int(ha>hb);fall+=int(ha<hb)
                    for col in ('dzpp','dz_signed_pp','fn_rel','mac','node_error','dmpc','angle_deg','qcoef_rel','mass_rel'):
                        if p[col] and t[col]:
                            data['jointly_matched_'+col].append((k[0],float(p[col]),float(t[col])))
                    if p['weak']=='1':
                        data['weak_common_mac'].append((k[0],float(p['mac']),float(t['mac'])))
                else:freq+=ha-hb
                if m and not j:
                    for col in ('dzpp','dz_signed_pp','mac','qcoef_rel'):
                        data['only_first_'+col].append((k[0],float(p[col]),0.))
                if p['weak']=='1':data['weak_recall'].append((k[0],ha,hb))
                if p['weak']=='0' and float(p['level_db'])>-15:data['strong_recall'].append((k[0],ha,hb))
            assert h1-h2==freq+mac
            df=freq*(1/q1+1/q2);dm=mac*(1/q1+1/q2);dc=(h1+h2)*(1/q1-1/q2)
            err=(float(a['joint_f1'])-float(r['joint_f1']))-df-dm-dc
            assert abs(err)<1.e-12
            rec=dict(base,added_frequency_net=freq,mac_up=rise,mac_down=fall,
                     freq_f1=df,mac_f1=dm,reported_f1=dc,error=abs(err))
            detail.append(rec)
            for name,x in [('freq_f1',df),('mac_f1',dm),('reported_f1',dc)]:
                data[name].append((k[0],x,0.))
        for metric,vals in data.items():
            ix,x,y=zip(*vals,strict=True)
            how='only_A_matched_mean_against_zero' if metric.startswith('only_first') else (
                'record_component_against_zero' if metric in ['freq_f1','mac_f1','reported_f1'] else (
                'record' if metric.startswith('panel_') else 'pole'))
            boot(ix,z,n,metric,x,y,how)
        picks=detail[-len(keys):]
        parts.append(dict(first=z,second=n,comparisons=len(picks),max_error=max(v['error'] for v in picks),
            **{f:sum(v[f] for v in picks) for f in ['added_frequency_net','mac_up','mac_down']},
            **{f:np.mean([v[f] for v in picks]) for f in ['freq_f1','mac_f1','reported_f1']}))
    tab(out/'paired_checks.csv',summary);tab(out/'f1_identity.csv',parts)
    tab(out/'components_by_condition.csv',detail)
    assert len(parts)==18 and len(detail)==10368
