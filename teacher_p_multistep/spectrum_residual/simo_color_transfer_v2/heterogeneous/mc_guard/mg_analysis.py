"""Last, purely descriptive reduction. Same-arm deltas, never a selector."""
from mg_tables import *
import mg_charts as plots

PANELS=('Q','T','F')
def energy_summary(stage,model,dest):
    a=csv(stage/'region_detail.csv.gz')
    z=a[(a.spectrum=='Color')&(a.cal.isin(['L4','L16']))].copy()
    group=['panel','kind','db','cal','region']
    assert not z.duplicated(group).any()
    out=[]
    for _,v in z.iterrows():
        r={k:v[k] for k in group}
        r.update(bins=v.bins,signal_fraction=v.x_share,noise_fraction=v.matched/v.all_matched)
        for key in ('A','MC','Guard',model):
            r[key+'_error_fraction']=v[key]/v['all_'+key] if v['all_'+key]>0 else None
            r[key+'_excess']=(v[key]-v.noise)/v.all_matched
        for key,effect,d2,cross in [('white','MC',v.white,v.xw),('head','A',v['head'],v.xh+v.wh),
                             ('entire','A',v.white+v['head']+v.wh,v.xw+v.xh)]:
            r[key+'_dot']=cross/2/v.all_matched
            r[key+'_step2']=d2/v.all_matched
            r[key+'_delta']=(d2+cross)/v.all_matched
            r[key+'_half']=(d2/4+cross/2)/v.all_matched
            r[key+'_sign']='zero' if d2<=0 else 'wrong' if cross>=0 else 'over' if cross+d2>0 else 'benefit'
        assert abs(r['white_delta']+r['head_delta']-r['A_excess'])<1.e-8
        assert abs(v.A_per_noise-v.A/v.all_matched)<1.e-8
        assert abs(r['head_half']-(v.halfhead-v.MC)/v.all_matched)<1.e-8
        out.append(r)
    b=write(dest,'partition',out,False)
    for key,g in b.groupby(group[:-1]):
        assert len(g)==7
        g=g.set_index('region')
        for col in [v for v in g.columns if v.endswith(('_excess','_delta','_fraction'))]:
            for k in [['peak','offlow','shoulder'],['top10','bottom50','mid']]:
                assert abs(g.loc[k,col].sum()-g.loc['all',col])<1.e-8
    return b

def setup_summary(stage,methods,dest):
    z=csv(stage/'field_detail.csv.gz')
    z=z[z.method.isin(methods)]
    ids=['panel','kind','db','cal','spectrum','gate','uid','site']
    assert not z.duplicated(ids+['method']).any()
    keys=ids[:-2]
    rows=[]
    for label,d in z.groupby(keys):
        extra=[('all',d)]
        if label[0]=='T':
            extra += [('M4',d[d.site=='M4']),('other',d[d.site!='M4'])]
        for group,w in extra:
            assert w.uid.nunique()=={'M4':1,'other':5,'all':SIZES[label[0]]}[group]
            for m,g in w.groupby('method'):
                for ref in ['raw','Wjoint','MC','A','Guard']:
                    if m==ref:continue
                    v=w[w.method==ref].set_index('uid').sort_index()
                    p=g.set_index('uid').sort_index()
                    assert v.index.equals(p.index)
                    r=dict(zip(keys,label))
                    def difference(k):return p[k]-v[k]
                    f=difference('f1')
                    h=difference('forecast')
                    e=difference('err_energy')
                    r.update(group=group,n=len(p),method=m,ref=ref,f1=p.f1.mean(),f1_pp=f.mean()*100,
                        f1_wins=int((f>1e-10).sum()),f1_losses=int((f< -1e-10).sum()),
                        forecast=p.forecast.mean(),held_rel=h.mean()/v.forecast.mean(),
                        held_wins=int((h< -1e-10).sum()),held_losses=int((h>1e-10).sum()),
                        energy_wins=int((e<0).sum()),energy_losses=int((e>0).sum()),
                        ratio=p.err_energy.sum()/p.matched_energy.sum() if p.matched_energy.sum()>0 else None,
                        frf=p.frf.mean(),modal_frf=p.modal_frf.mean(),P=p.P.mean(),J=p.J.mean(),
                        rejected=p.rejected.mean(),unmatched=p.unmatched.mean())
                    rows.append(r)
    write(dest,'placements',rows,False)

def paired_readout(stage,model,dest):
    q=csv(stage/'parents.csv.gz')
    z=q[q.spectrum.isin(['Color','Real','W']) & q.method.isin([model,'Guard','MC','A','raw','Wjoint','Norm'])]
    keys=KEYS[:-1]
    metrics=['P','J','f1','freq_f1','near_both','paired','rejected','unmatched','weak','weak_joint',
             'df','dz','df_rel','dz_rel','mac_avg','frf','forecast','modal_frf','wave_nmse','err_energy','matched_energy']
    z=grouped(z,KEYS,metrics)
    a=z[z.method==model];b=z
    v=a.merge(b,on=keys,validate='one_to_many',suffixes=('','_ref'))
    v=v[v.method_ref!=model].copy()
    for k in ['P','paired','J','unmatched','rejected','f1','freq_f1','near_both','df','dz','df_rel','dz_rel','mac_avg']:
        v[k+'_diff']=v[k]-v[k+'_ref']
    assert (v.P_diff-v.J_diff-v.unmatched_diff-v.rejected_diff).abs().max()<1e-9
    write(dest,'modal_accounting',v,False)

def main(task):
    dest=OUT/task
    control=verify_stage('mgcontrol')
    base=verify_stage('mgstats')
    tuned=base['needs_head_trial']
    final='mgustats' if tuned else 'mgstats'
    model='Tune' if tuned else 'Guard'
    stages=list(dict.fromkeys(['mgstats',final,'mgdrift']))
    results={s:verify_stage(s) for s in stages}
    training=verify_stage('mgtrain') if tuned else {'updates':0}
    assert results[final]['model']==model==results['mgdrift']['result']['model']
    assert all(z['updates']==0 for z in results.values())
    primary=read(OUT/final/'gates.json')
    p1=read(OUT/'mgdrift/gates.json')
    assert not p1['opened'] and primary['proceed_instrument']==p1['all_p0']
    def read0(stage,name='headline'):return csv(OUT/stage/(name+'.csv'))
    h=read0(final)
    k=read0('mgstats')
    mm=['MC','A','Guard']+(['Norm','Tune'] if tuned else [])
    b=energy_summary(OUT/final,model,dest)
    setup_summary(OUT/final,['raw','Wjoint']+mm,dest)
    paired_readout(OUT/final,model,dest)
    plots.phenotype(dest,k,h,b,model,read0(final,'dynamic'),read0(final,'direction_counts'))
    plots.alarms(dest,read0('mgstats','spectra'),read0(final,'spectra'),mm,read0('mgdrift','activation'))
    plots.drift(dest,read0('mgdrift'),model)
    plots.low(dest,h,mm)
    plots.deltas(dest,read0(final,'screens'),model)
    if tuned:plots.train(dest,read0('mgtrain','trace'))
    meta={}
    for stage in stages:
        data=read0(stage,'ledger')
        meta[stage]=dict(scores=int(data.scores.sum()),units=len(data),nfe=int(data.nfe.sum()),seconds=float(data.seconds.sum()),
            replayed=int(data.replayed.sum()) if 'replayed' in data else 0,changes=int(data.changed.sum()) if 'changed' in data else 0,
            paired_changes=int(data.paired_changed.sum()) if 'paired_changed' in data else 0,
            obs=int(data.calls.sum()),peak_score_deviation={n:float(data[n].max()) for n in data if n.startswith(('gap_','pair_gap_'))})
        assert len(data)==118 and meta[stage]['scores']==results[stage]['scores']
    summary=dict(steps=training['updates'],transfer_model=model,comparison=meta,checks=primary,stress=p1,
            eligible_by_performance=bool(primary['proceed_instrument'] and p1['pass_stress']),third_specimen_evaluated=False,
            total_panel_predictions=sum(v['nfe'] for v in meta.values()))
    dump(dest/'overview.json',summary)
    seal(dest,['mg_analysis.py','mg_charts.py','mg_tables.py','GATES.md','DRIFT_PROTOCOL.md','P2_ELIGIBILITY.md'],
         inputs={n:sha(OUT/n/'OK.json') for n in stages},panels=meta,updates=0)
if __name__=='__main__':main(sys.argv[1])
