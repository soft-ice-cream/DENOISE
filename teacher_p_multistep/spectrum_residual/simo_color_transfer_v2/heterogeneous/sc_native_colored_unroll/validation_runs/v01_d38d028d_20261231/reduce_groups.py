"""Read sealed external shards, aggregate six edge comparisons per rotation.
No model, modal extraction, reference selection or fit is performed here.
"""
from collections import defaultdict
import io
import json
import sys
import numpy as np
from vcommon import (RUN, RES, PLAN, PIN, BOUNDARY, gate, require_pass, require, read, work, sha,
                     save, digest, table, write)
from d431 import (LAYOUTS, R4, TESTS, INPUTS, ARMS, SEEDS, verified, packed, stamp)
from edge_stats import METHODS, BASES, COMPS, BASIC, FIDELITY, GATES
from fixed_poles import SIMPLE, MODAL

FULL='all'
S,L=R4
X='B11.s0'
SECOND='B11.s1'
AVERAGE='B11.mean'
EXPOSURES=('fresh4_mean','history','native')
PRIMARY='fresh4_mean'
Y='Raw2'
P='W-EBP'
SEL={k:[j] for j,k in enumerate(INPUTS)}
SEL[PRIMARY]=[2,3,4,5]
BOOT=298021
DRAWS=4000
VECTORS={}
COUNTS={}
LABELS={}
MASKS={}
GROUPS=defaultdict(dict)
OUT={}
MISSING={}
EMPTY=defaultdict(int)
NTESTS=32


def record(name,**z):
    OUT.setdefault(name,[]).append(z)


def push(key,i,s,stat,count=True):
    if key not in VECTORS:
        VECTORS[key]=np.full((32,6),np.nan)
        if count: COUNTS[key]=np.zeros((32,6,2),np.int16)
    if count:
        val,ne,nr=stat
        require(0<=ne<=1680 and 0<=nr<=280 and (ne==0)==(val is None) and
                nr<=ne<=6*nr,('denominator',key,stat))
        COUNTS[key][i-1,s]=ne,nr
    else: val=stat
    if val is not None:
        require(np.isfinite(val),('nonfinite',key,i,s))
        VECTORS[key][i-1,s]=val


def ingest(i,s,doc,fixed):
    def take(kv,values):
        for k,z in values.items(): push((*kv,k),i,s,z)
    for g in GATES:
        for ref in R4:
            d=doc[f'{g}_{ref}']
            for pop,methods in d['scores'].items():
                for m,v in methods.items():
                    take(('score',g,ref,pop,m),v)
                    if pop=='all':
                        require(v['loh'][1:]==[1680,280],('held',i,s,m))
                        require(v['f1'][1:]==[6*d['populations']['all']-6*EMPTY[ref,i],
                                              d['populations']['all']-EMPTY[ref,i]],
                                ('nonempty reference denominator',ref,i,s,m))
            for pair,groups in d['common'].items():
                for pop,group in groups.items():
                    take(('pair',g,ref,pop,pair),group['values'])
                    for k,v in group['support'].items():
                        push(('support',g,ref,pop,pair,k),i,s,v,False)
            for k,v in d['overlap'].items(): take(('overlap',g,ref,FULL,k),v)
            for k,v in d['timing'].items(): take(('timing',g,ref,FULL,k),v)
        for pop,v in doc[f'{g}_cross'].items(): take(('cross',g,'long-short',pop,'B11.s0-Raw2'),v)
    for ref,pops in fixed.items():
        for pop,methods in pops.items():
            for label,v in methods.items(): take(('fixed',0,ref,pop,label),v)


def load():
    locked={}
    for name in ('free','fixed'):
        ok=require_pass(RES/(name+'.json'))
        folder=work()/name
        path=folder/'manifest.json'
        require(ok['manifest']==sha(path),('manifest',name))
        records=read(path)
        require(len(records)==192 and len({r['key'] for r in records})==192,name)
        locked[name]={r['key']:r for r in records}
    for i in TESTS:
        for s,inp in enumerate(INPUTS):
            k=f'T{i:02}_{inp}'
            parts=[]
            for t in ('free','fixed'):
                folder=work()/t
                rec=locked[t][k]
                require(verified(folder,k,rec['version'])==rec,('archive',k,t))
                parts.append(read(folder/(k+'.json')))
            ingest(i,s,*parts)
        if i%4==0:print('V1 verify and collect',i,'/32',flush=True)
    for k in VECTORS:
        if k in COUNTS:
            require(np.array_equal(np.isfinite(VECTORS[k]),COUNTS[k][...,0]>0),('missing accounting',k))
    index=sorted(VECTORS)
    path=work()/'reduction'
    packed(path/'groups.npz',values=np.stack([VECTORS[k] for k in index]),
        counts=np.stack([COUNTS.get(k,np.full((32,6,2),-1,np.int16)) for k in index]))
    save(path/'keys.json',index)
    return {k:sha(path/k) for k in ('groups.npz','keys.json')}


def read_groups():
    folder=work()/'reduction'
    keys=read(folder/'keys.json')
    with np.load(folder/'groups.npz') as z:
        for k,v,n in zip(keys,z['values'],z['counts'],strict=True):
            VECTORS[tuple(k)]=v
            if n[0,0,0]!=-1:COUNTS[tuple(k)]=n


def vec(key,exposure):
    # Strict at the Test level. No selective dropping of a noise replicate.
    return VECTORS[key][:,SEL[exposure]].mean(1)


def scalar(v):
    return float(v) if v is not None and np.isfinite(v) else None


def avg(x):
    a=x[np.isfinite(x)]
    return float(a.mean()) if len(a) else None


def indices(n):
    if n not in MASKS:
        MASKS[n]=np.random.default_rng(BOOT).integers(0,n,size=(DRAWS,n),dtype=np.int64)
    return MASKS[n]


def ci(y,x=None,layout=True):
    """Paired percentile interval. Return diagnostic missing counts, never inflate n."""
    if x is None: x=np.zeros_like(y)
    require(y.shape==x.shape and y.ndim==1,'vector')
    ok=np.isfinite(y)&np.isfinite(x)
    v=np.where(ok,y-x,np.nan)
    a=np.where(ok,y,np.nan)
    b=np.where(ok,x,np.nan)
    w=v.reshape(-1,2).mean(1) if layout else v
    if np.isfinite(w).all():
        sample=w[indices(len(w))].mean(1)
        lo,hi=np.quantile(sample,[.025,.975])
        valid=len(sample)
    else:
        lo=hi=None
        valid=0
    return dict(candidate=avg(a),baseline=avg(b),delta=avg(v),lo=lo,hi=hi,
                n_tests=int(ok.sum()),n_units=int(np.isfinite(w).sum()),draws=valid)


def ratio_ci(y,x):
    a,b=(v.reshape(-1,2).mean(1) for v in (y,x))
    if not np.isfinite(a+b).all() or (b<=0).any():return dict(relative=None,rel_lo=None,rel_hi=None)
    idx=indices(len(b))
    t=100*(a[idx].mean(1)/b[idx].mean(1)-1)
    lo,hi=np.quantile(t,[.025,.975])
    return dict(relative=100*(a.mean()/b.mean()-1),rel_lo=lo,rel_hi=hi)


def score(m,metric,ex=PRIMARY,g=3,ref=S,pop=FULL):
    return vec(('score',g,ref,pop,m,metric),ex)


def pair_value(x,b,k,ex=PRIMARY,g=3,ref=S,pop=FULL,kind='pair'):
    return vec((kind,g,ref,pop,x+'-'+b,k),ex)


def contrast(x,b,k,ex=PRIMARY,g=3,ref=S,pop=FULL):
    if k in BASIC+FIDELITY:
        a,y=(score(m,k,ex,g,ref,pop) for m in (x,b))
        stats=ci(a,y)
        if k=='loh':stats.update(ratio_ci(a,y))
        return stats
    n={'phase_common':'phase_common','amp_common':'amp_common'}.get(k,k)
    return ci(*(pair_value(x,b,n+'_'+suffix,ex,g,ref,pop) for suffix in ('x','y')))


def flat(stats,tag='',fields=('delta','lo','hi')):
    return {tag+k:stats[k] for k in fields}


def push_stats(row,metric,stats,include_points=False):
    fields=('candidate','baseline','delta','lo','hi') if include_points else ('delta','lo','hi')
    row.update(flat(stats,metric+'_',fields))


def basic_decisions():
    candidates=(X,SECOND,AVERAGE)
    out=[]
    for x in candidates:
        for n,original in enumerate(BASES):
            b=original.replace('.s0','.s1') if x==SECOND else (
                original.replace('.s0','.mean') if x==AVERAGE else original)
            tag=dict(tier=1 if not n else 2,input=PRIMARY,gate=3,reference=S,population=FULL,
                     candidate=x,K=1,baseline=b,base_K=2 if b==Y else 1)
            f=contrast(x,b,'f1')
            h=contrast(x,b,'loh')
            yes=bool(f['draws'] and h['draws'])
            row=dict(**tag,n_layouts=min(f['n_units'],h['n_units']),draws=min(f['draws'],h['draws']),
                     F1_lower_positive=f['lo']>0 if yes else None,
                     LOH_upper_negative=h['hi']<0 if yes else None)
            for k in ('f1','loh','J','U','rejected','bad'):
                push_stats(row,k,contrast(x,b,k),True)
            row.update(flat(h,'loh_',('relative','rel_lo','rel_hi')))
            if x!=AVERAGE:
                for k in ('mac_Cpair','phase_common','amp_common','dz_pp_Chit','df_bins_Chit'):
                    push_stats(row,k,contrast(x,b,k),True)
            if x==X:out.append(row)
            else:record('replicate' if x==SECOND else 'two_seed_mean',**row)
    require([r['baseline'] for r in out]==list(BASES),'four mandatory rows')
    OUT['primary']=out
    return out


def long_estimate(row,z,name,points=True):
    stats={k:z[k] for k in ('delta','lo','hi','n_tests','n_units','draws')}
    if points:stats=dict(candidate_value=z['candidate'],baseline_value=z['baseline'],**stats)
    record(name,**row,**stats)


def results():
    for g in GATES:
        for ref in R4:
            for ex in EXPOSURES:
                tag=dict(gate=g,reference=ref,input=ex)
                for m in METHODS:
                    data={k:avg(score(m,k,ex,g,ref)) for k in BASIC+FIDELITY}
                    record('method_summary',**tag,method=m,K=2 if m==Y else 1,**data)
                for x,b in COMPS:
                    comp=dict(**tag,arm=x,base=b)
                    for k in BASIC+FIDELITY:
                        long_estimate(dict(**comp,metric=k),contrast(x,b,k,ex,g,ref),
                                      'intervals' if g==3 else 'intervals_gate4')
                    support=counts_by_pair(g,ref,x,b,ex)
                    common=dict(**comp,**support)
                    for k in ('phase_common','amp_common','mac_Cpair','mac_Chit',
                              'dz_pct_Chit','dz_pp_Chit','df_hz_Chit','df_bins_Chit','df_pct_Chit'):
                        push_stats(common,k,contrast(x,b,k,ex,g,ref),True)
                    for k in ('phase_all_delta','phase_valid_delta','phase_composition','phase_shift_x',
                              'phase_shift_y','amp_all_delta','amp_valid_delta','amp_composition',
                              'phase_Chit','phase_ref01','phase_ref05','phase_reject_both','phase_only_x',
                              'phase_only_y','phase_C','phase_D','phase_E','phase_F','amp_Chit','amp_ref01',
                              'amp_ref05','amp_reject_both','amp_only_x','amp_only_y',
                              'amp_C','amp_D','amp_E','amp_F','angle_Cpair_delta'):
                        push_stats(common,k,ci(pair_value(x,b,k,ex,g,ref)))
                    for metric in ('phase_common_delta','dz_pp_Chit_delta'):
                        denom=COUNTS['pair',g,ref,FULL,x+'-'+b,metric][:,SEL[ex]]
                        common[metric+'_edges']=int(denom[...,0].sum())
                        common[metric+'_folds']=int(denom[...,1].sum())
                    common['planned_edges']=len(SEL[ex])*32*1680
                    closure=pair_value(x,b,'phase_closure_abs',ex,g,ref)
                    common['phase_max_test_closure']=max(closure[np.isfinite(closure)],default=None)
                    record('common_modes',**common)
                if ref==S:
                    for x in (X,SECOND):
                        for k in ('f1','loh','J','U','rejected','mac','phase','amp','dz_pp'):
                            # Same hammer, factorial effects. Interaction is a difference of two differences.
                            suffix=x[-2:]
                            a,b,c,d=[score('B'+w+'.'+suffix,k,ex,g,ref) for w in ('00','01','10','11')]
                            for term,u,v in [('EB_no_P',c,a),('EB_with_P',d,b),('P_no_EB',b,a),
                                             ('P_with_EB',d,c),('EBxP',d-c,b-a)]:
                                long_estimate(dict(**tag,seed=suffix,effect=term,metric=k),ci(u,v),'EBxP')
                        if ex=='native':
                            for branch in ('B00','B01','B10','B11'):
                                m=branch+'.'+x[-2:]
                                for k in BASIC+FIDELITY:
                                    long_estimate(dict(**tag,arm=m,base='Raw',metric=k),
                                                  contrast(m,'Raw',k,ex,g,ref),'native')
                for swap,n in [('disjoint',1),('S',4),('other',4),('both',6)]:
                    r=dict(**tag,overlap=swap,replace_options=n,arm=X,base=Y)
                    for metric in ('f1','J','U','rejected','n_ref'):
                        def sample(key):
                            return vec(('overlap',g,ref,FULL,swap,metric+'_'+key),ex)
                        push_stats(r,metric,ci(sample('x'),sample('y')),True)
                        for suffix in ('shift_x','shift_y','shift_delta'):
                            push_stats(r,metric+'_'+suffix,ci(sample(suffix)))
                    r['loh_delta']=avg(vec(('overlap',g,ref,FULL,swap,'loh_delta'),ex))
                    r['loh_change']=avg(vec(('overlap',g,ref,FULL,swap,'loh_shift_delta'),ex))
                    record('overlap',**r)
                if g==3 and ref==S:
                    for b in ('Raw2','Raw'):
                        for z in ('adjacent','after','held_first','fit_includes_first'):
                            for f in (0,1):
                                for metric in ('f1','loh','J','U','rejected'):
                                    key=('timing',g,ref,FULL,f'{b}_{z}_{f}',metric)
                                    n=COUNTS[key][:,SEL[ex]].sum(axis=(0,1))
                                    long_estimate(dict(**tag,base=b,stratum=z,value=f,metric=metric,
                                        edges=n[0],rotations=n[1]),ci(vec(key,ex)),'timing',False)


def counts_by_pair(g,ref,x,b,ex):
    tag=('support',g,ref,FULL,x+'-'+b)
    def totals(k):
        v=VECTORS[tag+(k,)][:,SEL[ex]]
        require(np.isfinite(v).all(),('count',k,tag))
        return v.sum(1)
    agg={k:int(totals(k).sum()) for k in ('Cpair','Chit','ref_modes','x_pair','y_pair','x_hit',
        'y_hit','common_ratios','x_ratios','y_ratios','invalid_ratios','x_rival','y_rival')}
    for n,c in enumerate(('all','1.70','2.58','4.17','6.30')):
        prefix=f'm{n}_' if n else ''
        transitions={f't{a}{d}':int(totals(prefix+f't{a}{d}').sum()) for a in range(3) for d in range(3)}
        denom=agg['ref_modes'] if not n else int(totals(prefix+'reference').sum())
        require(sum(transitions.values())==denom, ('transition accounting',g,ref,x,b,ex,c))
        record('transitions',gate=g,reference=ref,input=ex,arm=x,base=b,center=c,
               ref_instances=denom,**transitions)
    for label,nu,de in [('ratio','common_ratios','y_ratios'),('hit','Chit','y_hit')]:
        a,y=totals(nu),totals(de)
        r=np.divide(a,y,out=np.full(32,np.nan),where=y>0)
        t=r.reshape(16,2).mean(1)
        for layout,value in enumerate(t,1):
            record('support_by_layout',gate=g,reference=ref,input=ex,arm=x,base=b,
                   metric=label,layout=f'L{layout:02}',coverage=scalar(value),
                   x_axis=scalar(r[2*layout-2]),y_axis=scalar(r[2*layout-1]))
        agg[label+'_coverage']=avg(t)
        agg[label+'_support_layouts']=int(np.isfinite(t).sum())
        agg[label+'_min_layout']=float(np.nanmin(t)) if np.isfinite(t).any() else None
        agg[label+'_worst_layout']=f'L{np.nanargmin(t)+1:02}' if np.isfinite(t).any() else None
    return agg


def reference_sensitivity():
    for ex in EXPOSURES:
        for g in GATES:
            for ref in R4:
                for pop in ('all','complete4','both4'):
                    for x in (X,SECOND):
                        row=dict(gate=g,input=ex,reference=ref,population=pop,arm=x,base=Y)
                        key=('score',g,ref,pop,x,'f1')
                        n=COUNTS[key][:,SEL[ex],1]
                        row.update(folds_per_realization=int(n.sum(0)[0]),min_folds_test=int(n.min()),
                                   tests_contributing=int((n.min(1)>0).sum()))
                        for k in ('f1','loh','J','U','rejected','dz_pct','dz_pp','dz_pct_Chit',
                                  'dz_pp_Chit','phase_common','amp_common','mac_Cpair'):
                            push_stats(row,k,contrast(x,Y,k,ex,g,ref,pop),True)
                        record('reference_sensitivity',**row)
            for pop in ('all','both4'):
                for k in ('f1','loh','J','U','rejected','B11.s0_dz_pp_Chit_delta',
                          'B11.s0_dz_pct_Chit_delta','B11.s0_df_hz_Chit_delta',
                          'B11.s0_phase_common_delta','B11.s0_amp_common_delta','B11.s0_mac_Cpair_delta',
                          *(label+'_'+side for side in ('B11.s0','Raw2') for label in
                            ('joint_assignments','root_switches','assignment_gains','assignment_losses')),
                          *(label+'_'+metric for label in ('shared_short','shared_long','shared_change','shared_count')
                            for metric in ('dz_pp','dz_pct','df_hz','mac','amp','phase'))):
                    a=vec(('cross',g,'long-short',pop,X+'-'+Y,k),ex)
                    if k=='loh':require((a[np.isfinite(a)]==0).all(),'LOH reference dependency')
                    long_estimate(dict(gate=g,input=ex,population=pop,metric=k),ci(a),'reference_change',False)
        for ref in (*R4,'paired_short','paired_long','paired_change'):
            for pop in (('all','complete4','both4') if ref in R4 else ('all','both4')):
                for x in (X,SECOND):
                    for b in ('Raw2','Raw'):
                        row=dict(input=ex,reference=ref,population=pop,arm=x,base=b)
                        for k in (*SIMPLE,*MODAL,'phase_C','phase_D','phase_E','phase_F','amp_C','amp_D','amp_E','amp_F'):
                            def at(t):return pair_value(x,b,k+'_'+t,ex,0,ref,pop,'fixed')
                            z=ci(at('x'),at('y'))
                            push_stats(row,k,z,True)
                            if k in ('phase','loh'):
                                row[k+'_layouts']=z['n_units']
                                row[k+'_folds']=int(COUNTS[('fixed',0,ref,pop,x+'-'+b,k+'_delta')][:,SEL[ex],1].sum())
                        record('fixed_poles',**row)


def sensitivities():
    for x,b in [(X,b) for b in BASES]+[(SECOND,'Raw2')]:
        for k in ('f1','loh'):
            def apply(a,v,label,ex=PRIMARY,layout=True,index=None,detail=''):
                if index is not None:a,v=a[index],v[index]
                z=ci(a,v,layout=layout)
                long_estimate(dict(arm=x,base=b,metric=k,input=ex,selection=label,
                              detail=detail,units='layout' if layout else 'Test'),z,'sensitivity')
            a,v=(score(q,k) for q in (x,b))
            for ex in INPUTS:
                apply(*(score(q,k,ex) for q in (x,b)),label='exposure',ex=ex)
            apply(a,v,'all16')
            apply(a,v,'test32',layout=False)
            for cond,tag,take,size in [('exact8','exact28','1',28),
                                      ('prior_test','omit_prior29','0',29),
                                      ('prior_layout','omit_layout13','0',26)]:
                loc=[i-1 for i in TESTS if LAYOUTS[i][cond]==take]
                require(len(loc)==size,'sensitivity sample')
                apply(a,v,tag,index=loc,layout=size==26)
            for n in range(16):
                apply(a,v,'delete1',index=np.arange(32)//2!=n,detail=f'L{n+1:02}')
            for n in range(2):
                apply(a,v,'sequence_half',index=np.arange(32)//16==n,
                      detail='Test01-16' if not n else 'Test17-32')
            if x==X:
                d=(a-v).reshape(16,2).mean(1)
                for j,t in enumerate(d,1):
                    record('layouts',arm=x,base=b,metric=k,layout=f'L{j:02}',delta=scalar(t),
                           x_axis=scalar(a[2*j-2]-v[2*j-2]),y_axis=scalar(a[2*j-1]-v[2*j-1]))
    # Publish the raw Test-by-stream values for an independent primary reconstruction.
    for g in GATES:
        for i in TESTS:
            for s,ex in enumerate(INPUTS):
                for m in METHODS:
                    row=dict(test=i,layout=LAYOUTS[i]['layout'],axis=LAYOUTS[i]['axis'],
                             exposure=ex,noise_seed=SEEDS[s],gate=g,reference=S,method=m,K=2 if m==Y else 1)
                    for metric in BASIC+('phase','amp','mac','dz_pp'):
                        key=('score',g,S,FULL,m,metric)
                        row[metric]=scalar(VECTORS[key][i-1,s])
                        if metric in ('f1','loh'):
                            row[metric+'_folds']=int(COUNTS[key][i-1,s,1])
                    record(f'groups_gate{g}',**row)
    for i in TESTS:
        for s in SEL[PRIMARY]:
            for b in BASES:
                row=dict(test=i,layout=LAYOUTS[i]['layout'],exposure=INPUTS[s],base=b)
                for k in ('mac_Cpair','phase_common','amp_common','dz_pp_Chit','df_bins_Chit'):
                    for side in ('x','y'):
                        row[k+'_'+side]=scalar(VECTORS['pair',3,S,FULL,X+'-'+b,k+'_'+side][i-1,s])
                record('paired_groups',**row)


def choose(primary):
    f=primary[0]
    w=primary[1]
    gate_record=require_pass(RES/'gate_V1_0.json')
    enough=all(k['draws']==DRAWS for k in primary) and gate_record['windows'][S]['empty']==0
    joint=bool(enough and f['F1_lower_positive'] and f['LOH_upper_negative'])
    learn=bool(joint and w['F1_lower_positive'])
    if not enough:status='insufficient_evidence'
    elif not joint:
        status='F1_only' if f['F1_lower_positive'] else 'LOH_only' if f['LOH_upper_negative'] else 'neither_passed'
    elif learn:status='engineering_and_learning'
    elif w['f1_hi']<0:status='engineering_below_protected_Wiener'
    else:status='engineering_only'
    common=next(z for z in OUT['common_modes'] if (z['arm'],z['base'],z['gate'],z['reference'],z['input'])
                ==(X,Y,3,S,PRIMARY))
    support=all(common[k+'_support_layouts']==16 and common[k+'_coverage']>=.8
                and common[k+'_min_layout']>0 for k in ('ratio','hit'))
    stability={}
    for k in ('f1','loh'):
        v=[z for z in OUT['sensitivity'] if z['arm']==X and z['base']==Y and z['metric']==k]
        leave=[z for z in v if z['selection']=='delete1' and z['delta'] is not None]
        # The fourth replicate and the pooled four share no alias in actual inputs.
        fresh_values=[scalar(contrast(X,Y,k,ex)['delta']) for ex in INPUTS[2:]]
        repeat=OUT['replicate'][0][k+'_delta']
        delta=f[k+'_delta']
        mult=1 if k=='f1' else -1
        if None not in fresh_values:
            worst=int(np.argmin(np.array(fresh_values)*mult))
            worst_key=INPUTS[2+worst]
        else:worst_key=None
        stability[k]=dict(leave_one_min=min((z['delta'] for z in leave),default=None),
           leave_one_max=max((z['delta'] for z in leave),default=None),
           delete1_reversed=[z['detail'] for z in leave if delta is not None and z['delta']*delta<0],
           s1_delta=repeat,s1_reversed=(delta*repeat<0 if None not in (delta,repeat) else None),
           per_realization=dict(zip(INPUTS[2:],fresh_values)),worst_realization=worst_key)
    directions={}
    for r,s1 in zip(primary,OUT['replicate'],strict=True):
        b=r['baseline']
        directions[b]={}
        for k in ('f1','loh'):
            delta,repeat=r[k+'_delta'],s1[k+'_delta']
            samples=[z for z in OUT['sensitivity'] if z['arm']==X and z['base']==b and
                     z['metric']==k and z['selection']=='delete1' and z['delta'] is not None]
            directions[b][k]=dict(s1_delta=repeat,s1_base=s1['baseline'],s1_reversed=(
                delta*repeat<0 if None not in (delta,repeat) else None),
                delete1_reversed=[z['detail'] for z in samples if delta is not None and z['delta']*delta<0],
                delete1_valid=len(samples))
    return dict(**BOUNDARY,plan=PIN,passed=True,technical_passed=True,scientific_status=status,
        direction_sensitivity=directions,
        screening_pass=joint,independent_learning_criterion=learn,
        reference_warning=gate_record['warnings'],support_threshold_met=support,
        strong_modal_claim_allowed=bool(joint and not gate_record['full_modal_claim_on_hold'] and support),
        confirmed_noninferiority=False,confirmed_replacement=False,training_authorized=False,
        rule='K1 minus comparator. F1 lower > 0 and arithmetic LOH difference upper < 0. '
             'An independent gain also requires W-EBP F1 lower > 0.',
        trigger_V2=False,stopped_after='V1',next_step='human_review',primary=primary,
        seed_s1=OUT['replicate'],two_seed_equal_score=OUT['two_seed_mean'],
        stability=stability,diagnostic_gate=4,primary_gate=3,reference=S,design='D431',
        cases='native + old HetColor5 + 4 new HetColor5. Only the four new streams enter primary.',
        primary_pairs=215040,independent_structures=1,cluster_count=16,indices_sha256=draw_hash(),
        resamples=DRAWS,bootstrap_seed=BOOT,conditional_intervals=True)


def draw_hash():
    return digest(indices(16).astype('<i8').tobytes())


def calculate():
    require(draw_hash()==read(RUN/'snapshot.json')['indices_sha256'],'bootstrap identity')
    primary=basic_decisions()
    results()
    reference_sensitivity()
    sensitivities()
    return choose(primary)


def main():
    require_pass(RES/'free.json')
    require_pass(RES/'fixed.json')
    require_pass(RES/'recovery.json')
    require_pass(RES/'legacy_phase.json')
    from vcommon import rows as load_rows
    for r in load_rows(RES/'reference_quality.csv'):
        EMPTY[r['reference'],int(r['test'])]+=4*int(r['empty'])
    files=load()
    decision=calculate()
    for name,items in OUT.items():
        path=RES/(name+'.csv') if name!='primary' else RUN/'primary.csv'
        table(path,items)
    save(RUN/'decision.json',decision)
    save(RES/'aggregate.json',dict(**BOUNDARY,plan=PIN,passed=True,source=files,
        grouped_schema='[statistic,Test,exposure] and valid [edges,rotations]. -1 for raw counts.',
        exposure_order=INPUTS,statistics=len(VECTORS),bootstrap_indices=draw_hash(),
        tables={n:len(rows) for n,rows in OUT.items()},zero_new_model_calls=True))
    print('V1 paired results',decision['scientific_status'])
    for r in OUT['primary']:
        print(r['baseline'],*[r[f'{k}_{s}'] for k in ('f1','loh') for s in ('delta','lo','hi')])


if __name__=='__main__':
    gate('V1.aggregate',main)
