"""Read-only Ubuntu summary verification. No raw input, fitting or inference."""
from collections import Counter, defaultdict
import csv
import hashlib
import json
import math
from pathlib import Path
import statistics
import numpy as np

RUN = Path(__file__).resolve().parent
BASE = RUN.parents[1]
ROOT = BASE.parents[4]
PLAN = BASE/'validation_plan_20261231'
OLD = RUN.parent/'v01_d38d028d_20261231'
ETH = BASE/'eth_multi_sensor'/'results'/'hit_segmentation.csv'
DESIGN = BASE/'post_v1_roadmap_20261231'
WF = '.github/workflows/v3b-summary-7efd3f78.yml'
PIN = 'd38d028d46479fe63d2c90649469a1200508a432'
APPROVAL = '7efd3f7885cbd0e0fb459aa4b77d5fd414009846'
V1 = '04ac6dc7948c0581e8ce6133e0b5e46803c95521'
BUDGET = {'pLSCF':3424,'regular_LSFD':6848,'fixed_LSFD':52640}
AB = ['Wsingle','W-EBP','B01.s0','B11.s0','SC-Tune.s0']
B11 = ['B11.s0','B11.s1']
ARMS = {'half':B11,'double':B11,'A':AB,'B':AB}
KEY = 'variant method gate population stratum axis'
METRICS = ('f1','loh','mac','J','U','rejected','phase','amp')
TRIALS = np.random.default_rng(298021).integers(0, 16, (4000,16), dtype=np.int64)
MAX_DIFF = 0.0


def need(condition, *label):
    if not condition:
        raise ValueError(str(label))


def equal(x,y,*label):
    global MAX_DIFF
    d = abs(float(x)-float(y))
    need(math.isfinite(d) and d < 1e-10, *label, x,y,d)
    MAX_DIFF = max(d,MAX_DIFF)


def load(p):
    return json.loads(p.read_bytes(),parse_constant=lambda x:need(False,x))


def records(p):
    with p.open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))


def index(tab,keys):
    data=records(RUN/(tab+'.csv'))
    out = {tuple(r[k] for k in keys.split()):r for r in data}
    need(len(out)==len(data)>0,'unique',tab,keys)
    return out


def digest(data):
    return hashlib.sha256(data).hexdigest()


def hashed(base, entries):
    for k,v in entries.items():
        p = (base/k).resolve()
        need(p.is_relative_to(base) and p.is_file() and digest(p.read_bytes())==v,'hash',k)


def provenance():
    seal=load(RUN/'SEAL.json')
    need({p.name for p in RUN.iterdir()}==set(seal['sha256'])|{'SEAL.json'},'publication inventory')
    hashed(RUN,seal['sha256'])
    need(set(seal['workflow_sha256'])=={WF},'workflow')
    hashed(ROOT,seal['workflow_sha256'])
    hashed(ROOT,seal['frozen_sha256'])
    checks={}
    for name in ('run_manifest','flightcheck','snapshot','fits','scores','signals','reduction','audit'):
        z=load(RUN/(name+'.json'))
        need(z['passed'],name)
        hashed(RUN,z['sources'])
        checks[name]=z
    decision=load(RUN/'decision.json')
    for z in [seal,decision,*checks.values()]:
        need(z['plan']==PIN and z['approval']==APPROVAL and z['stage']=='V3b','pins')
        for k in ('strict_single_channel','third_specimen_sealed','native_only'):
            need(z[k] is True,'flag',k)
        for k in ('third_specimen_accessed','auto_advance','extra_arms','QTF_run','deployment_B',
                  'V5a_started','V3a_started','V3c_started','V4_started','V2_started','V5c_started'):
            need(z[k] is False,'flag',k)
        need(z['training']==z['model_updates']==0 and z['K']==1 and z['reference']=='R4_short','scope')
    a=checks['run_manifest']
    g=a['identity']
    hashed(DESIGN,g['design'])
    hashed(PLAN,{'protocol.json':g['protocol'],'design/eth_splits.csv':g['splits']})
    hashed(OLD,{'SEAL.json':g['v1_seal']})
    need(g['v1_commit']==V1 and g['events']==digest(ETH.read_bytes()),'anchors')
    old=load(OLD/'SEAL.json')
    need(old['weights']==g['verification']['matched_weights']==seal['weights']
         and old['input_seals']==seal['input_seals']==g['verification']['seals_sha256'],'inheritance')
    need(sum(x['shards'] for x in a['legacy'].values())==640
         and sum(x['files'] for x in a['legacy'].values())==2176,'old accounting')
    inp=a['inputs']
    need(inp['overlap_A_short']==0 and inp['scope']=='R4_short only' and inp['A']==224
         and inp['B']==256 and inp['excluded_long_overlap']==35 and inp['short_roles_per_hit']==105
         and inp['roles']['overlap']==0 and inp['roles']['D431_per_test']==280,'short references')
    p=checks['flightcheck']
    need(p['parameters_frozen'] and not p['zero_control_calls'] and p['zero_control_change']==0
         and p['mixed_zero_eb_rows']==3072 and set(p['seed_checks'])=={'0','1'},'preflight')
    for proof in p['seed_checks'].values():
        q=proof['synthetic']
        r=proof['real_Test1_event1']
        need(proof['passed'] and r['passed'] and q['inactive_bytes_equal']
             and not any(q['probe_gamma']) and q['unpadded_single_vs_batch']<1e-6,'invariants')
        for k in ('neighbor_change','odd_max','isolated_same_width','off_row_gradient_b2',
                  'permutation_error','probe_error','mixed_zero_max','zero_psd_error',
                  'inactive_network_calls','inactive_protect_calls'):
            need(q[k]==0,'nonzero',k)
        for k in ('cross_sensor_leakage','odd_max','sensor_permutation_err','zero_noise_max'):
            need(r[k]==0,'real probe',k)
        for v in (q,r):
            need(set(map(float,v['relative_scale']))=={-3.7,.001,1000.}
                 and max(v['relative_scale'].values())<1e-5,'scale')
    snap=checks['snapshot']
    need(snap['methods']==ARMS and snap['gates']==[3,4] and snap['window']=='exp20'
         and snap['nfft']==2048 and snap['budget']==BUDGET,'design')
    ext=load(RUN/'external_index.json')
    listed=Counter()
    totals=Counter()
    for name,items in ext.items():
        h=digest((json.dumps(items,sort_keys=True,ensure_ascii=False,indent=2)+'\n').encode())
        need(h==checks[name]['external_manifest' if name=='signals' else 'manifest'],'external',name)
        if name=='signals':
            need(len(items)==64,'signals')
            continue
        need([x['test'] for x in items]==list(range(1,33)),name)
        for r in items:
            for k in BUDGET:
                totals[k]+=r.get(k,0)
            if name=='fits':
                need(r['per_variant']=={'A':35,'B':40,'half':16,'double':16}
                     and r['pLSCF']==107 and r['regular_LSFD']==214,'fits',r['test'])
                listed.update(r['network'])
            else:
                need(r['pLSCF']==0 and r['fixed_LSFD']==47*35 and r['metric_checks']==214
                     and r['fixed_pairs']==94 and r['transitions']==2140,'scores',r['test'])
    fit=checks['fits']
    score=checks['scores']
    red=checks['reduction']
    need(totals==BUDGET==seal['counts']==decision['counts']==red['counts']==g['budget'],'budget')
    need(fit['network']==dict(listed)==seal['network'] and fit['retries']==fit['controls_refit']==0
         and fit['by_variant']=={'A':1120,'B':1280,'half':512,'double':512},'forward ledger')
    need(score['new_fixed_by_variant']=={'A':7840,'B':8960,'half':17920,'double':17920}
         and score['fixed_LSFD']==52640 and score['metric_checks']==6848,'fixed ledger')
    need(red['seed']==298021 and red['draws']==4000 and
         red['index_sha256']==digest(TRIALS.astype('<i8').tobytes()),'layout draws')
    hashed(RUN,red['sha256'])
    for name in ('signals','audit'):
        hashed(RUN,checks[name]['files'])
    counts={k+'.csv':n for k,n in red['rows'].items()}
    counts.update(checks['audit']['rows'])
    counts.update({'telemetry.csv':1260,'pole_tracks.csv':588})
    need(counts==seal['csv_rows'] and set(counts)=={p.name for p in RUN.glob('*.csv')},'all tables')
    for fname,n in counts.items():
        need(len(records(RUN/fname))==n,'row count',fname)
    print('PASS pinned files, reference scope, seeds, channel checks and fit ledger',dict(totals))
    return decision,red


def event_map():
    layout={int(x['test']):(x['layout'],x['axis']) for x in records(PLAN/'design'/'eth_layouts.csv')}
    tail={(int(x['test']),int(x['event'])):x['tail_db'] for x in records(ETH)}
    meta={}
    for i in range(1,33):
        need(layout[i]==(f'L{(i+1)//2:02}','+x' if i%2 else '+y'),'layout',i)
        for h in range(1,9):
            group='first'
            if h>1:
                v=float(tail[i,h-1])
                need(math.isfinite(v),'tail',i,h)
                group='low' if v<-3 else 'high' if v>3 else 'mid'
            meta[str(i),str(h)]=(*layout[i],group)
    need(Counter(r[2] for r in meta.values())==dict(first=32,low=79,mid=57,high=88),'tail levels')
    for i in range(1,33):
        levels={meta[str(i),str(h)][2] for h in range(2,9)}
        need(not {'low','high'}<=levels,'dose support',i)
    return meta


def group(meta,desc):
    pop,t,a=(desc[k] for k in ('population','stratum','axis'))
    need(pop in ('H1-8','H2-8') and t in ('all','low','mid','high') and a in ('all','+x','+y'),'group')
    idx=[key for key,(layout,axis,level) in meta.items() if
         (pop=='H1-8' or level!='first') and (a=='all' or a==axis) and (t=='all' or t==level)]
    tests={i for i,h in idx}
    layouts=Counter(meta[i,'1'][0] for i in tests)
    support=(len(idx),len(tests),len(layouts),sum(v==2 for v in layouts.values()),105*len(idx))
    need(support==tuple(int(desc[k]) for k in ('n_events','n_tests','n_layouts','n_both','n_roles')),
         'support',pop,t,a,support)
    complete=len(tests)==(32 if a=='all' else 16)
    return idx,complete


def cluster(meta,idx,val):
    tests=defaultdict(list)
    for k in idx:
        tests[k[0]].append(val(k))
    layout=defaultdict(list)
    for i,v in tests.items():
        layout[meta[i,'1'][0]].append(statistics.fmean(v))
    keys=sorted(layout)
    return keys,np.array([statistics.fmean(layout[l]) for l in keys])


def quantiles(r,prefix,series,complete):
    equal(series.mean(),r[prefix+'delta'],'estimate',prefix)
    if not complete:
        need(not r[prefix+'lo'] and not r[prefix+'hi'] and r[prefix+'draws']=='0','partial',prefix)
        return None
    need(series.size==16 and r[prefix+'draws']=='4000','cluster support',prefix)
    sampled=series[TRIALS].mean(axis=1)
    for end,estimate in zip(('lo','hi'),np.percentile(sampled,[2.5,97.5])):
        equal(r[prefix+end],estimate,'percentile',prefix,end)
    return sampled


def paired_scores(meta,decision,red):
    akey='variant method gate test event'
    data=index('test_pairs',akey)
    extra=index('extra_pairs',akey)
    expected={(v,m,g,i,h) for v,methods in ARMS.items() for m in methods for g in ('3','4')
              for i,h in meta if v!='A' or h!='1'}
    need(len(expected)==6848 and set(extra)==expected,'approved events')
    raw={(v,'Raw',g,i,h) for v,m,g,i,h in expected if v in ('A','B')}
    need(set(data)==expected|raw,'Raw is the only additional comparison')
    aliases={}
    for key,r in data.items():
        v,m,g,i,h=key
        need((r['layout'],r['axis'],r['stratum'])==meta[i,h],'previous tail label',key)
        if m=='Raw':
            src=extra[v,'Wsingle',g,i,h]
            for k in METRICS:
                if k in ('mac','f1','loh'):
                    equal(r[k],data[v,'Wsingle',g,i,h]['raw_'+k],'Raw match',k)
                else:
                    for p in ('','s_','raw_'):
                        r[p+k]=src['raw_'+k]
        else:
            need(extra[key]['n_roles']=='105','roles',key)
            r.update(extra[key])
        if v=='half':
            for tag,pr in [('S','s_'),('zero','raw_')]:
                z=dict(r)
                for k in METRICS:
                    z[k]=r[pr+k]
                z['gamma']=r['s_gamma'] if tag=='S' else '0'
                aliases[tag,m,g,i,h]=z

    data.update(aliases)
    scores={}
    for tab,n in [('psd_tail',144),('psd_flat',180),('psd_stress',48)]:
        block=index(tab,KEY)
        need(len(block)==n and not (block.keys() & scores.keys()),'scores',tab)
        scores.update(block)
    intervals=index('intervals',KEY+' base metric')
    need(len(intervals)==2112,'interval inventory')
    family={}
    full=0
    for label,r in scores.items():
        v,m,g,pop,t,a=label
        idx,ok=group(meta,r)
        block={k:data[(v,m,g)+k] for k in idx}
        def level(name):
            return cluster(meta,idx,lambda k:float(block[k][name]))[1].mean()
        if m in (*B11,'W-EBP'):
            equal(r['gamma'],level('gamma'),'gamma',label)
            equal(r['s_gamma'],level('s_gamma'),'s_gamma',label)
        else:
            need(not r['gamma'] and not r['s_gamma'],'non-EB gamma',label)
        for metric in METRICS:
            x=level(metric)
            equal(r[metric],x,'score',label,metric)
            for b,prefix in [('S','s_'),('Raw','raw_')]:
                y=level(prefix+metric)
                equal(r[prefix+metric],y,'baseline',label,metric)
                equal(r['d_'+prefix+metric],x-y,'paired delta',label,metric)
                if metric not in ('f1','loh') and (a!='all' or t!='all'):
                    continue
                q=intervals.pop((*label,b,metric))
                equal(q['candidate'],x,label,metric)
                equal(q['baseline'],y,label,metric)
                ids,z=cluster(meta,idx,lambda k:float(block[k][metric])-float(block[k][prefix+metric]))
                draws=quantiles(q,'',z,ok)
                need(q['status']==('ok' if ok else 'incomplete_stratum'),'interval status',label)
                if ok:
                    full+=1
                    equal(q['bootstrap_sd'],draws.std(ddof=1),'bootstrap SD',label,metric)
                worst=np.min(z) if metric in ('f1','J','mac') else np.max(z)
                equal(q['worst_delta'],worst,'worst',label,metric)
                equal(z[ids.index(q['worst_layout'])],worst,'worst ID',label,metric)
                leave=(z.sum()-z)/(len(z)-1)
                equal(q['loo_min'],min(leave),'LOO min',label)
                equal(q['loo_max'],max(leave),'LOO max',label)
                if (v in ('A','B') and (m,g,pop,t,a,b)==('B11.s0','3','H2-8','all','all','S')
                        and metric in ('f1','loh')):
                    need(q['sim_status']=='ok','family status')
                    family[v,metric]=(z.mean(),draws,q)
                else:
                    need(q['sim_status']=='outside_family' and not q['sim_lo'] and not q['sim_hi'],
                         'outside family',label,metric)
    need(not intervals and full==1248,'interval coverage',len(intervals),full)
    order=[('A','f1'),('A','loh'),('B','f1'),('B','loh')]
    need(set(family)==set(order),'registered family')
    pts=np.array([family[k][0] for k in order])
    boots=np.vstack([family[k][1] for k in order])
    sd=boots.std(axis=1,ddof=1)
    cutoff=np.percentile(np.abs((boots-pts[:,None])/sd[:,None]).max(axis=0),95)
    equal(cutoff,red['simultaneous']['cutoff'],'simultaneous cutoff')
    equal(cutoff,decision['family']['cutoff'],'decision cutoff')
    passes=[]
    for j,(v,k) in enumerate(order):
        q=family[v,k][2]
        col=decision['family']['columns'][j]
        need((col['variant'],col['metric'])==(v,k),'decision order')
        lo,hi=pts[j]-cutoff*sd[j],pts[j]+cutoff*sd[j]
        for name,item in [('delta',pts[j]),('sim_lo',lo),('sim_hi',hi)]:
            equal(q[name],item,v,k,name)
            equal(col[name],item,'decision',v,k,name)
        equal(q['sim_cutoff'],cutoff,'cutoff',v,k)
        passes.append(bool(lo>0 if k=='f1' else hi<0))
        print(v,k,'delta',pts[j],'simultaneous 95%',lo,hi)
    need(all(passes)==decision['joint_improvement']==red['simultaneous']['joint_improvement']
         and decision['branch_improvement']=={'A':all(passes[:2]),'B':all(passes[2:])},'decision mapping')
    need(passes==[False,False,True,True] and decision['decision']=='B_ONLY_DIAGNOSTIC_KEEP_RAW'
         and not decision['deploy_change'] and not decision['next_stage_authorized'],'stop')
    print('PASS 372 score rows, 1248 marginal intervals, 864 descriptive cells, four simultaneous limits')


def fixed_summary(meta):
    pairs=index('fixed_events','variant method base test event')
    need(set(pairs)=={(v,m,b,i,h) for v,methods in ARMS.items() for m in methods if m in B11
                      for b in ('S','Raw') for i,h in meta if v!='A' or h!='1'},'fixed scope')
    tab=index('fixed_poles','variant method base population stratum axis')
    estimated=0
    for (v,m,b,pop,t,a),r in tab.items():
        idx,ok=group(meta,r)
        block={k:pairs[(v,m,b)+k] for k in idx}
        for k in ('fit_err','native_err','loh','mac','angle','phase','amp'):
            for j in ('x','y'):
                field=k+'_'+j
                x=cluster(meta,idx,lambda key:float(block[key][field]))[1].mean()
                equal(x,r[field],v,b,field)
            need(int(r[k+'_n'])==sum(int(s[k+'_n']) for s in block.values())==105*len(idx),
                 'fixed support',v,k)
            z=cluster(meta,idx,lambda key:float(block[key][k+'_x'])-float(block[key][k+'_y']))[1]
            quantiles(r,k+'_',z,ok)
            estimated+=int(ok)
        for k in ('common_ratios','x_ratios','y_ratios'):
            need(int(r[k])==sum(int(s[k]) for s in block.values()),'complex support',k)
    need(len(tab)==78 and estimated==294,'fixed totals',len(tab),estimated)
    print('PASS 3008 fixed pairs, 78 fixed rows, 294 marginal fixed intervals')


def transitions(meta,decision):
    modes=index('mode_transitions',KEY+' base center')
    tr=index('pole_tracks','variant method population stratum axis band')
    signals=index('telemetry','variant method population stratum axis band')
    role_fields=['ref_instances',*['t'+str(i)+str(j) for i in range(3) for j in range(3)],
                 'raw_to_s_misses','rescued','lost_from_s','unmatched_outside',
                 'unmatched_competition','mac_rejected']
    trace_fields='orders orders_empty candidates tracks short_tracks debiased_rejected dedup_merged retained_g3 in_band_g3 retained_g4 in_band_g4'.split()
    for r in modes.values():
        n=int(r['ref_instances'])
        hit=sum(int(r[k]) for k in ['t20','t21','t22'])
        need(sum(int(r[k]) for k in role_fields[1:10])==n==hit+sum(int(r[k]) for k in role_fields[-3:]),
             'transition decomposition')
        need(int(r['rescued'])<=int(r['raw_to_s_misses']) and n%3==0,'rescued')
        equal(100*hit/n,r['pooled_hit_pct'],'pooled hit')
        if r['base']=='S':
            need(int(r['t02'])+int(r['t12'])==int(r['lost_from_s']),'lost')
    for r in tr.values():
        need(int(r['orders'])==17*int(r['n_events']) and int(r['tracks'])==sum(int(r[k]) for k in
             ('short_tracks','debiased_rejected','dedup_merged','retained_g3')),'track partition')
    for r in signals.values():
        need(int(r['n_channel_rows'])==6*int(r['n_events']),'telemetry support')
        if r['method'] in (*B11,'W-EBP'):
            need(0<=float(r['gamma'])<=1 and int(r['bypass_rows'])+int(r['unit_rows'])<=int(r['n_channel_rows']),
                 'EB channels')
        else:
            need(not r['gamma'],'NA gamma')
    events=index('mode_events','variant center test event')
    for item in decision['modes']:
        v,c=item['variant'],item['center']
        support={k:events[(v,c)+k] for k in meta if k[1]!='1'}
        lost=[r for r in support.values() if int(r['lost_from_s'])]
        shared=[r for r in lost if int(r['debiased_rejected'])>0 and int(r['in_band_g3'])==0]
        need(len(lost)==item['loss_events'] and len(shared)==item['coincident_events']
             and item['lost_to_mac']==sum(int(x['t12']) for x in lost),'joint trace',v,c)
        for t in ('all','low','mid','high'):
            for a in ('all','+x','+y'):
                total=modes[v,'B11.s0','3','H2-8',t,a,'S',c]
                track=tr[v,'B11.s0','H2-8',t,a,c]
                idx,_=group(meta,total)
                for source,names in [(total,role_fields),(track,trace_fields)]:
                    for field in names:
                        need(int(source[field])==sum(int(support[k][field]) for k in idx),
                             'mode audit',v,c,t,a,field)
    need(all(r['n_tests']=='0' and not r['low_minus_high_f1'] and not r['low_minus_high_loh']
             for r in records(RUN/'dose_pairs.csv')),'empty paired dose support')
    print('PASS transitions, channel denominators, tracks, and 1792 matched event/band summaries')


def verify():
    decision,red=provenance()
    meta=event_map()
    paired_scores(meta,decision,red)
    fixed_summary(meta)
    transitions(meta,decision)
    # This final display check is separate from the independent arithmetic above.
    from report_v3b import make
    d,report=make()
    need(d==decision and report.encode()==(RUN/'REPORT.md').read_bytes(),'decision and report rendering')
    print('PASS V3b summary only. Maximum scalar reconstruction difference',MAX_DIFF)
    print('STOP',decision['decision'],'training=0 third_specimen_accessed=false')
    return MAX_DIFF


if __name__=='__main__':
    try:
        verify()
    except BaseException as err:
        (RUN/'HOLD.json').write_text(json.dumps(dict(stage='V3b.ubuntu_summary',
             error=str(err),kind=type(err).__name__,max_seen=MAX_DIFF,training=0,
             third_specimen_sealed=True,third_specimen_accessed=False),indent=2)+'\n',encoding='utf-8')
        raise
