"""Static EMA protocol audit. No training, arrays, model imports or scoring."""
import argparse
import csv
import hashlib
import io
import itertools as it
import json
import math
import statistics
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
DESIGN = HERE/'design'
V = BASE/'validation_runs'
V1 = V/'v01_d38d028d_20261231'
V2 = V/'v2b_7efd3f78_20270101'
VA = V/'v5a_7efd3f78_20270101'
OLD = BASE/'validation_plan_20261231'
SOURCES = [OLD/'design/eth_splits.csv', OLD/'design/eth_layouts.csv', OLD/'protocol.json',
           V1/'results/events.csv', V1/'results/fits.json', V1/'SEAL.json',
           V2/'snapshot.json', V2/'fits.json', V2/'SEAL.json',
           VA/'parents.csv', VA/'snapshot.json', VA/'SEAL.json',
           V/'v5c_closeout_20270101'/'MASTER_SEAL.json',
           BASE/'eth_multi_sensor'/'results'/'hit_segmentation.csv',
           BASE/'eth_multi_sensor'/'ETH_MULTI_SENSOR_SEAL.json']
EVENTS = tuple(range(1,9))


def need(condition, why):
    if not condition:
        raise ValueError(why)


def read(p):
    return json.loads(p.read_text(encoding="utf-8"))


def csv_rows(p):
    with p.open(encoding="utf-8-sig",newline="") as f:
        return list(csv.DictReader(f))


def csv_text(rows):
    s = io.StringIO()
    w = csv.DictWriter(s,fieldnames=list(rows[0]),lineterminator='\n')
    w.writeheader()
    w.writerows(rows)
    return s.getvalue()


def dump(obj):
    return json.dumps(obj,indent=2,sort_keys=True,ensure_ascii=False)+'\n'


def digest(data):
    return hashlib.sha256(data.encode('utf-8')).hexdigest()


def marker(p):
    return digest(p.read_text(encoding='utf-8'))


def roles():
    out=[]
    for a in it.combinations(EVENTS,4):
        for h in EVENTS:
            if h in a:
                continue
            c=tuple(i for i in EVENTS if i not in a and i!=h)
            out.append((a,c,h))
    return out


def check_edges(folds):
    need(len(set(folds))==len(folds)==280,'fold uniqueness')
    singles,pairs,triples,held,refs=[Counter() for _ in range(5)]
    for a,c,h in folds:
        need(len(a)==4 and len(c)==3 and tuple(sorted(a+c+(h,)))==EVENTS,'role overlap')
        for t in it.combinations(c,2):
            for s in t:
                singles[s]+=1
                pairs[t]+=1
                triples[c]+=1
                held[h]+=1
                refs[a]+=1
    for d,k,n in zip([singles,pairs,triples,held,refs],[8,28,56,8,70],[210,60,30,210,24]):
        need(len(d)==k and set(d.values())=={n},'unequal design')
    return dict(folds=len(folds),edges=sum(singles.values()),references=len(refs),
                single=len(singles),pair=len(pairs),triple=len(triples),held=len(held),
                uses_per_single=210,uses_per_pair=60,uses_per_triple=30)


def from_repo(p):
    def hits(t):
        return tuple(map(int,t.split()))
    splits=[(hits(r['ref_hits']),hits(r['candidate_pool']),int(r['held_hits']))
            for r in csv_rows(SOURCES[0]) if r['design']=='D431']
    need(splits==roles(),'historical D431')
    maps={int(r['test']):r for r in csv_rows(SOURCES[1])}
    need(Counter((r['layout'],r['axis']) for r in maps.values())==
         Counter(it.product([f'L{i:02}' for i in range(1,17)],['+x','+y'])),'layout map')
    need(read(SOURCES[2])['planned']['contrasts']['fresh_noise_seeds']==p['eth']['seeds']['H5'],
         'V1 seeds')
    need(read(V2/'snapshot.json')['new_paired_seeds']==p['eth']['seeds']['W5'],'extension seeds')
    force=[]
    for r in csv_rows(SOURCES[3]):
        t=int(r['test'])
        need((maps[t]['axis'],maps[t]['layout'])==(r['axis'],r['layout']),'test identity')
        force.append(dict(test=t,layout=r['layout'],axis=r['axis'],event=int(r['event']),
                          peak_as_recorded=r['force_N']))
    parents=[]
    for r in csv_rows(VA/'parents.csv'):
        c=int(r['cluster'])
        if int(r['parent']) in (8*c+c%4,8*c+c%4+4):
            parents.append({k:r[k] for k in ('cluster','parent','kind','n_true','f_star','gap_hz')})
    return force,parents,{s.relative_to(BASE).as_posix():marker(s) for s in SOURCES}


def force_plan(force,p):
    need(len(force)==256 and len({(int(r['test']),int(r['event'])) for r in force})==256,'event keys')
    strata=p['E5']['relative_force_strata']
    need(strata==dict(low=[1,2],mid=[3,4,5,6],high=[7,8]),'strata')
    table=[]
    for i in range(1,33):
        group=[r for r in force if int(r['test'])==i]
        need(sorted(int(x['event']) for x in group)==list(EVENTS),'events')
        val=lambda x: float(x['peak_as_recorded'])
        need(all(val(x)>0 and math.isfinite(val(x)) for x in group),'invalid force')
        med=statistics.median(map(val,group))
        for k,x in enumerate(sorted(group,key=lambda a:(val(a),int(a['event']))),1):
            z,=[a for a,b in strata.items() if k in b]
            table.append(dict(x,rank=k,stratum=z,relative_peak=val(x)/med))
    cases=[]
    for axis,s in it.product(['+x','+y'],strata):
        g=[r for r in table if r['axis']==axis and r['stratum']==s]
        need(len(g)==16*len(strata[s]),'axis by force')
        center=statistics.median(x['relative_peak'] for x in g)
        row=min(g,key=lambda x:(abs(x['relative_peak']-center),int(x['test']),int(x['event'])))
        a=int(row['event'])
        partner,third,h=[1+(a-1+d)%8 for d in (1,2,3)]
        c=tuple(sorted((a,partner,third)))
        ref=tuple(t for t in EVENTS if t not in c and t!=h)
        idx=roles().index((ref,c,h))
        cases.append(dict(case_id=len(cases)+1,axis=axis,stratum=s,test=row['test'],
                          layout=row['layout'],split=f'D431-{idx+1:03}',single=a,
                          added=partner,unused=third,held=h,ref_hits=' '.join(map(str,ref)),
                          relative_peak=row['relative_peak']))
    return table,cases


def lines(parents,p):
    spec=p['E3']
    need(len(parents)==32,'subset size')
    pairs=Counter()
    for x in parents:
        c,i=int(x['cluster']),int(x['parent'])
        need(0<=c<16 and i==8*c+c%4+(4 if x['kind']=='near' else 0),'parent map')
        pairs[c,x['kind']]+=1
    need(pairs==Counter(it.product(range(16),('isolated','near'))),'strata balance')
    grid=[]
    for r,d,z in it.product(parents,spec['offset_bins'],spec['levels_db']):
        f=float(r['f_star'])+4*d
        need(160<=f-8 and f+8<=1200,'edge clipping')
        grid.append(dict(parent=r['parent'],cluster=r['cluster'],kind=r['kind'],
                         offset_bins=d,level_db=z,line_hz=format(f,'.10f')))
    need(len({(r['parent'],r['offset_bins'],r['level_db']) for r in grid})==len(grid)==864,
         'grid')
    return grid

def workload(p,edges,ncases,nparents,ngrid):
    z=p['eth']
    one=z['tests']*len(z['events'])
    need(one==256 and z['layouts']==16 and z['fs_hz']==100 and z['N']==2048,'ETH design')
    arms=p['E1']['added']
    need(arms==p['E2']['log_during_E1']==['He-STSA-adapt','DWT-db14','Hankel-SVD'] and
         p['E1']['K']==1,'new arms')
    need(p['E5']['K3_raw_conditions']==['H5','native'] and not p['E5']['other_K3_methods'],
         'no other triple')
    seeds=z['seeds']
    need(seeds['native']==[None] and seeds['H10']==seeds['W5'] and
         len(set(seeds['H5']+seeds['W5']))==8,'noise roots')
    count=lambda names:sum(len(seeds[s]) for s in names)
    out=[]
    def add(k,status,unit,formula,n):
        out.append(dict(step=k,status=status,unit=unit,factors=formula,
                        pLSCF=n,LSFD_gate3=n,LSFD_gate4=n,LSFD_total=n*2))
    for stage in ('a','b'):
        for cond in p['E1']['stage_'+stage]:
            n=len(seeds[cond])
            add('E1'+stage,'proposed',cond,f'32 tests x 8 hits x {n} streams x 3 methods',
                one*n*len(arms))
    e2=p['E2']
    need(ncases==e2['cases']==6 and e2['replay']==['Raw1','Raw2','B11.s0'],'trace cases')
    add('E2','proposed','archived trace replay','6 cases x 2 inputs x 3 archived methods',
        ncases*len(e2['trace_conditions'])*len(e2['replay']))
    e3=p['E3']
    need(e3['fs_hz']/e3['N']==4 and e3['methods']==['Raw','B11.s0','W-EBP','He-STSA-adapt'],
         'E3 methods or units')
    nstates=len(e3['states'])
    add('E3','proposed','Raw','32 parents x 2 states x (1 + 27 lines)',nstates*(nparents+ngrid))
    per=nstates*(nparents+len(e3['line_exposure'])*ngrid)
    add('E3','proposed','processed','32 parents x 2 states x (1 + 2 x 27 lines) x 3 methods',
        per*(len(e3['methods'])-1))
    add('E4a','WAIT_DATA','measured background','128 parents x 3 states x 5 methods',
        p['E4']['parents']*len(p['E4']['states'])*len(p['E4']['methods']))
    add('E4b','separate_approval','field pilot','no current authorization',0)
    add('E5a','reuse','strata and QC','post-stratification only',0)
    for cond in p['E5']['K3_raw_conditions']:
        n=len(seeds[cond])
        add('E5b','proposed',cond,f'32 tests x 56 triples x {n} streams',
            z['tests']*edges['triple']*n)
    sums={k:sum(r['pLSCF'] for r in out if r['step'].startswith(k)) for k in
          ('E1','E2','E3','E4','E5')}
    need(sums==dict(E1=9984,E2=36,E3=12352,E4=1920,E5=8960),'budget mismatch')
    total=sum(r['pLSCF'] for r in out if r['status']=='proposed')
    need(total==31332 and per*4==14080,'default counts')
    return out,dict(proposed_pLSCF=total,proposed_LSFD=2*total,
                    including_conditional_E4a_pLSCF=sum(sums.values()),
                    including_conditional_E4a_LSFD=2*sum(sums.values()),
                    E1_processing_rows=sums['E1']*6,E2_B11_max_rows=ncases*2*6,
                    E3_logical_cells=per*4,E3_B11_rows=per*24,
                    E4a_min_windows=p['E4']['parents']*4*2*5,
                    E5b_paired_edges=edges['edges']*z['tests']*count(p['E5']['K3_raw_conditions']))


def run(write=False,repo=False):
    p=read(HERE/'protocol.json')
    need(not p['execute'] and p['status']=='DESIGN_ONLY' and
         p['scope']==dict(training=0,model_updates=0,third_specimen_sealed=True,
                           third_specimen_accessed=False,strict_single_channel=True),'scope')
    receipt=read(HERE/'cache_receipt.json')
    need(receipt['verified'] and receipt['files']==1537 and
         receipt['blocks']==dict(reference_blocks=64,native_blocks=32,H5_blocks=128,
                                 W5_blocks=128,H10_blocks=128),'cache receipt')
    if repo or write:
        force,parents,locks=from_repo(p)
    else:
        force=[{k:v for k,v in r.items() if k not in ('rank','relative_peak','stratum')}
               for r in csv_rows(DESIGN/'force_key.csv')]
        parents=csv_rows(DESIGN/'parents.csv')
        locks=read(DESIGN/'source_locks.json')
    edges=check_edges(roles())
    strata,cases=force_plan(force,p)
    grid=lines(parents,p)
    costs,totals=workload(p,edges,len(cases),len(parents),len(grid))
    files={'force_key.csv':csv_text(strata),'cases.csv':csv_text(cases),
           'parents.csv':csv_text(parents),'line_grid.csv':csv_text(grid),
           'workload.csv':csv_text(costs),'source_locks.json':dump(locks)}
    info=dict(status='DESIGN_VALIDATED_NOT_RUN',d431=edges,budget=totals,
              cache_receipt_sha256=marker(HERE/'cache_receipt.json'),
              protocol_sha256=marker(HERE/'protocol.json'),force_key_rows=len(strata),
              E2_cases=len(cases),E3_parents=len(parents),E3_line_cells=len(grid),
              sha256={k:digest(v) for k,v in files.items()},training=0,model_calls=0,
              pLSCF=0,LSFD=0,third_specimen_accessed=False)
    files['audit.json']=dump(info)
    if write:
        DESIGN.mkdir(exist_ok=True)
        for name,content in files.items():
            (DESIGN/name).write_text(content,encoding='utf-8',newline='\n')
    for name,content in files.items():
        need((DESIGN/name).read_text(encoding='utf-8')==content,name)
    return info


if __name__=='__main__':
    arg=argparse.ArgumentParser(description=__doc__)
    arg.add_argument('--repo',action='store_true',help='Compare source tables and manifests too')
    arg.add_argument('--write',action='store_true',help='Regenerate local design tables from repo')
    opts=arg.parse_args()
    print(dump(run(opts.write,opts.repo)['budget']))
