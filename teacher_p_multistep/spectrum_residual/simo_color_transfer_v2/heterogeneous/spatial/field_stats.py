"""Post hoc decomposition on six mass configurations of one truss. No fictitious independent tests."""
from verify_common import *
import os
oldhash=verify(old/'emadelta')
sources=checks('J',6,6912,os.environ['UPSTREAM'])
seeds=[274921,276101,276102]
allarms=['raw','Wjoint','MU','M','Norm','Col','Dir','Axis','Radius','Proj','Amp','Ph']
bank=defaultdict(dict);power={};factors={};comparisons=defaultdict(dict);detail=defaultdict(list)
labels=('case','seed','spectrum','db','N','holdout','rep')
def key(r):return tuple(r[k] for k in labels)
def lab(k):return dict(zip(labels,k,strict=True))
cfg=[];exposures=[];reproduction=[]
for i in range(6):
    src=D/f'J{i:02d}'
    z=verify(src);cfg.append(z['case'])
    assert z['previous']==sha(old/f'F{i:02d}/OK.json') and z['seeds']==seeds
    exposures+=rows(src/'identity.csv')
    reproduction+=rows(src/'replay.csv')
    def loadtable(file,target):
        for q in rows(src/file):
            k=key(q);assert k not in target;target[k]=q
    loadtable('energy.csv',power);loadtable('factors.csv',factors)
    for q in rows(src/'results.csv'):
        k=key(q);a=q['method'];assert a not in bank[k]
        bank[k][a]=q
    for q in rows(src/'decomposition.csv'):
        k=key(q);c=q['first'],q['second']
        assert c not in comparisons[k]
        comparisons[k][c]=q
    links=defaultdict(dict)
    for q in gz(src/'links.csv.gz'):
        k=key(q);j=int(q['target']);t=links[k,q['method']]
        assert j not in t and (int(q['passed'])==int(float(q['mac'])>=.8))
        t[j]=int(q['passed'])
    for k,g in bank.items():
        if k[0]!=z['case']:continue
        assert len(comparisons[k])==8
        for (a,b),p in comparisons[k].items():
            s=identity(g[a],g[b],links[k,a],links[k,b])
            assert all(abs(float(p[n])-x)<1.e-9 for n,x in s.items())
    for r in gz(src/'cubes.csv.gz'):detail[key(r)].append(r)
assert len(cfg)==len(set(cfg))==6
assert len(exposures)==len(set(r['Y'] for r in exposures))==6*3*96
assert len(set(r['innovation'] for r in exposures))==6*3*24
assert len(reproduction)==1728 and max(abs(num(r['same_delta'])) for r in reproduction)<1.e-6
assert set(bank)==set(power)==set(factors)==set(comparisons) and len(bank)==6*3*8*9
buckets={'replay':{'274921'},'stream1':{'276101'},'stream2':{'276102'},'new':{'276101','276102'}}
fields=['joint_f1','soft_f1','f1','extra','reported','joint','matched','rel','same_rel',
        'dir_loss','dir_energy','same_dir_energy','scalar','transverse','rel2','same_scalar','same_transverse','same_rel2',
        'mac','fraction','dmpc','dzpp','dz_signed_pp','fn_rel','phase_loss','fixed_n','fixed_mac','fixed_share','fixed_hit']
kinds=['amp','quad','dir']
pairs0=[('M','MU'),('Norm','M'),('Norm','MU'),('Col','Norm'),('Axis','M'),('Amp','M'),('Ph','M'),('Dir','M')]
n=zeros=0
for k,g in bank.items():
    assert set(g)==set(allarms) and len(set(r['refs'] for r in g.values()))==1
    assert k[5] not in k[6].split('+') and len(k[6].split('+'))==int(k[4])
    if k[2]=='W':assert len(set(g[j]['digest'] for j in allarms[2:]))==1
    n+=len(g);zeros+=num(power[k]['u_zero'])+num(power[k]['m_zero'])
    for a,b in [('MU','Norm'),('M','Dir')]:
        for v in ('dir_energy','same_dir_energy'):
            assert abs(num(g[a][v])-num(g[b][v]))<1.e-9
    for rel,v in [('rel2','out_risk_diff'),('same_rel2','risk_diff')]:
        assert abs(num(g['MU'][rel])-num(g['M'][rel])-num(power[k][v]))<1.e-9
    d=factors[k];common=detail[k]
    assert len(common)==int(d['matched_common'])
    assert sum(int(q['resolved']) for q in common)==int(d['resolved'])
    for field in ('poles_pp','direction_pp','drive_pp','unresolved_pp'):
        assert abs(num(d[field])-sum(num(q[field]) for q in common))<1.e-8
    assert abs(num(d['total_pp'])-num(comparisons[k]['M','MU']['total_pp']))<1.e-9
    assert abs(num(d['total_pp'])-sum(num(d[r]) for r in ('only_pair_pp','reports_pp','poles_pp','direction_pp','drive_pp','unresolved_pp')))<1.e-8
assert zeros==0
def choose(k,dataset,sp,db,n):
    case,s,p,d,m,fold,rep=k
    return s in buckets[dataset] and m==n and ((p!='W' and sp=='color') or p==sp) and (d==db or db=='both')
def decomp(records):
    return dict(**means(records,['only_pair_pp','mac_flip_pp','reports_pp','total_pp']),
                **{name:sum(int(x[name]) for x in records) for name in ['freq_gain','freq_loss','mac_up','mac_down','matched_common']})
def factors0(ids):
    set0=[factors[k] for k in ids]
    lev=[q for k in ids for q in detail[k] if q['resolved']=='1']
    u=decomp(set0)
    u.update(means(set0,['poles_pp','direction_pp','drive_pp','unresolved_pp']))
    u.update(means(lev,['poles_mac','direction_mac','drive_mac','rank1','gap']))
    u.update(resolved=len(lev),exact_flips=sum(int(q['cross'])!=0 for q in lev),
           unresolved=u['matched_common']-len(lev))
    return u
def pairvals(ids,first,second,k):
    return np.mean([float(bank[x][first][k])-float(bank[x][second][k]) for x in ids])
pool=[];summary=[];energy=[];effects=[];decomp0=[];flip0=[];vs=[]
conditions=list(product(['replay','stream1','stream2','new'],['1','2'],['color','W','Mx','X','R'],['both','0','5']))
for dataset,N,sp,db in conditions:
    if dataset in ('stream1','stream2') and (sp!='color' or db!='both'):continue
    base=dict(dataset=dataset,N=N,spectrum=sp,db=db)
    selected=[k for k in bank if choose(k,dataset,sp,db,N)]
    required=len(buckets[dataset])*(2 if N=='1' else 1)*3*(3 if sp=='color' else 1)*(2 if db=='both' else 1)
    for case in cfg:
        keep=[k for k in selected if k[0]==case];assert len(keep)==required
        for arm in allarms:
            pool.append(dict(base,case=case,method=arm,n=required,**means([bank[k][arm] for k in keep],fields)))
        if sp=='color' and db=='both':
            flip0.append(dict(base,case=case,n=len(keep),**factors0(keep)))
    for arm in allarms:
        rows0=[bank[k][arm] for k in selected]
        summary.append(dict(base,method=arm,n=len(selected),**means(rows0,fields)))
    flip0.append(dict(base,case='pooled',n=len(selected),**factors0(selected)))
    for s,t in pairs0:
        points=[pairvals([k for k in selected if k[0]==case],s,t,'joint_f1') for case in cfg]
        p=decomp([comparisons[k][s,t] for k in selected])
        assert abs(np.mean(points)*100-p['total_pp'])<1.e-8
        decomp0.append(dict(base,first=s,second=t,n=len(selected),**p,**count(np.array(points))))
    for a,b in [('Norm','Dir'),('Amp','Ph')]:
        for met in ['joint_f1','soft_f1','rel2','same_rel2','dir_energy','fixed_mac','extra']:
            values=[crossed(bank[k],(a,b),met) for k in selected if all(bank[k][x][met] for x in ('MU','M',a,b))]
            if values:
                x=np.mean(values,axis=0)
                effects.append(dict(base,first=a,second=b,n=len(values),key=met,left=x[0],right=x[1],interaction=x[2]))
    keys=['amplitude','quadrature','spatial','risk_diff','ray','line','M_below_ray','M_below_line']
    energy.append(dict(base,n=len(selected),**means([power[k] for k in selected],
        keys+['out_'+u for u in keys]+['amplitude_share','quadrature_share','spatial_share','r_negative','clipped_energy'])))
    for a,b in [('M','MU'),('Norm','M'),('Col','Norm'),('M','Wjoint'),('M','raw'),('Norm','Wjoint'),('Amp','M')]:
        for metric in ('joint_f1','soft_f1','fixed_mac','dir_energy','same_dir_energy','rel','same_rel','extra'):
            delta=[pairvals([k for k in selected if k[0]==c],a,b,metric) for c in cfg
                   if all(bank[k][r][metric] for k in selected if k[0]==c for r in (a,b))]
            if delta:vs.append(dict(base,first=a,second=b,key=metric,delta=np.mean(delta),**count(np.array(delta))))

def col(r):return r['spectrum']=='color' and r['db']=='both'
def all0(r):return r['dataset']=='new' and r['spectrum']=='color' and r['db']=='both'
fresh=[r for r in summary if r['dataset']=='new' or col(r)]
cf=[r for r in flip0 if col(r) or r['case']=='pooled' and r['dataset']=='new']
for name,z in [('summary',summary),('by_config',pool),('contrasts',vs),('f1',decomp0),('effect',effects),
        ('spectral_terms',energy),('attribution',flip0),('main',[r for r in summary if col(r)]),
        ('new_by_config',[r for r in pool if all0(r)]),('main_energy',[r for r in energy if col(r)]),
        ('main_factors',cf),('main_deltas',[r for r in decomp0 if col(r)]),
        ('main_effect',[r for r in effects if col(r)]),('groups',[r for r in fresh if r['dataset']=='new' and
         (r['db']=='both' or r['spectrum']=='color')]),('main_contrasts',[r for r in vs if all0(r)])]:
    tab(out/(name+'.csv'),z)
replay=[]
for case in cfg:
    for arm in ['raw','MU','M','Wjoint']:
        x=[p for p in reproduction if p['method']==arm and p['case']==case]
        h=[p for p in exposures if p['case']==case and p['seed']=='274921']
        replay.append(dict(case=case,method=arm,n=len(x),checks=len(h),
            equal=sum(int(p['exact_'+arm]) for p in h),max_same=max(abs(num(p['same_delta'])) for p in x),
            max_held=max(abs(num(p['frf_delta'])) for p in x),joint_different=sum(abs(num(p['joint_delta']))>1.e-10 for p in x)))
tab(out/'replayed.csv',replay)
r=next(z for z in flip0 if z['dataset']=='replay' and z['case']=='pooled' and z['N']=='2' and col(z))
sources.update(script=sha(Path(__file__)),rows=n,flows=seeds,configurations=cfg,exposures=len(exposures),replayed=r,
     common=sum(len(v) for v in detail.values()),resolved=sum(int(v['resolved']) for v in factors.values()),
     score_errors={f:max(abs(num(z[f])) for z in factors.values()) for f in ['error','invariance','rebuild']},
     analytic_errors={f:max(abs(num(z[f])) for z in power.values()) for f in ['norm_error','closure','out_closure','clip_error','orth_error']})
write_ok(out,**sources)
