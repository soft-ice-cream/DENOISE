"""Parent-paired array comparison with unchanged pole reader and source checks."""
from verify_common import *
import os
sources=checks('Z',12,5376,os.environ['UPSTREAM'])
methods=['raw','Wjoint','MU','M','Norm','Dir','Proj','Axis','Radius','Amp','Ph']
data=defaultdict(dict);poles=defaultdict(dict);seeds={};truth=set();risk={}
def key(r):return (int(r['id']),int(r['drive']),r['spectrum'],int(r['db']))
for i in range(12):
    d=D/f'Z{i:02d}'
    for r in rows(d/'results.csv'):
        k=key(r);a=r['method'];assert a not in data[k] and int(r['n'])==1 and k[0]//4==50+i
        data[k][a]=dict(r,refs=r['n_eligible'],matched=r['hits'])
    for r in gz(d/'poles.csv.gz'):
        k=key(r);a=r['method'];j=int(r['mode']);assert j not in poles[k,a]
        poles[k,a][j]=r
    for r in rows(d/'source_rows.csv'):
        assert r['clean'] not in truth;truth.add(r['clean'])
        assert max(float(r[x]) for x in ['dynamic','moment','time','unit_error'])<1.e-7
    for r in rows(d/'identity.csv'):
        k=key(r);assert k not in seeds and r['y']==r['raw'] and abs(float(r['expected'])-k[-1])<1.e-9
        seeds[k]=r
    for r in rows(d/'energy.csv'):
        k=key(r);assert k not in risk
        risk[k]=r
past={r['clean'] for i in range(12) for r in rows(old/f'E{i:02d}/data.csv')}
past.update(r['clean'] for r in rows(old/'emarisk/cases.csv'))
assert len(past)==144 and len(truth)==48 and not past.intersection(truth)
assert set(data)==set(risk)==set(seeds)=={(i,i//4%2,s,db) for i,s,db in product(range(200,248),['W','Mx','R','Pink'],[0,5])}
assert len(set(r['y'] for r in seeds.values()))==384 and len(set(r['white'] for r in seeds.values()))==96
base=('joint_f1','f1','soft_f1','recall','extras','reported','joint','hits','rel','drive_frf','dir_loss','dir_energy','scalar',
      'transverse','rel2','fixed_mac','fixed_phase')
numden={'weak':('weak_success','weak_n'),'strong':('strong_success','strong_n'),'close':('close_both','close_n'),
        'node_recall':('node_joint','node_total')}
cond=('mac','fn_rel','dzpp','dz_signed_pp','dmpc','phase_abs','phase_loss','node_unit','mass_rel','qcoef_rel')
cols=list(base)+list(numden)+list(cond)+['mass_ok']
contrasts=[('M','MU'),('Norm','M'),('Norm','MU'),('M','Dir'),('Dir','MU'),('M','Axis'),('Axis','Radius'),
          ('Radius','Proj'),('Proj','M'),('Amp','M'),('Ph','M'),('M','raw'),('M','Wjoint')]
vals={};pairs=[];effects=[];common=defaultdict(list)
for k,g in data.items():
    tag=dict(zip(['id','drive','spectrum','db'],k)); link={}
    assert set(g)==set(methods)
    if k[2]=='W':assert len(set(g[a]['digest'] for a in methods[2:]))==1
    assert abs(float(g['MU']['rel2'])-float(g['M']['rel2'])-float(risk[k]['risk_diff']))<1e-9
    assert max(abs(float(risk[k][f])) for f in ['closure','clip_error','norm_error','orth_error'])<1e-9
    assert int(risk[k]['u_zero'])==int(risk[k]['m_zero'])==0
    for a,b in [('MU','Norm'),('M','Dir')]:
        assert abs(float(g[a]['dir_energy'])-float(g[b]['dir_energy']))<1e-10
    for arm,r in g.items():
        t=poles[k,arm];assert len(t)==int(r['refs'])==(4 if not k[0]%2 else 11)
        link[arm]={j:int(p['passed']) for j,p in t.items() if int(p['matched'])}
        assert len(link[arm])==int(r['hits']) and sum(link[arm].values())==int(r['joint'])
        v=[(num(r[f]),1.) for f in base]+[(num(r[a]),num(r[b])) for a,b in numden.values()]
        for f in cond:
            q=[float(p[f]) for p in t.values() if p['matched']=='1' and p[f]!='']
            v.append((sum(q),len(q)))
        v.append((sum(p['mass_valid']=='1' for p in t.values()),sum(float(p['beta'])==0 for p in t.values())))
        vals[k,arm]=np.asarray(v)
        assert np.isfinite(vals[k,arm]).all()
    for a,b in contrasts:
        z=identity(g[a],g[b],link[a],link[b])
        pairs.append(dict(tag,first=a,second=b,**z))
        for j in link[a].keys()&link[b].keys():
            u,v=poles[k,a][j],poles[k,b][j]
            assert u['fd']==v['fd'] and u['zeta']==v['zeta']
            if k[2]!='W':
                for f in cond:
                    if u[f] and v[f]:common[a,b,f].append((k[0],float(u[f]),float(v[f])))
    for t in [('Norm','Dir'),('Amp','Ph')]:
        for met in ('joint_f1','soft_f1','rel2','dir_energy','fixed_mac','extras'):
            p,q,r=crossed(g,t,met)
            effects.append(dict(tag,axis=t[0],other=t[1],key=met,first=p,second=q,interaction=r))
assert len(vals)==384*len(methods) and sum(map(len,poles.values()))==48*8*11*7.5
tab(out/'effects_by_record.csv',effects);tab(out/'paired_by_record.csv',pairs)
seed=276131;rng=np.random.default_rng(seed)
means0=[];res=[];micro=[];perparent=[];ec=[];gc=[];f1=[];coll=[]
def choose(group,r):
    sp=r['spectrum'];i=int(r['id']);j=int(r['drive']);b=int(r['db'])
    if group in ('W','Mx','Pink','R'):return group==sp
    return sp!='W' and {'all':True,'beam':i%2==0,'plate':i%2==1,'drive0':j==0,'drive1':j==1,
       'coupled':i%4>=2,'classical':i%4<2,'0dB':b==0,'5dB':b==5}[group]
for group in ['all','W','Mx','R','Pink','0dB','5dB','beam','plate','classical','coupled','drive0','drive1']:
    selected=sorted(k for k in data if choose(group,risk[k]))
    ids=np.unique([k[0] for k in selected])
    B=boot_weights(ids,rng)
    stats={}
    for arm in methods:
        X=np.zeros((len(ids),len(cols),2))
        for k in selected:X[np.searchsorted(ids,k[0])]+=vals[k,arm]
        assert np.all(X[:,0,1]==len(selected)//len(ids))
        u,p,v=boot(X,B);stats[arm]=(u,p,v)
        means0.append(ratios(group,u,cols,len(selected),len(ids),arm))
        if group in ('all','W'):
            for i,r in zip(ids,p):perparent.append(dict(group=group,id=i,method=arm,**{k:clean(g) for k,g in zip(cols,r)}))
        for z,f in enumerate(cols):
            micro.append(dict(group=group,method=arm,key=f,value=clean(u[z]),top=X[:,z,0].sum(),den=X[:,z,1].sum(),**ci(v[:,z])))
    for a,b in contrasts:
        diff,ps,samples=[x-y for x,y in zip(stats[a],stats[b])]
        for z,f in enumerate(cols):
            res.append(dict(group=group,first=a,second=b,key=f,delta=clean(diff[z]),**ci(samples[:,z]),**count(ps[:,z])))
        selected1=[r for r in pairs if r['first']==a and r['second']==b and choose(group,r)]
        assert len(selected1)==len(selected)
        f1.append(dict(group=group,first=a,second=b,n=len(selected),
                       **means(selected1,['freq_gain','freq_loss','mac_up','mac_down','only_pair_pp','mac_flip_pp','reports_pp','total_pp'])))
    for t,met in product(['Norm','Amp'],['joint_f1','soft_f1','rel2','dir_energy','fixed_mac','extras']):
        rows0=[r for r in effects if r['key']==met and r['axis']==t and choose(group,r)]
        assert len(rows0)==len(selected)
        for part in ('first','second','interaction'):
            per=np.array([np.mean([r[part] for r in rows0 if r['id']==i]) for i in ids])
            ec.append(dict(group=group,axis=t,key=met,part=part,delta=per.mean(),**ci(B@per/len(ids)),**count(per)))
    terms=('risk_diff','amplitude','quadrature','spatial','amplitude_share','quadrature_share','spatial_share','ray','line',
           'M_below_ray','M_below_line','r_negative','r_grow','clipped_energy')
    for f in terms:
        p=np.array([np.mean([float(risk[k][f]) for k in selected if k[0]==i]) for i in ids])
        gc.append(dict(group=group,key=f,avg=p.mean(),sums=sum(float(risk[k][f]) for k in selected),n=len(selected),**ci(B@p/len(ids)),**count(p)))
    if group=='all':
        for (a,b,met),triples in common.items():
            h,r,s=map(np.asarray,zip(*triples,strict=True))
            t=np.searchsorted(ids,h)
            col=lambda x:np.bincount(t,weights=x,minlength=len(ids))
            w=col(np.ones(len(t)))
            resampled=B@w;ok=resampled>0
            coll.append(dict(first=a,second=b,key=met,n=len(h),parents=int(sum(w>0)),left=r.mean(),right=s.mean(),
                             delta=np.mean(r-s),median=np.median(r-s),**ci((B@col(r-s))[ok]/resampled[ok])))

for file0,a in dict(averages=means0,intervals=micro,comparisons=res,components=ec,gains=gc,paired=f1,
                    common_modes=coll,parents=perparent).items():tab(out/(file0+'.csv'),a)
tab(out/'focus.csv',[r for r in res if r['group']=='all' or r['key']=='joint_f1'])
tab(out/'denominators.csv',[r for r in micro if r['group']=='all'])
tab(out/'focus_energy.csv',[r for r in gc if r['group'] in ['all','W','Mx','R','Pink']])
tab(out/'mechanism.csv',[r for r in ec if r['group']=='all'])
sources.update(script=sha(Path(__file__)),seed=seed,metrics=len(vals),poles=sum(map(len,poles.values())),
           distinct_truth=len(truth),distinct_noise=len({p['white'] for p in seeds.values()}),
           noise_max=max(abs(float(r['realized'])-int(r['db'])) for r in seeds.values()),
           clean_prior=len(past),pair_error=max(p['error'] for p in pairs),cases=len(risk),
           max_checks={f:max(float(p[f]) for p in risk.values()) for f in ['norm_error','clip_error','orth_error','closure']})
write_ok(out,**sources)
