"""All preannounced thresholds use the 3-order material. Four-order outputs are reported separately."""
from mg_tables import *
from functools import lru_cache
def estimate(u):
    # seed and ordering equal to the historical bootstrap
    draw=np.random.default_rng(295021).integers(0,12,(4000,12))
    m=np.stack([np.bincount(i,minlength=12) for i in draw])/12.
    idx=['panel','kind','db','cal','spectrum','gate','method']
    cols=['f1','forecast','R','J','P','paired','weak_joint','weak','err_energy','base_energy','matched_energy','frf','wave_nmse']
    g=grouped(u[u.spectrum.isin(['Color','W','Real'])],idx+['cluster'],cols)
    data={k:s.sort_values('cluster') for k,s in g.groupby(idx)}
    @lru_cache(160)
    def lookup(p,kind,db,cal,spec,gate,method):
        a=data[(p,kind,db,cal,spec,gate,method)]
        x=a[cols].to_numpy()
        if p=='Q':
            assert a.cluster.tolist()==list(range(80600,80612))
            x=np.vstack([x.mean(0),m@x])
        else:
            x=x.mean(axis=0,keepdims=True)
        y=dict(zip(cols,x.T))
        if p=='Q':
            assert min(y['weak'])>0
            y['weak_recall']=y['weak_joint']/y['weak']
        if min(y['matched_energy'])>0:
            y['risk']=y['err_energy']/y['matched_energy']
        return y
    return lookup
def stat(x,k='value'):
    a={k:float(x[0])}
    if len(x)>1:
        assert len(x)==4001 and np.isfinite(x).all()
        a[k+'_lo'],a[k+'_hi']=np.quantile(x[1:],[.025,.975])
    return a
def contrast(a,b):
    z=stat((a['f1']-b['f1'])*100,'f1_pp')
    z.update(stat(a['forecast']/b['forecast']-1,'held_rel'))
    if 'weak_recall' in a:z.update(stat((a['weak_recall']-b['weak_recall'])*100,'weak_pp'))
    if 'risk' in a:z.update(stat(a['risk'],'energy_ratio'))
    return z
def rowcheck(scores,interval=False,low=False):
    def val(k,d):return scores.get(k+'_'+d,scores[k]) if interval else scores[k]
    d=dict(f1=val('f1_pp','lo')>=-1.,held=val('held_rel','hi')<=.05)
    if 'weak_pp' in scores:d['weak']=val('weak_pp','lo')>=-2.
    if not low:d['energy']=val('energy_ratio','hi')<=1.05
    return [k for k,ok in d.items() if not ok]
def comparisons(u,dest,candidate):
    lookup=estimate(u)
    rows=[];gate=[];levels=[];ancestry=[]
    for (p,t,db,cal,spec,g),d in u[u.spectrum.isin(['Color','W','Real'])].groupby(['panel','kind','db','cal','spectrum','gate']):
        base=dict(panel=p,kind=t,db=int(db),cal=cal,spectrum=spec,gate=int(g))
        def pull(m,c=cal):return lookup(p,t,db,c,spec,g,m)
        methods=sorted(d.method.unique())
        assert {'raw','Wjoint','A','MC',candidate}.issubset(methods)
        for m in methods:
            a=pull(m)
            tag=dict(base,method=m)
            vals=dict(tag)
            for k in ('f1','forecast','weak_recall','risk','wave_nmse','frf'):
                if k in a:vals.update(stat(a[k],k))
            levels.append(vals)
            for ref in list(dict.fromkeys(['raw','Wjoint','A','MC','Guard',candidate])):
                if m==ref or ref not in methods:continue
                b=pull(ref)
                if m in [candidate,'Guard','A'] or ref in ['raw','A']:
                    rows.append(dict(tag,ref=ref,**contrast(a,b)))
            if g!=3:continue
            if spec=='Color' and (t=='Added' and db in (10,20,30) or t=='Probe' and db==30):
                z=contrast(a,pull('raw'))
                bad=rowcheck(z,True);point=rowcheck(z)
                gate.append(dict(tag,test='High' if t=='Added' else 'Probe',ref='raw',**z,
                                 failed='+'.join(bad),passed=not bad,point_passed=not point))
            if spec=='Color' and t=='Added' and db in (0,5) and cal=='L4':
                z=contrast(a,pull('A'));bad=rowcheck(z,low=True)
                gate.append(dict(tag,test='Low',ref='A',**z,failed='+'.join(bad),passed=not bad,point_passed=not bad))
            if spec=='W' and t=='Added' and db==5 and cal=='L4':
                z=contrast(a,pull('MC'));yes=z['f1_pp']>=-1
                gate.append(dict(tag,test='White',ref='MC',**z,failed='' if yes else 'f1',passed=yes,point_passed=yes))
        if g==3 and cal=='L4' and t=='Added' and spec=='Color' and db==5:
            z=contrast(pull(candidate),pull(candidate,'K'))
            for k,floor in [('f1_pp',-2.),('held_rel',.05),('weak_pp',-5.)]:
                if k not in z:continue
                value=z.get(k+('_hi' if k=='held_rel' else '_lo'),z[k])
                ancestry.append(dict(panel=p,criterion=k,value=value,threshold=floor,
                    passed=bool(value<=floor if k=='held_rel' else value>=floor)))
    write(dest,'paired',rows,False)
    write(dest,'level_intervals',levels,False)
    return write(dest,'screens',gate,False),ancestry
def summary(u,partsum,dest,candidate):
    screen,hist=comparisons(u,dest,candidate)
    s=screen[screen.method==candidate]
    assert s.test.value_counts().to_dict()==dict(High=18,Probe=6,Low=6,White=3)
    for p in SIZES:
        r=partsum[(partsum.panel==p)&(partsum.db==5)&(partsum.cal=='L4')].set_index(['method','batch'])
        for m in (candidate+'0',candidate+'1'):
            for b in 'OV':
                v=100*(r.loc[(m,b),'f1']-r.loc[('raw',b),'f1'])
                hist.append(dict(panel=p,criterion=m+'_'+b+'_raw_pp',value=v,threshold=0.,passed=bool(v>=0)))
    h=write(dest,'blind_checks',hist,False)
    assert len(h)==19
    failed=s[~s.passed].fillna('').to_dict(orient='records')
    status=dict(candidate=candidate,checks=len(s),pass_primary=not len(failed),failed=len(failed),
        errors=[{k:v[k] for k in ['test','kind','panel','db','cal','failed','point_passed']} for v in failed],
        fails_by_test={k:int((~g.passed).sum()) for k,g in s.groupby('test')},
        legacy_fail=int((~h.passed).sum()),pass_legacy=bool(h.passed.all()),
        needs_head_trial=bool(candidate=='Guard' and not s.point_passed.all()),
        proceed_instrument=bool(s.passed.all() and h.passed.all()),opened=False,bootstrap=4000)
    print('Gates',status,flush=True)
    dump(dest/'gates.json',status)
    return status
