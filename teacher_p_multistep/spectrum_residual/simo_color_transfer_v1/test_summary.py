"""Pre-specified, paired, parent-level confidence intervals. Read archived tables only."""
from crio import *
from compare import paired,defaultdict
from choose import pool
def cross(pairs,tag,comps,ref,seed=273117):
    a,b=paired(tag,pairs,comps,ref,seed,10000)
    for r in a:r.update(source=tag,contrast=r['method']+'-'+r['base'])
    return a,b
def diagnostics(terms):
    def one(t):
        risk=float(t['risk'])
        corrected=float(t['corrected'])
        assert abs(risk-corrected-float(t['lower_bound']))<1e-12
        return risk,corrected,risk-corrected
    result=[]
    for j in [0,5]:
        pick=[r for r in terms if int(r['db'])==j and int(r['active'])]
        assert len(set(r['id'] for r in pick))==len(pick)
        a=np.array([one(r) for r in pick]);groups=np.array([r['st'] for r in pick])
        rng=np.random.default_rng([273117,j])
        boot=np.zeros((10000,3))
        for st in sorted(set(groups)):
            x=a[groups==st];n=len(x)
            boot+=rng.multinomial(n,np.full(n,1/n),size=10000)@x/len(a)
        result.append(dict(db=j,parents=len(a),risk=a.mean(0)[0],corrected=a.mean(0)[1],lower_bound=a.mean(0)[2],
          lo=np.quantile(boot[:,2],.025),hi=np.quantile(boot[:,2],.975)))
    return result
def summarize():
    d=out/'confirmation'
    selection=out/'selection';verify(selection)
    picked=read(selection/'chosen.json');win=picked['candidate']
    wc=out/'white_check';verify(wc)
    fit=verify(out/'training')['fit']
    old=read(out/'training'/'parents.json')
    for i in range(8):old+=read(out/f'V{i:02d}'/'parents.json')
    allp=[];records=[];checks=[];hits=defaultdict(dict);nfe=0;hs={}
    for q in range(16):
        tag=f'C{q:02d}';path=out/tag
        a=verify(path)
        assert a['selection']==sha(selection/'OK.json') and a['witness']==sha(wc/'OK.json')
        assert a['chosen']==win and a['fit']==fit and a['white_invariant']
        assert a['split']==273103 and a['seed']==273113 and a['teacher']==TEACHER
        assert a['source']==source('phaseB.md','physical.py','views.py','panel.py','calibrator.py','assemble.py','witness.py','witness.md','confirm.py','confirmation.md')
        hs[tag]=sha(path/'OK.json');nfe+=a['nfe']
        allp+=read(path/'parents.json')
        records+=rows(path/'records.csv')
        checks+=rows(path/'risk.csv')
        for r in rows(path/'matched.csv'):
            key=r['id'],int(r['rep']),r['spectrum'],r['method']
            assert int(r['mode']) not in hits[key]
            hits[key][int(r['mode'])]=[float(r[k]) for k in ('df','dzpp','mac')]
    unique(allp,old)
    assert len(allp)==512 and nfe==42240 and len(checks)==1024
    wc_methods=['raw','P1','U','Wiener','Ucal']
    cc_methods=['raw','P1','U','BS','Wiener','CE4','CE4cal',*sorted(set([win,'S','J','J0']))]
    whites=pool([r for r in records if r['spectrum']=='W'],wc_methods)
    colored=pool([r for r in records if r['spectrum']!='W'],cc_methods)
    assert len(whites)==1024 and len(colored)==2048
    white_by_key={(v['id'],v['db']):v for v in whites}
    for t in colored:
        w=white_by_key[t['id'],t['db']]
        assert t['active']==w['active']
        t.update({('W'+k):w[k] for k in ('U','raw','P1')})
    groups={'all':colored,'active':[t for t in colored if t['active']]}
    for g in ['D','L']:groups[g]=[v for v in colored if v['noise']==g]
    for g in range(1,5):groups[f'tier{g}']=[v for v in colored if int(v['st'])==g]
    for z in [0,5]:
        groups[f'{z}dB']=[v for v in colored if v['db']==z]
        for n in 'DL':groups[f'{n}_{z}dB']=[v for v in colored if v['db']==z and v['noise']==n]
    table=[];common=[];medians=[]
    for label,v in groups.items():
        for method in cc_methods:
            snrs=np.array([float(t[method]['snr']) for t in v])
            medians.append(dict(group=label,method=method,median_db=np.median(snrs),q10=np.quantile(snrs,.1),q90=np.quantile(snrs,.9)))
            shared=[];added=lost=0
            for t in v:
                pre=t['id'],t['db'],t['noise']
                p,r=hits[pre+('U',)],hits[pre+(method,)]
                shared+=[p[k]+r[k] for k in p.keys()&r.keys()]
                added+=len(r.keys()-p.keys());lost+=len(p.keys()-r.keys())
            if shared:
                common.append(dict(group=label,method=method,n=len(shared),added=added,lost=lost,
                   **dict(zip('U_df U_dzpp U_mac df dzpp mac'.split(),np.mean(shared,axis=0)))))
        stats,parents=cross(v,label,cc_methods,'U')
        if label=='all':tab(d/'parents.csv',parents)
        table+=stats
        if label in ('all','active','D','L','0dB','5dB'):
            extra=[win,'BS','CE4','J','CE4cal','U','WP1','WU','Wraw','raw','P1','S','J0']
            extra=list(dict.fromkeys(extra))
            paired_refs={}
            contrasts={k+'Minus'+h:{k:1,h:-1} for k,h in [(win,'BS'),('J','S'),('J','J0'),(win,'WU'),(win,'raw'),('U','WU'),('CE4cal','CE4')]}
            contrasts['DID']={win:1,'WU':-1,'raw':-1,'Wraw':1}
            rows2,_=paired(label,v,extra,paired_refs,273117,10000,alt=contrasts)
            for r in rows2:
                if r['method'] in contrasts:
                    r.update(contrast=r['method'],source=label)
                    table.append(r)
    for label,a in [('white',whites),('white_0dB',[p for p in whites if p['db']==0]),('white_5dB',[p for p in whites if p['db']==5])]:
        stats,_=cross(a,label,wc_methods,{'P1':'raw','U':'P1','Ucal':'U','Wiener':'raw'})
        table+=stats
        for k in wc_methods:
            v=[float(t[k]['snr']) for t in a]
            medians.append(dict(group=label,method=k,median_db=np.median(v),q10=np.quantile(v,.1),q90=np.quantile(v,.9)))
    tab(d/'statistics.csv',table);tab(d/'common.csv',common);tab(d/'snr.csv',medians)
    tab(d/'focus.csv',[r for r in table if r['metric'] in ('shape_f1','weak','strong','pairs','extras','frf','snr','nmse','complete','f1')])
    tab(d/'orthogonality.csv',diagnostics(checks))
    r,=[r for r in table if r['metric']=='shape_f1' and r['group']=='all' and r['method']==win and r['base']=='U']
    save(d/'primary.json',dict(eligible=bool(picked['eligible']),primary=r,active=sum(t['active'] for t in colored),
       seed=273117,structures=len(allp),test_cols=len(colored),white=len(whites)))
    write_ok(d,inputs=hs,selection=sha(selection/'OK.json'),chosen=win,nfe=nfe,updates=0,
            seed=273117,code=sha(root/'test_summary.py'))
if __name__=='__main__':summarize()
