"""Read-only validation and analysis of locked simulations, no model execution."""
from aggregate import *
from riskstats import choices
def sim_out(tag):
    d=data/tag
    result=assemble(d,'C',16,10000,extra_sources=['evaluate.py','riskstats.py'])
    assert result['parents']==512 and result['cases']==3072
    repo=root.parents[2]
    for k,v in result['source'].items():assert sha(repo/k)==v,k
    history=defaultdict(set)
    hist=[]
    for path in sorted((root/'artifacts').glob('*/parents.json'))+[data/'devsummary/parents.json']:
        prior=read(path)
        if not isinstance(prior,list):continue
        for u in prior:
            for k in ('id','clean','first_hash','geometry'):
                if isinstance(u,dict) and k in u:history[k].add(u[k])
        hist.append(dict(file=str(path.relative_to(repo)),sha=sha(path),n=len(prior)))
    assert len(hist)>=42
    ps=read(d/'parents.json')
    for k in ('id','first_hash','geometry','clean'):
        assert not {p[k] for p in ps}&history[k],k
    assert not {p['first_hash'] for p in ps}&history['clean']
    tab(d/'separation.csv',hist)
    tabs=[];sen=[];arms=result['arms'];co={};verify_counts=Counter()
    for k,v in result['sources'].items():
        h=data/k
        r=verify(h)
        assert r['replay_equal']
        verify_counts[r['cpu']]+=1
        for t in rows(h/'records.csv'):
            q=t['id'],t['rep'],t['spectrum']
            if q not in co:co[q]=dict(id=t['id'],st=t['st'],rep=t['rep'],spectrum=t['spectrum'])
            co[q][t['method']]=t
        tabs+=rows(h/'choices.csv')
        if (h/'jitter.csv').exists():
            assert all(sha(h/'stability'/a)==b for a,b in read(h/'stability.json').items())
            for t in rows(h/'jitter.csv'):
                r=co[t['id'],t['rep'],t['spectrum']][t['method']]
                sen.append(dict(id=t['id'],rep=t['rep'],spectrum=t['spectrum'],method=t['method'],
                  **{c:float(t[c])-float(r[c]) for c in ('shape_f1','f1','hits','extras','weak_hit','frf','nmse')}))
    assert len(sen)==1024 and len(tabs)==len(co)==3072
    tab(d/'jitter.csv',sen)
    tab(d/'decisions.csv',tabs);tab(d/'risk.csv',choices(tabs))
    paired=[]
    for (i,b,n),v in co.items():
        if n not in ('D','L'):continue
        a=co[i,b,'W']
        paired.append(dict(v,**{'w'+k:a[k] for k in ('raw','U','S','Wiener')}))
    z=[]
    for ref,targets in [('U',['BS','S','CE4','raw','WB']),('Wiener',['S','BS','Wjoint']),
                        ('Wjoint',['S','BS']),('wU',['S','U','BS','wraw','wWiener','wS']),
                        ('raw',['U','S','BS','CE4','Wiener','Wjoint'])]:
        u,_=compare.paired('pooled',paired,[ref,*targets],ref,274151,B=10000)
        z.extend(r for r in u if r['method']!=ref)
    # Align white and colored modalities within each parent and design exposure.
    u,_=compare.paired('pooled',paired,['raw','wraw','BS','U','wU','S','wS'],None,274151,B=10000,
        alt={'net_BS':{'BS':1,'raw':-1,'wU':-1,'wraw':1},'net_U':{'U':1,'raw':-1,'wU':-1,'wraw':1},
             'net_S':{'S':1,'raw':-1,'wS':-1,'wraw':1}})
    z.extend(r for r in u if r['method'].startswith('net_'))
    tab(d/'contrasts.csv',z)
    # Results for typical signals, perturbed numeral sensitivity and exact operating units.
    stab=[]
    for arm in ('BS','S'):
        v=[r for r in sen if r['method']==arm]
        t={'method':arm,'n':len(v)}
        for k in ('shape_f1','f1','extras','weak_hit','frf'):
            a=np.array([p[k] for p in v])
            t.update({k+'_change':a.mean(),k+'_rate':float(np.mean(a!=0)),k+'_max':abs(a).max()})
        stab.append(t)
    tab(d/'stability.csv',stab)
    write_ok(d,**result,prior_files=len(hist),unique=True,cpus=dict(verify_counts))
if __name__=='__main__':sim_out(sys.argv[1])
