from aggregate import *
def summarize(tag):
    d=data/tag
    m=assemble(d,'T',8,5000,extra_sources=['transport_stats.py'])
    assert m['parents']==192
    c=defaultdict(list)
    for k in m['sources']:
        h=data/k
        assert verify(h)['prior']==sha(data/('V'+k[1:])/'OK.json')
        for r in rows(h/'decomposition.csv'):
            assert abs(float(r['restored'])-sum(float(r[j]) for j in ['term1','term2','cross']))<1e-9
            for s in [r['spectrum']]+(['pooled'] if r['spectrum']!='W' else []):
                c[s,r['guide']].append(r)
    a=[]
    for (k,h),q in c.items():
        a.append(dict(spectrum=k,guide=h,n=len(q),max_numerical=max(float(p['max_identity']) for p in q),
                 **{col:np.mean([float(r[col]) for r in q]) for col in q[0] if col not in ['id','guide','db','spectrum']}))
    tab(d/'identity.csv',a)
    u=[r for r in rows(d/'focus.csv') if r['group']=='pooled' and r['method'][:2] in ('J_','T_')]
    pick=[r for r in u if all(float(r[k])>=0 for k in ['shape_f1_delta','weak_delta']) and float(r['frf_delta'])<=0 and float(r['extras_delta'])<=.01]
    chosen=min(pick,key=lambda r:(r['method']!='T_B',-float(r['shape_f1'])))['method'] if pick else None
    save(d/'selection.json',dict(criterion=sha(home/'BRIDGE.md'),picked=chosen,qualified=[r['method'] for r in pick]))
    write_ok(d,**m)
if __name__=='__main__': summarize(sys.argv[1])