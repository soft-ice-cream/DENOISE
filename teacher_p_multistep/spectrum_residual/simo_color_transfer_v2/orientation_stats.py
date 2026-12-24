"""Paired development-stage sign energy analysis."""
from aggregate import *
def run(tag):
    d=data/tag
    m=assemble(d,'G',8,5000,extra_sources=['orientation_stats.py'])
    assert m['parents']==192
    out=defaultdict(lambda:defaultdict(list));highest=0
    for k in m['sources']:
        h=data/k
        assert verify(h)['prior']==sha(data/('V'+k[1:])/'OK.json')
        for r in rows(h/'symmetry.csv'):
            spec='W' if r['spectrum']=='W' else 'DL'
            out[spec,r['method'],r['metric']][int(r['tier']),r['id']].append(r)
            highest=max(highest,float(r['closure']))
    rng=np.random.default_rng(274182)
    W=np.hstack([rng.multinomial(48,np.ones(48)/48,size=5000) for i in range(4)]).astype(float)/192
    brief=[]
    for (sp,a,k),panel in out.items():
        assert len(panel)==192 and all(len(rows)==(2 if sp=='W' else 4) for rows in panel.values())
        ys=dict(spectrum=sp,method=a,metric=k,n=192)
        for col in ['paired','odd','even','change','rotation']:
            v=np.array([np.mean([float(y[col]) for y in panel[r]]) for r in sorted(panel)])
            ys[col]=np.mean(v);ys[col+'_lo'],ys[col+'_hi']=np.quantile(W@v,[.025,.975])
        brief.append(ys)
    tab(d/'sign.csv',brief)
    cand={r['method']:r for r in rows(d/'focus.csv') if r['group']=='pooled'}
    good=[arm for arm in ('OB','GB') if all(float(cand[arm][k])>=0 for k in ['shape_f1_delta','weak_delta']) and
          float(cand[arm]['frf_delta'])<=0 and float(cand[arm]['extras_delta'])<=.01]
    save(d/'decision.json',dict(qualified=good,picked=good[0] if good else None,design=sha(home/'ORIENTATION.md'),identity_error=highest))
    write_ok(d,**m)
if __name__=='__main__':run(sys.argv[1])