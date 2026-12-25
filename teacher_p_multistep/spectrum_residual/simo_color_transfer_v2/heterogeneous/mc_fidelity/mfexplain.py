"""Post-decision descriptive audit from sealed scores only. No signal generation or model access."""
import hashlib,json,os
from pathlib import Path
import numpy as np
import pandas as pd
A=Path(__file__).resolve().parent
T=A/'artifacts'
OUT=T/'mfexplain'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write(n,r):
    t=pd.DataFrame(r)
    assert len(t) and not np.isinf(t.select_dtypes(include='number').to_numpy()).any().any()
    t.to_csv(OUT/(n+'.csv'),index=False,float_format='%.11g')
def main():
    ids=['Q'+str(i) for i in range(6)]+['T','F']
    key=['panel','cluster','uid','db','spectrum','batch','holdout']
    all_scores=[];weak=[];manifest=json.loads((T/'mfstats/OK.json').read_text())
    for part in ids:
        root=T/part
        assert sha(root/'OK.json')==manifest['inputs'][part]
        audit=json.loads((root/'OK.json').read_text())
        for k in range(4):
            path=root/f'scores{k}.csv.gz'
            assert sha(path)==audit['files'][path.name]
            r=pd.read_csv(path)
            all_scores.append(r[(r.db==5)&r.spectrum.ne('W')])
            if part.startswith('Q'):
                path=root/f'modes{k}.csv.gz'
                assert sha(path)==audit['files'][path.name]
                r=pd.read_csv(path)
                weak.append(r[r.db.eq(5)&r.spectrum.ne('W')&r.weak.eq(1)])
    x=pd.concat(all_scores,ignore_index=True);v=pd.concat(weak,ignore_index=True)
    assert not x.duplicated(key+['method']).any()
    rng=np.random.default_rng(294021)
    W=rng.multinomial(12,[1/12]*12,size=4000)
    def contrast(z,cols,group,store):
        for (comp,panel),r in z.groupby(['comparison','panel']):
            force=r.groupby('cluster')[cols].mean()
            for c in cols:
                a=force[c].to_numpy()
                unit=dict(comparison=comp,panel=panel,group=group,metric=c,value=a.mean(),units=len(a))
                if panel=='Q':
                    assert len(a)==12
                    unit['lo'],unit['hi']=np.quantile(W@a/12,[.025,.975])
                store.append(unit)
    # The two exact decompositions of joint-F1 in the paper-facing tables use different denominators.
    arms={m:g.set_index(key).sort_index() for m,g in x.groupby('method')}
    parts=[];cross=[]
    for a,b in [('B','A'),('B','Wjoint'),('A','Wjoint'),('A','CC'),('B','CC'),('B_W','B'),('A_W','A')]:
        for seed in '01':
            def line(m):return arms[m[0]+seed+m[1:]] if m[0] in 'AB' else arms[m]
            r,l=line(a),line(b)
            assert r.index.equals(l.index) and (r.R==l.R).all()
            u=1/(r.P+r.R);w=1/(l.P+l.R)
            h=pd.DataFrame(index=r.index)
            h['F1']=r.f1-l.f1
            h['matched_numerator']=(r.paired-l.paired)*(u+w)
            h['mac_numerator']=-(r.rejected-l.rejected)*(u+w)
            h['nominations_denominator']=(r.J+l.J)*(u-w)
            assert abs(h.F1-h.matched_numerator-h.mac_numerator-h.nominations_denominator).max()<1e-10
            for c in ['P','J','false','unmatched','rejected','forecast','cpx1','frf','wave_nmse']:h[c]=r[c]-l[c]
            h['comparison']=a+'-'+b;h['seed']=seed
            parts.append(h.reset_index())
    d=pd.concat(parts)
    cols=['F1','matched_numerator','mac_numerator','nominations_denominator','P','J','false','unmatched','rejected','forecast','cpx1','frf','wave_nmse']
    for name in ('Color','Mx','X','R'):
        contrast(d if name=='Color' else d[d.spectrum.eq(name)],cols,name,cross)
    ix=[n for n in key if n!='spectrum']+['comparison','seed']
    for a,b in [('X','Mx'),('R','X')]:
        r,l=[d[d.spectrum.eq(n)].set_index(ix)[cols].sort_index() for n in (a,b)]
        assert r.index.equals(l.index)
        contrast((r-l).reset_index(),cols,a+' minus '+b,cross)
    write('paired_terms',cross)
    # Track which transitions actually make a weak target disappear, one row per true mode, spectrum and repeat.
    groups={m:g.set_index(key+['mode']).sort_index() for m,g in v.groupby('method')}
    first=groups['raw'].reset_index()
    assert not first.duplicated(key+['mode']).any()
    units=first[['uid','mode']].drop_duplicates()
    decisions=[]
    for s in '01':
        q,b=groups['A'+s],groups['B'+s]
        assert q.index.equals(b.index)
        g=q[['fd','zeta','near']].copy()
        for t,r in [('A',q),('B',b)]:
            g[t]=r.joint;g[t+'_status']=r.reason
        g['seed']=s
        decisions.append(g.reset_index())
    rows=pd.concat(decisions,ignore_index=True)
    rows['win']=rows.B.gt(rows.A);rows['loss']=rows.B.lt(rows.A)
    write('weak_transitions',rows)
    counts=rows.groupby(['seed','spectrum','A_status','B_status']).size().reset_index(name='observations')
    write('weak_causes',counts)
    v2=v.groupby(['method','spectrum']).agg(true_items=('joint','size'),hits=('joint','sum'),paired=('j','count'),
        complex1=('cpx1','mean'),gain=('gain','mean'),projection=('proj','mean')).reset_index()
    write('weak_counts',v2)
    # Explicitly preserve raw paired quantities for both seeds, no inference on a different estimator.
    l=x.groupby(['panel','uid','method','spectrum'])[['f1','false','forecast','residue','residue1','amp','cpx','cpx1']].mean()
    write('fields',l.reset_index().query("panel != 'Q'"))
    summary=dict(unique_weak=len(units),parents=units.uid.nunique(),n_modes=int(x[(x.panel=='Q')&x.method.eq('raw')&x.batch.eq('O')&x.spectrum.eq('X')].R.sum()),membership=rows.groupby(['A_status','B_status']).size().reset_index(name='count').to_dict('records'),
                 paired_rows=len(rows),A=int(rows.A.sum()),B=int(rows.B.sum()),lost=int(rows.loss.sum()),gained=int(rows.win.sum()))
    print(summary)
    (OUT/'weak.json').write_text(json.dumps(summary,indent=2)+'\n')
    logs={k.name:sha(k) for k in OUT.iterdir() if k.is_file() and k.name not in ['OK.json','console.log']}
    meta=dict(head=os.environ['GITHUB_SHA'],updates=0,teacher_forwards=0,
            stats=sha(T/'mfstats/OK.json'),code={'mfexplain.py':sha(A/'mfexplain.py')},files=logs)
    (OUT/'OK.json').write_text(json.dumps(meta,indent=2)+'\n')
if __name__=='__main__':main()
