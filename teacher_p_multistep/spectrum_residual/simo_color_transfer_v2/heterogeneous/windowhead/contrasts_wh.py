"""Supplementary within-parent and within-pole contrasts (no selection)."""
from statistics_wh import *
def exposure_table(t):
    z=t[(t.db==5)&(t.spectrum=='W')].copy()
    g=z.groupby(['dataset','domain','tail'])
    vals=['fraction','full','tail10','t10','t25','nominal','actual','actual_full']
    a=g[vals].median()
    for q in [.10,.90]:
        for k in vals:a[k+'_'+str(q)]=g[k].quantile(q)
    return a.reset_index()
def boundary_changes(x):
    # Interaction with tail target relative to shortest tail, not an absolute endpoint comparison.
    rows=[]
    b=x[x.dataset=='boundary']
    for db,t in b.groupby('db'):
        for key in ['f1','freq_f1','J','P','forecast','direct']:
            y=t.pivot(index='uid',columns=['domain','method','tail'],values=key)
            for arm in ('F','FB','P','PB','PE','FB-PB','FB-PE','F-P'):
                def g(e):
                    terms=arm.split('-')
                    return sum((-1)**j*(y[v,'MI',e]-y[v,'MC',e]) for j,v in enumerate(terms))
                for tail in (10,50,100,300):
                    rows.append(diff(g(tail)-g(1),dict(dataset='boundary',db=db,domain=arm,metric=key,tail=tail)))
    return rows
def switches(s):
    k=rootkeys+['batch','uid','holdout','case']
    vals=['P','J','R','freq_f1','f1','forecast','direct','direct_frf','modal_frf','fixed_abs','weak_miss','fixed_repeat_abs']
    p=s[s.dataset!='boundary'].set_index(k+['method'])[vals].unstack()
    out=[]
    for ref,src in [('M','M_W'),('M','M_raw'),('M','G50'),('M','G100'),('MI','MC'),('Wjoint','M_W')]:
        d=p.xs(src,axis=1,level=1)-p.xs(ref,axis=1,level=1)
        if ref=='M' and src in ('M_W','M_raw'):
            assert np.max(abs(d.freq_f1))<1e-10 and d.P.eq(0).all()
        v=expand(d.reset_index())
        for key,z in v[v.spectrum.isin(['W','color'])].groupby(rootkeys):
            u=z.groupby('uid')[vals].mean()
            out.append(dict(zip(rootkeys,key),method=src,reference=ref,n=len(u),
                higher_f1=(u.f1>1.e-9).sum(),lower_f1=(u.f1< -1.e-9).sum(),
                lower_pred=(u.forecast< -1.e-9).sum(),raised_pred=(u.forecast>1.e-9).sum(),
                both=((u.f1>1.e-9)&(u.forecast< -1.e-9)).sum(),
                wins=z.J.clip(lower=0).sum(),loss=-z.J.clip(upper=0).sum(),
                **u.mean().to_dict()))
    return out
def by_state(x):
    u=x[x.dataset=='frame'].copy()
    u['state']=u.case.str.split('_').str[0]
    return pd.concat([report(d).assign(state=s) for s,d in u.groupby('state')])
def check_free(t):
    q=t[(t.dataset.isin(['new','replay']))&(t.method.isin(['M','M_W','M_raw']))]
    m=expand(q)
    cases=['uid','mode','db','spectrum','case']
    sub=q.pivot(index=cases,columns='method',values='matched')
    assert sub.M.equals(sub.M_W) and sub.M.equals(sub.M_raw)
    out=[]
    for key,w in m.groupby(['dataset','method','db','spectrum']):
        u=w[w.matched==1]
        rec=dict(zip(['dataset','method','db','spectrum'],key))
        rec.update(ids=len(w),linked=len(u),nmode=len(w[['uid','mode']].drop_duplicates()),links=len(u[['uid','mode']].drop_duplicates()),
            joint=w.joint.sum(),hit_count=w.matched.sum(),free_bias=u.free_bias.mean(),free_abs=u.free_abs.mean(),
            fixed_bias=u.fixed_bias.mean(),fixed_abs=u.fixed_abs.mean(),missed1=w.missed1.mean(),
            free_mac=u.free_mac.mean(),fixed_mac=u.fixed_mac.mean())
        out.append(rec)
    return out
def run(part):
    d=D/part
    s=pull('scores');u=units(s)
    csvout(d,'spectrum_effect',switches(s))
    csvout(d,'boundaries',boundary_changes(u))
    csvout(d,'frame_states',by_state(u))
    csvout(d,'weak_links',check_free(pull('modes')))
    csvout(d,'profile',exposure_table(pull('inputs')))
    finish(d,nfe=0,input=sha(D/'whcollect/OK.json'))
if __name__=='__main__':run(sys.argv[1])
