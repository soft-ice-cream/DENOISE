"""Post-hoc repeated-noise diagnostic. No estimation, decisions or model inference."""
import json
import numpy as np
import pandas as pd
from evidence_checks import root,arc,sha,read,tab,close,check_archive,deltas,paired
from full_reference import gfrf,ip,square

dest=root/'artifacts/pirepeat'
pred=root/'artifacts/pifixed'
methods=['MC','CC','Wjoint','M','raw']
key=['panel','uid','db','spectrum','holdout','mode']
def unpack():
    tabs=[];arr=[]
    for block in ('SL','SR','T','F'):
        h=arc/'crscores'/block
        for j in range(4):
            t=tab(h/f'references{j}.csv.gz')
            assert np.array_equal(t.vector_idx,np.arange(len(t)))
            tabs.append(t[key+['weak','near','batch','fd','zeta']])
            with np.load(h/f'matrices{j}.npz',allow_pickle=False) as f:
                # The real Frobenius product is invariant to reshaping each 12-entry matrix.
                data=[gfrf(f[k].reshape(len(t),12,1),t.fd.to_numpy(),t.zeta.to_numpy(),t.fd.to_numpy())
                      for k in ['ref']+['fixed_'+s for s in methods]]
                arr.append(np.stack(data,axis=1))
    frame=pd.concat(tabs,ignore_index=True)
    frame['row']=np.arange(len(frame))
    assert not frame.duplicated(key+['batch']).any()
    z=np.concatenate(arr,axis=0)
    a,b=[frame[frame.batch.eq(s)].set_index(key).sort_index() for s in ['O','V']]
    assert a.index.equals(b.index) and len(a)==6918 and len(frame)==13836
    for col in ['weak','near','fd','zeta']:
        assert a[col].equals(b[col]),col
    x,y=z[a.row],z[b.row]
    close('same target',abs(x[:,0]-y[:,0]),0,1e-13)
    ref=x[:,0];den=square(ref)
    assert np.all(den>0)
    groups=[]
    for j,method in enumerate(methods,1):
        t=a.reset_index()[key+['weak','near']].copy()
        t['method']=method
        eo=x[:,j]-ref;ev=y[:,j]-ref
        u=ip(eo,ref)/den;v=ip(ev,ref)/den
        so=eo-u[:,None,None]*ref;sv=ev-v[:,None,None]*ref
        t['proj']=1+(u+v)/2
        t['total']=(square(eo)+square(ev))/(2*den)
        t['along']=(u*u+v*v)/2
        t['orth']=(square(so)+square(sv))/(2*den)
        t['cross']=ip(eo,ev)/den
        t['spread']=square(eo-ev)/(2*den)
        t['cross_along']=u*v
        t['spread_along']=.5*(u-v)**2
        t['cross_orth']=ip(so,sv)/den
        t['spread_orth']=square(so-sv)/(2*den)
        for val,c1,c2 in [('total','along','orth'),('total','cross','spread'),
                        ('along','cross_along','spread_along'),('orth','cross_orth','spread_orth'),
                        ('cross','cross_along','cross_orth'),('spread','spread_along','spread_orth')]:
            close(val+'='+c1+'+'+c2,t[val],t[c1]+t[c2],8e-12)
        groups.append(t)
    return pd.concat(groups,ignore_index=True)
cols=['proj','total','along','orth','cross','spread','cross_along','spread_along','cross_orth','spread_orth']
def export(k,rows):
    f=pd.DataFrame(rows)
    assert not f.empty and not np.isinf(f.select_dtypes(include=[np.number])).any().any()
    f.to_csv(dest/(k+'.csv'),index=False,float_format='%.12g')
    return f
def compare(df):
    results=[];bias=[];by=[]
    for (panel,db),r in df.groupby(['panel','db']):
        for spec in ('ALL','Mx','X','R'):
            v=r if spec=='ALL' else r[r.spectrum.eq(spec)]
            sets={'all':v}
            if panel=='S':sets.update(weak=v[v.weak.eq(1)],other=v[v.weak.eq(0)],near=v[v.near.eq(1)])
            for focus,x in sets.items():
                tag=dict(panel=panel,db=db,spectrum=spec,focus=focus)
                raw=x.groupby(['method','uid','spectrum','holdout'])[cols].mean()
                ag=raw.groupby(level=['method','uid']).mean()
                snapshots={}
                for method in methods:
                    g=ag.loc[method]
                    snapshots[method]=g
                    results.append(dict(tag,method=method,units=len(g),**g.mean().to_dict()))
                    for u,row in g.iterrows():
                        by.append(dict(tag,method=method,uid=u,**row.to_dict()))
                for test,base in [('CC','MC'),('CC','Wjoint')]:
                    delta=snapshots[test]-snapshots[base]
                    assert delta.notna().all().all()
                    close('difference',delta.total,delta.cross+delta.spread,1e-11)
                    ci=paired(delta) if panel=='S' else None
                    for col in cols:
                        z=delta[col]
                        counts=dict(parents=len(z),mean=z.mean(),positive=int((z>0).sum()),negative=int((z<0).sum()))
                        b=ci.loc[col].to_dict() if panel=='S' else counts
                        bias.append(dict(tag,base=base,test=test,metric=col,**b))
    m=export('noise_pairs',results)
    export('noise_deltas',bias)
    export('noise_by_unit',by)
    old=tab(pred/'fixed_all.csv')
    old=old[old.focus.isin(['all','weak','other','near'])]
    idx=['panel','method','db','focus']
    check=['proj','total','along','orth']
    orig=old.groupby(idx)[check].mean().sort_index()
    new=m[m.spectrum.eq('ALL')].set_index(idx)[check].sort_index()
    assert orig.index.equals(new.index) and len(new)==60
    close('60 reference means',orig.to_numpy(),new.to_numpy(),2e-10)
    return m

def run():
    stat=root/'artifacts/pistats'
    fixed=read(pred/'OK.json')
    assert fixed['source']==sha(stat/'OK.json')
    assert fixed['program']==sha(root/'full_reference.py')
    assert fixed['files']['fixed_all.csv']==sha(pred/'fixed_all.csv')
    sums=read(stat/'OK.json')
    assert not sums['gate'] and sums['code']['evidence_checks.py']==sha(root/'evidence_checks.py')
    assert sums['files']['integrity.json']==sha(stat/'integrity.json')
    assert check_archive()==read(stat/'integrity.json')['scores']
    x=unpack()
    assert len(x)==6918*5 and np.isfinite(x[cols]).all().all()
    x.to_csv(dest/'noise_rows.csv.gz',index=False,float_format='%.12g',compression=dict(method='gzip',mtime=0))
    out=compare(x)
    check=dict(source=sha(pred/'OK.json'),program=sha(root/'repeat_geometry.py'),note=sha(root/'REPEAT_CHECK.md'),
        files={q.name:sha(q) for q in dest.iterdir() if q.name not in ['OK.json','console.log']},
        checks=deltas,inputs=6918,readouts=5,rows=len(x),slices=len(out),updates=0,inference=0,fits=0)
    (dest/'OK.json').write_text(json.dumps(check,indent=2,allow_nan=False)+'\n')
    print('Checked paired matrices',len(x),len(out),deltas)
if __name__=='__main__':
    run()
