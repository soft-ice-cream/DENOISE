"""Secondary frequency-only comparison. Never used for the D selector or estimator."""
from summaries_xh import *
from scipy.optimize import linear_sum_assignment
# Hoda, Kuncham & Sen, Data in Brief, PMC9679664, tables 3 through 6.
# Only reported measured frequencies, in ascending order. Missing FE-only entries stay missing.
freq={'U':[5.524,6.775,20.390,23.070],'D1':[5.585,6.866,20.360,22.830],
      'D2':[5.493,6.744,19.560,22.890],'D3':[5.55,6.775,20.57,23.38]}
def associate(ref,f):
    d=abs(np.subtract.outer(ref,f))
    i,j=linear_sum_assignment(np.where(d<=.5,d,1.e6))
    return {int(a):int(b) for a,b in zip(i,j) if d[a,b]<=.5}
def reference_tables(d,out,sc):
    table=load(d,'pooled')
    ref=load(d,'modes')
    key=['state','position','batch','db','spectrum','method','holdout']
    internal={idx:g.sort_values('index') for idx,g in table.groupby(key)}
    # The unchanged holdout catalog comes from scoring rows and is not a target inventory.
    seen={};results=[];actual=[]
    for keys,row in ref[ref.stage=='base'].groupby(key):
        state,pos,batch,db,sp,meth,h=keys
        three=(state,pos,h)
        v=row.sort_values('ref').fd.to_numpy()
        if three in seen:assert np.array_equal(seen[three],v)
        else:seen[three]=v
    for (state,pos,h),q in seen.items():
        picks=associate(freq[state],q)
        for i,w in enumerate(freq[state]):
            actual.append(dict(state=state,position=pos,holdout=h,order=i,frequency=w,hit=int(i in picks),
                measured=q[picks[i]] if i in picks else None))
    frame=sc.set_index(key+['stage'])
    details=[]
    for keys,g in frame.groupby(level=key):
        params=dict(zip(key,keys));f=freq[params['state']]
        q=internal.get(keys)
        for st in stages:
            if q is not None:
                sub=q if st=='base' else q[(q.n_dir==0)|(q[st+'_support']>0)]
                v=sub.fd.to_numpy()
            else:v=np.zeros(0)
            assert len(v)==g.loc[keys+(st,),'P']
            a=associate(f,v)
            for i,w in enumerate(f):
                hit=i in a
                details.append(dict(params,stage=st,order=i,frequency=w,pred=v[a[i]] if hit else None,
                      hit=int(hit),df=abs(v[a[i]]-w) if hit else None,extra_window=max(0,int(np.sum(abs(v-w)<=.5))-int(hit))))
    assert len(details)==len(sc)*4
    ds=pd.DataFrame(details)
    Q=groups(ds)
    labels=['band','level','method','stage']
    for extra,name in [([],'published'),(['state','order'],'published_by_state')]:
        g=Q.groupby(labels+extra)
        z=g[['hit','df','extra_window']].mean()
        z['available']=g.size();z['matched']=g.hit.sum()
        csvout(out,name,z.reset_index())
    csvout(out,'published_native',actual)
    table_file=out/'published_pairs.csv.gz'
    ds.to_csv(table_file,index=False,float_format='%.11g')
