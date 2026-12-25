"""Read-only matched gradient comparison on the original 16 calibration parents.
No dev/confirmation panels. No model forward through the white teacher, no optimizer step.
"""
from mfmodel import *
from mftrain import restore
import pandas as pd
def audit(out):
    cpu();torch.set_num_interop_threads(1)
    cal=read(ROOT/'mfpre/calibration.json')
    cid=read(ROOT/'mfpre/sources.json')
    inputs=[]
    for i in range(CAL_N):
        assert sha(TEMP/f'{i:03d}.npz')==cid[i]['cache_sha']
        q=read_cache(i,True);q['floor']=cal['c']
        inputs.append(q)
    rows=[]
    for pos in [0,512]:
        for j in range(2):
            for arm in (['I'] if not pos else ['A','B']):
                if pos:
                    m,k=restore(ROOT/'mftrain'/(arm+str(j))/'weights_0512.pt')
                    assert k['step']==512
                else:m=init(SEEDS[j])
                before=tr.weight_hash(m)
                m.eval()
                for i,q in enumerate(inputs):
                    a,b=losses(m,q)
                    def grad(L):
                        return torch.cat([z.ravel().double() for z in torch.autograd.grad(L,tuple(m.parameters()),retain_graph=True)]).numpy()
                    x,y=grad(a),grad(b)
                    cos=x@y/(norm(x)*norm(y))
                    data=dict(step=pos,seed=SEEDS[j],method=arm+str(j),i=i,LA=a.item(),Lm=b.item(),gA=norm(x),
                              gm=norm(y),cos=cos,ratio=cal['lam']*norm(y)/norm(x),opposes=int(cos<0))
                    rows.append(data)
                    if pos==0:
                        r=next(a for a in cal['details'] if a['seed']==SEEDS[j] and a['i']==i)
                        assert r['init']==before
                        for n in ('LA','Lm','cos','gA','gm'):
                            assert np.isclose(data[n],r[n],rtol=5e-5,atol=1e-7),(n,r[n],data[n])
                assert before==tr.weight_hash(m) and all(v.grad is None for v in m.parameters())
    v=pd.DataFrame(rows)
    v.to_csv(out/'local_gradients.csv',index=False)
    a=v.groupby('method').agg(n=('cos','size'),mean_cos=('cos','mean'),p50_cos=('cos','median'),
           opposite=('opposes','sum'),median_ratio=('ratio','median'),LA=('LA','mean'),Lm=('Lm','mean')).reset_index()
    a.to_csv(out/'local_gradient_summary.csv',index=False)
    print('endpoint training-source diagnostics',a.to_dict('records'))
