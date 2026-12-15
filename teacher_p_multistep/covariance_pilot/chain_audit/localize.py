"""Frequency accounting for mean relative FRF L2 and exploratory sensitivity tests."""
from replay import *
from core import table
def run(path):
    assert sha(path)==hashes[path.name]
    w=dict(np.load(path));fr=dict(np.load(out/'FRF'/path.name))
    trace=read(root/'local'/path.with_suffix('.json').name)
    energy=[];checks=[];extra=[]
    for i,m in enumerate(trace):
        key={k:m[k] for k in ['pid','spec','rep']}
        parent=parents[m['pid']];truth=parent['conditions']['nominal']
        info=info_for(parent['impulse']);mask=info['mask']
        h0,h1,h2=[rd.conform(w[a][i],info) for a in ['clean','P4','C']]
        ss=np.linalg.norm(h0)**2
        e1=abs(h1-h0)**2/ss;e2=abs(h2-h0)**2/ss
        den=np.sqrt(e1.sum())+np.sqrt(e2.sum())
        benefit=(e1-e2)/den
        dist=np.min(abs(freq[:,None]-np.array(truth['fd_hz'])[None]),axis=1)
        assert abs(benefit.sum()-(np.sqrt(e1.sum())-np.sqrt(e2.sum())))<1.e-12
        for lo,hi in [(10,20),(20,100),(100,160),(160,221)]:
            band=mask&(freq>=lo)&(freq<hi)
            energy.append(dict(**key,band=lo,contribution=benefit[band].sum(),background=benefit[band&(dist>3)].sum(),
                near=benefit[band&(dist<=3)].sum(),p4_sq=e1[band].sum(),c_sq=e2[band].sum()))
        for j,arm in [(0,'P4'),(7,'C')]:
            orig=m['hybrid'][j]
            for a in set(orig['use'])-set(dict(orig['linked']).values()):
                pole=orig['poles'][a];d=min(abs(pole['fd']-np.array(truth['fd_hz'])))
                extra.append(dict(**key,arm=arm,fd=pole['fd'],distance=d,orders=pole['orders'],strength=pole['fitted_energy_norm_ratio'],score=pole['score']))
        low=(freq<20).astype(float)
        smooth=.5+.5*np.cos(np.pi*np.clip((freq-19)/2,0,1))
        def sample(weight):return (1-weight)*h1+weight*h2
        for label,z,ref in [('P4export',fr['P4'][i],0),('Cexport',fr['C'][i],7),
                ('low',sample(low),0),('rest',sample(1-low),7),('low_taper',sample(smooth),0),('rest_taper',sample(1-smooth),7)]:
            b=m['hybrid'][ref]
            if label.endswith('export') or not np.array_equal(h1,h2):
                fit1=fit(z,info,truth)
            else:fit1=b
            checks.append(dict(**key,arm=label,f1=fit1['f1'],hits=fit1['hits'],extras=fit1['extras'],weak=fit1['weak'],strong=fit1['strong'],
                f1_diff=fit1['f1']-b['f1'],changed=int(set(dict(fit1['linked']))!=set(dict(b['linked']))),
                extra_diff=fit1['extras']-b['extras']))
    return energy,checks,extra
if __name__=='__main__':
    files=sorted((out/'waves').glob('0[12]_*-PSD_10_*.npz'))
    with ProcessPoolExecutor(max_workers=6) as pool:vals=list(pool.map(run,files))
    for group,name in zip(zip(*vals),['FRF_BUDGET','LOW_BAND_AND_PRECISION','EXTRAS']):
        table(root/(name+'.csv'),sum(group,[]))
