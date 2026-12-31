"""Gate 2.2 on a real, unwindowed ETH single impact."""
import numpy as np
import eth_ref_check as ref
from eth_models import Models

def check(models,seed,y,s):
    def run(u,v):
        return models.eb(seed,u,v)[0]
    base,gamma=models.eb(seed,y,s)
    perm=[3,5,1,0,2,4]
    scale=np.array([1,-3,7,5,-11,2])[:,None]
    relative={}
    for a in (-3.7,.001,1000.):
        relative[str(a)]=float(np.max(np.linalg.norm(run(y*a,s*a*a)-base*a,axis=1)/
                                    np.linalg.norm(base*a,axis=1)))
    result=dict(cross_sensor_leakage=abs(run(y*scale,s*abs(scale))[0]-base[0]).max(),
        sensor_permutation_err=abs(run(y[perm],s[perm])[np.argsort(perm)]-base).max(),
        odd_max=abs(run(-y,s)+base).max(),relative_scale=relative,
        zero_noise_max=abs(run(y,s*0)-y).max(),gamma=gamma.tolist())
    result['passed']=bool(max(relative.values())<1e-5 and all(result[k]==0 for k in
        ('cross_sensor_leakage','sensor_permutation_err','odd_max','zero_noise_max')))
    return result

if __name__=='__main__':
    models=Models()
    x,q,_,_=ref.group(1)
    seeds={str(i):check(models,i,x[0,:6,:2048],ref.ambient(q)) for i in range(2)}
    audit=dict(training=0,test=1,event=1,channels='ABCDEF',strict_single_channel=True,
        third_specimen_sealed=True,third_specimen_accessed=False,mode='A',endpoint='outZ',
        sha256={p.name:ref.sha(p) for p in [ref.OUT/'eth_models.py',ref.OUT/'eth_invariants.py',
                                          ref.RES/'ref_modal_audit.json']},
        seeds=seeds,counts=models.count,passed=all(s['passed'] for s in seeds.values()))
    ref.save(ref.RES/'invariants_eth.json',audit)
    print(audit,flush=True)
    assert audit['passed'],seeds
