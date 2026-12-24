from ema_physics import *
from ema_views import check_views,sparse_predict,wpool_loo
import time
def run(tag):
    out=dest/tag
    ctrl=[check_views(c) for c in (17,25)]
    net,heads=models();bill=0;rows0=[];checks=[]
    for i in range(4):
        g=structure(9900+i)
        for j in (0,1):
            t=simulate(g,j);tag0=t['meta']
            x=t['x'];info=t['info'];bins=t['bins']
            checks.append(t['audit'])
            start=time.time()
            waves=dict(clean=x)
            if j==0:
                for sp in ('W','R'):
                    (y,K),r=contaminate(t,0,sp)
                    vals,n=adapt(net,heads,[(y,K)],.03);bill+=n
                    if sp=='W':
                        assert np.array_equal(vals[0]['M'],vals[0]['MU'])
                    else:
                        v,n=sparse_predict(net,heads,y,K,.03);bill+=n
                        vals[0].update(v)
                    vals[0].update(raw=y,Wjoint=joint(y,K),Wpool=wpool_loo(y,K))
                    for k,w in vals[0].items():waves[k+'_'+sp]=w
            sec=time.time()-start
            for name,w in waves.items():
                H=np.fft.rfft(w)[:,bins]/info['spectrum'][bins]
                a=backend.detect(H,backend.weights(info,np.ones_like(H.real)),info)
                r,p,targets,use=rd.score_modes(t['truth'],a,info['mask'],'full',rd.HISTORICAL_CUT)
                assert r['n_eligible']==len(t['fn'])
                rows0.append(dict(tag0,name=name,**r))
            print(tag0,sec,time.time()-start,bill,flush=True)
    verify_net(net)
    tab(out/'fixtures.csv',checks);tab(out/'counts.csv',rows0)
    write_ok(out,updates=0,nfe=bill,algebra=ctrl,bs=bsh,teacher=TEACHER,
        source=code('orientation.py','heterogeneous/fixture.py','heterogeneous/ema_physics.py',
       'heterogeneous/ema_views.py','heterogeneous/marginal_noise.py','heterogeneous/ema_preflight.py'))
if __name__=='__main__':run(sys.argv[1])
