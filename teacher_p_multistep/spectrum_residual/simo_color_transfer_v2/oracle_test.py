"""Independent acceleration control. Analytic conditional means on a finite contrast law only."""
from rho_estimator import *
import control as ctrl
from collections import defaultdict
import sys

def calculate(net,bs,x,d,mats,ids,tag):
    sigma=np.full(len(x),ctrl.SIGMA)
    def inference(model):
        a,q,n=estimate(model,bs,x,sigma,d,ids,mats,[274163,tag])
        a['CE4']=ce(x,sigma,d,model.predict,(4,),a['U'])[0]['CE4'] if not np.all(d==1.) else a['U']
        return a,n+(3*len(x) if not np.all(d==1.) else 0)
    out,n=inference(net)
    return out,n
class ExactWhite:
    def __init__(self,m):self.post=m
    def predict(self,x,s):
        assert np.all(s==ctrl.SIGMA)
        # The sealed P1 interface and the BS head both exchange FP32 arrays.
        return self.post(x).astype("f4")
def px(X,W,ids):
    return np.stack([np.sum(X[I]*W[I])/(len(I)*N) for I in ids])
def run(tag):
    dest=data/tag
    net,bs=models()
    B,cache=ctrl.bank()
    assert len(B)==36
    probe=ctrl.check()
    rows=[];tests={};bill=0
    for db in (0,5):
        rng=np.random.default_rng([274161,db])
        # The component and the noise level are independent of the random amplitudes.
        bank=[b*10**((db-3)/20) for b in B]
        draws=3
        X=np.stack([rng.standard_normal((draws,len(b)))@b.reshape(len(b),-1) for b in bank]).reshape(-1,N)
        ids=[np.arange(i,i+3) for i in range(0,len(X),3)]
        mats=[simweight()]*len(ids)
        z=rng.standard_normal(X.shape)
        G=[b.reshape(len(b),-1) for b in bank]
        P=[b[:,j] for b in bank for j in range(3)]
        white=ExactWhite(ctrl.Mix(P,np.full(1025,ctrl.SIGMA**2)))
        for letter,d in zip('WDL',train.shapes()):
            k=ctrl.SIGMA**2*d
            y=X+ctrl.SIGMA*filt(z,np.sqrt(d))
            result=ctrl.Mix(G,k)
            real,weights,_=result.eval(y.reshape(-1,3*N));real=real.reshape(-1,N)
            solo=ctrl.Mix(P,k)(y)
            exact,_=calculate(white,bs,y,d,mats,ids,db)
            est,cost=calculate(net,bs,y,d,mats,ids,db)
            bill+=cost
            if letter=='W':assert np.max(abs(exact['U']-solo))<2.e-6
            tests[letter+str(db)]=dict(x=sha_bytes(X),y=sha_bytes(y),joint=sha_bytes(real),per_channel=sha_bytes(solo),
                           white_interface_max_abs=float(np.max(abs(white.post(y)-exact["U"]))),posterior_max=weights.max(1).mean(),posterior_sum_error=max(abs(weights.sum(1)-1)))
            for metric_name in ('time','score','frf'):
                def inner1(a,b):
                    if metric_name=='time':return px(a,b,ids)/ctrl.SIGMA**2
                    if metric_name=='score':return px(filt(a,1/k),b,ids)
                    return inner(ids,weights_fr,a,b)
                if metric_name=='frf':
                    from rho_estimator import weights as metric_weights
                    weights_fr=metric_weights(ids,np.full(len(y),ctrl.SIGMA),np.broadcast_to(d,(len(y),1025)),mats)
                for ref,m in [('joint',real),('one',solo)]:
                    for a in ('U','BS','WB','S','CE4'):
                        if ref=='one' and a in ('WB','S'):continue
                        u=exact[a]-m;v=est[a]-exact[a]
                        pred=est[a]-m
                        alg=inner1(u,u);swap=inner1(v,v);cross=2*inner1(u,v);end=inner1(pred,pred)
                        assert np.allclose(alg+swap+cross,end,atol=1e-9,rtol=1.e-10)
                        for j,entry in enumerate(zip(alg,swap,cross,end)):
                            rows.append(dict(parent=cache[j//draws]['id'],factor=cache[j//draws]['factor'],draw=j%draws,
                              design=db,spectrum=letter,ref=ref,method=a,metric=metric_name,
                              conversion=entry[0],replacement=entry[1],cross=entry[2],actual=entry[3]))
            print(db,letter,len(rows),bill,flush=True)
    tab(dest/'terms.csv',rows)
    keys=defaultdict(list)
    for r in rows:keys[tuple(r[k] for k in ('design','spectrum','ref','method','metric'))].append(r)
    summary=[]
    for key,items in keys.items():
        summary.append(dict(zip(('db','spectrum','ref','method','metric'),key),panels=len(items),
                **{k:np.mean([t[k] for t in items]) for k in ('conversion','replacement','cross','actual')}))
    tab(dest/'summary.csv',summary)
    save(dest/'verified.json',tests)
    verify_net(net)
    write_ok(dest,nfe=bill,updates=0,teacher=TEACHER,bs=bsh,seed=274161,probe=274163,
            code=code('oracle_test.py','rho_estimator.py','RISK.md','analytic.md'),reference=sha(root/'control.py'),
            clean=sha(root.parent/'p1_simo_validation_v1/artifacts/S00/OK.json'),tests=probe)
if __name__=='__main__':run(sys.argv[1])
