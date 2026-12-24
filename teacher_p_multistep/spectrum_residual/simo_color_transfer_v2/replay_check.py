"""Check old vs present implementation in one runner before making comparisons."""
from rho_estimator import *
import sim,measured,sys
def run(tag):
    net,bs=models()
    rec=[]
    for q in ('sim','MANDI'):
        noise=train.shapes()[0]
        if q=='sim':
            x,ps,ix=sim.new_panel(0,6,274101)
            ids=[np.arange(i,j) for i,j in zip(ix,ix[1:])];M=[simweight()]*len(ids)
            y,s,ex=sim.views(ps,ix,x,274111,0,noise)
            prev=data/'V00';force=None;scale=None;names=['U','BS','WB']
            ref={r['method']:r['hash'] for r in rows(prev/'digests.csv') if r['spectrum']=='W' and r['db']=='0'}
        else:
            x,force,g=measured.get_data(q);pan=measured.lab.prepare(q,x,g)
            ids=[v[3] for v in pan];M=[metric(v[2],v[4]) for v in pan]
            e=np.random.default_rng([274121,0]).standard_normal(x.shape)
            y,s,ex=measured.noisy(x,pan,0,noise,'band',e)
            prev=data/'devlab';scale=.03;names=['TU','TBS','TWB']
            ref={r['method']:r['wave'] for r in rows(prev/'digests.csv') if r['spectrum']=='W' and r['db']=='0' and r['design']=='band' and r['rep']=='0'}
        assert sha_bytes(y)==ref['raw']
        a,bill=predict(net,bs,y,s,noise,ids,force,scale)
        z,t,cost=estimate(net,bs,y,s,noise,ids,M,[274191],force,scale,count=2)
        c,bill2=predict(net,bs,y,s,noise,ids,force,scale,keep=names)
        for i,m in zip(names,('U','BS','WB')):
            r=dict(case=q,method=m,prev=ref[i],new=sha_bytes(a[i]),pilot=sha_bytes(z[m]),again=sha_bytes(c[i]),
                  diff=float(abs(a[i]-z[m]).max()),rms=float(np.sqrt(np.mean((a[i]-z[m])**2))),norm=float(np.linalg.norm(a[i])),
                  same=float(abs(a[i]-c[i]).max()))
            print(r,flush=True);rec.append(r)
    tab(data/tag/'diff.csv',rec)
    write_ok(data/tag,program=sha(Path(__file__)),physics=sha(home/'adapter.py'),risk=sha(home/'rho_estimator.py'),
           cpu=torch.backends.cpu.get_cpu_capability(),torch=torch.__version__,numpy=np.__version__,updates=0)
if __name__=='__main__':run(sys.argv[1])
