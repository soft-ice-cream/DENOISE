"""Read-only stage probes on the exact marginal_noise.adapt graph."""
from features_xh import *
from numpy.linalg import norm
from collections import defaultdict
import inspect,torch
import marginal_noise as mn
from frozen_audit_v1 import experiment as ex
from paired import bins,hz

class Tap:
    def __init__(self,net,heads,monitor=True):
        self.net=net
        self.heads=heads
        self.count=0
        self.traces=[]
        self.monitor=monitor
        self.err=defaultdict(float)
    def predict(self,y,s):
        a,b,c=self.net.predict_stages(y,s).values()
        self.traces.append(dict(C=a,I=b,U=c,Z=y))
        return c
    @torch.inference_mode()
    def observe(self,y,p,s,d):
        if not self.monitor:return self.heads(y,p,s,d)
        q=[]
        def append(module,args,result):q.append(result)
        nets=inspect.getclosurevars(inspect.unwrap(self.heads)).nonlocals['models']
        handles=[m.net.register_forward_hook(append) for m in nets]
        try:m=self.heads(y,p,s,d)
        finally:
            for h in handles:h.remove()
        assert len(q)==3
        Y,P,S,G=[torch.tensor(w,dtype=torch.float32) for w in (y,p,s[:,None],ex.gate(d)[:,None])]
        E=torch.fft.rfft(Y/S,norm='ortho')-torch.fft.rfft(P/S,norm='ortho')
        def avg(coefs):
            return np.mean([(S*G*torch.fft.irfft(u,n=2048,norm='ortho')).numpy().astype(float) for u in coefs],axis=0)
        g=avg([z[:,0]*E for z in q])
        a=avg([torch.complex(z[:,1],z[:,2]) for z in q])
        self.traces[-1].update(Q=g,A=a,M=m.astype('f4'))
        return m
    def apply(self,jobs):
        self.traces=[]
        val,n=mn.adapt(self,self.observe,jobs,.03)
        self.count+=n
        a,b=self.traces
        assert len(a['U'])==n//2 and np.array_equal(a['Z'],-b['Z'])
        result=[];j=0
        for (y,K),v in zip(jobs,val,strict=True):
            views=mn.views(K);c=len(y)
            i=slice(j,j+4*c);j+=4*c
            pos={key:h[i].astype(float) for key,h in a.items()}
            odd={key:(e-b[key][i])*.5 for key,e in pos.items()}
            def roll(r):return np.mean([L@u for u,(_,L,_) in zip(r.reshape(4,c,2048),views,strict=True)],axis=0)/.03
            def diff(key,t,u,base=None):
                err=norm(t-u)/max(1.e-20,norm(u if base is None else base))
                self.err[key]=max(self.err[key],err)
                return err
            assert diff('synthesis',roll(odd['Z']),y)<2e-12
            assert diff('MU',roll(odd['U']),v['MU'])<1e-12
            if self.monitor:
                assert diff('M',roll(odd['M']),v['M'])<1.e-12
                v.update(Q=roll(odd['Q']),A=roll(odd['A']))
                assert diff('q_add',v['Q']+v['A'],v['M']-v['MU'],v['MU'])<2.e-6
            if np.array_equal(views[0][2],np.ones((c,1025))) and np.array_equal(v['MU'],v['M']):
                sd=views[0][1][0,0]
                assert np.allclose(views[0][0]*sd,np.eye(c),atol=2e-13)
                assert diff('white',pos['Z'][:c],y*(.03/sd))<2e-12
                for t in 'CIU':
                    v[t]=pos[t][:c]*(sd/.03)
                    v['O'+t]=odd[t][:c]*(sd/.03)
                    v['G'+t]=roll(pos[t])
                    if t!='U':v['M'+t]=roll(odd[t])
            result.append((v,views,odd))
        assert j==n//2
        self.traces=[]
        return result

def phase_curve(x,views,odd,flags,tags,ss):
    # Auxiliary signed and unsigned energies on independent projections (not independent samples).
    tx=np.vstack([T@x for T,L,d in views])
    ps=np.vstack([d for T,L,d in views])[:,bins]
    def fft(x):return np.fft.rfft(x,norm='ortho')[:,bins]
    z=fft(tx)
    S=abs(z)**2/ps
    s=np.digitize(S,[.1,1,10])
    b=np.digitize(ps,[.5,2])
    flag=np.broadcast_to(flags,S.shape).astype(int)
    grp=(flag*3+b)*4+s
    u,m,y,g,a=[fft(odd[k]/.03) for k in ['U','M','Z','Q','A']]
    prod=m*u.conj()
    entries=dict(n=np.ones_like(ps),noise=ps,sig=abs(z)**2,raw=abs(y)**2,mu=abs(u)**2,m=abs(m)**2,
         real=prod.real,imag=prod.imag,cross=abs(prod),dphi=abs(np.angle(prod,deg=True))*abs(prod),
         err_u=abs(u-z)**2,err_m=abs(m-z)**2,
         qreal=(g*u.conj()).real,areal=(a*u.conj()).real,qpow=abs(g)**2,apow=abs(a)**2,
         delta=abs(m-u)**2,raw_coh=(z.conj()*y).real,mu_coh=(z.conj()*u).real,m_coh=(z.conj()*m).real)
    c=len(x)
    for k,ix in [('identity',slice(0,c)),('rotated',slice(c,None))]:
        for tier,q,n in [('stratum',grp[ix],24),('frequency',flag[ix]*len(hz)+np.arange(len(hz)),2*len(hz))]:
            index=(*tags,k,tier)
            if index not in ss:ss[index]={name:np.zeros(n) for name in entries}
            for name,arr in entries.items():
                ss[index][name]+=np.bincount(q.ravel(),arr[ix].ravel(),minlength=n)
def format_curves(ss):
    rows=[]
    for (db,spectrum,view,tier),v in ss.items():
        for i in np.flatnonzero(v['n']):
            r=dict(db=db,spectrum=spectrum,view=view,tier=tier)
            if tier=='frequency':r.update(weak=i//len(hz),frequency=hz[i%len(hz)])
            else:r.update(weak=i//12,power_group=(i//4)%3,snr_group=i%4)
            rows.append(dict(r,**{key:val[i] for key,val in v.items()}))
    return rows
