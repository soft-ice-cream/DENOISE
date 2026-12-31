"""Only B2 by row, and the frozen Wiener baseline for T. Truth is not accepted."""
from qtf_access import *
import channel as ch
import torch
from collections import Counter
import diag25k_ckpt as ck

b=ch.old.backend
eb=ch.old.eb_core
single=ch.old.single
NET=None
K3='3k-EBP.s0'


class Frozen:
    def __init__(self):
        thread_setup()
        self.models=[ch.old.frozen.load(i) for i in range(2)]
        self.short=None
        self.cost=Counter()
        for model in self.models:
            self.locked(model)

    def three(self):
        if self.short is None:
            ck.identity(ck.SHORT)
            m=ch.arm.AblationNet('B2-TimeOnly')
            m.load_state_dict(torch.load(ck.SNAPSHOTS[ck.SHORT],map_location='cpu',weights_only=True),strict=True)
            self.short=m.eval().requires_grad_(False)
            self.locked(self.short)
        return self.short

    @staticmethod
    def locked(m):
        need(not m.training and all(not p.requires_grad and p.device.type=='cpu' and
             p.dtype==torch.float32 and torch.isfinite(p).all() for p in m.parameters()) and
             sum(p.numel() for p in m.parameters())==162628,'model state')

    @torch.inference_mode()
    def q(self,y,s):
        """One shared network output when the two PSDs are exactly identical."""
        y,s=ch.validate(y,s)
        out={m:y.copy() for m in B4}
        g=eb.gamma_calib(y,s)
        use=s.max(axis=1)>0
        for k,model in enumerate(self.models):
            suffix=f'.s{k}'
            a,e=out['B00'+suffix],out['B10'+suffix]
            if use.any():
                a[use]=eb.forward(model,y[use],s[use])
                out['B01'+suffix][use]=single.protect(y[use],s[use],a[use])
                self.cost.update(dict(B2_rows=int(use.sum()),protected_rows=int(use.sum())))
            one=g==1
            e[one]=a[one]
            out['B11'+suffix][one]=out['B01'+suffix][one]
            partial=(g>0)&(g<1)
            if partial.any():
                se=g[partial,None]*s[partial]
                e[partial]=eb.forward(model,y[partial],se)
                out['B11'+suffix][partial]=single.protect(y[partial],se,e[partial])
                self.cost.update(dict(B2_rows=int(partial.sum()),protected_rows=int(partial.sum())))
            self.cost.update(dict(unit_gamma_reused=int(one.sum()),zero_gamma_bypass=int((g==0).sum())))
        self.cost.update(dict(input_rows=len(y),eb_calibrations=len(y)))
        out['raw']=y.copy()
        return out,g,None

    @torch.inference_mode()
    def t(self,y,s):
        y,s=ch.validate(y,s)
        out={'Raw':y.copy(),'Wsingle':y.copy()}
        use=s.max(axis=1)>0
        if use.any():
            out['Wsingle'][use]=ch._wiener(y[use],s[use])
        for key,m in [('B11.s0',self.models[0]),(K3,self.three())]:
            out[key],u=eb.apply(m,y,s)
            if key=='B11.s0':
                g=u
            else:
                need(np.array_equal(u,g),'checkpoint gamma')
            self.cost.update(dict(eb_calibrations=len(y),protected_rows=int((g>0).sum()),
                              zero_gamma_bypass=int((g==0).sum())))
            self.cost['B2_rows' if key=='B11.s0' else 'B2_3k_rows']+=int((g>0).sum())
        self.cost.update(dict(input_rows=len(y),Wsingle_rows=int(use.sum())))
        return out,g,None

    @torch.inference_mode()
    def f(self,y,s):
        y,s=ch.validate(y,s)
        out={}
        for j,key in enumerate(BOTH):
            out[key],u=eb.apply(self.models[j],y,s)
            if j==0:
                g=u
            else:
                need(np.array_equal(g,u),'seed gamma')
            self.cost.update(dict(eb_calibrations=len(y),protected_rows=int((g>0).sum()),
                                   zero_gamma_bypass=int((g==0).sum()),B2_rows=int((g>0).sum())))
        self.cost.update(dict(input_rows=len(y)))
        # Record the frozen entry operation alone, using the effective spectrum, no new forward.
        gain=np.ones_like(s)
        for j in np.flatnonzero(g>0):
            v=torch.as_tensor(y[j:j+1],dtype=torch.float32)
            k=torch.as_tensor(g[j]*s[j:j+1],dtype=torch.float32)
            scale=ch.arm.scale(k)
            yf,noise=ch.arm.spectrum(v/scale),k/scale.square()
            avg=ch.arm.F.avg_pool1d(yf.abs().square()[:,None],5,stride=1,padding=2)[:,0]
            gain[j]=((avg-noise).clamp_min(0)/(avg+1e-8)).clamp_min(.05)[0].double().numpy()
        return out,g,gain


def models():
    global NET
    if NET is None:
        NET=Frozen()
    return NET


def probe():
    model=models()
    rng=np.random.default_rng(298021)
    y=rng.normal(size=(4,2048))
    y[-1]=0
    y[-1,3]=1.
    s=np.exp(rng.normal(size=(4,1025)))
    s[1]*=4.0
    s[2]=0
    rows=[]
    for label,fn in [('Q',model.q),('T',model.t),('F',model.f)]:
        a,g,_=fn(y,s)
        order=np.array([3,0,1,2])
        rev,gr,_=fn(y[order],s[order])
        alter=y.copy()
        alter[1:]*=-2
        changed,_,_=fn(alter,s)
        one,_,_=fn(y[:1],s[:1])
        neg,_,_=fn(-y,s)
        scale,_,_=fn(-3.7*y,3.7**2*s)
        need(np.array_equal(gr[np.argsort(order)],g) and g[2]==g[3]==0,'EB invariants')
        for k,x in a.items():
            need(x.tobytes()==rev[k][np.argsort(order)].tobytes() and
                 x[:1].tobytes()==changed[k][:1].tobytes()==one[k].tobytes(),
                 'independence',label,k)
            need(np.array_equal(x,-neg[k]) and x[2].tobytes()==y[2].tobytes(),
                 'odd or zero',label,k)
            if k.startswith(('B1','3k')):
                need(x[3].tobytes()==y[3].tobytes(),'zero-gamma identity',label,k)
            dev=np.linalg.norm(scale[k]/(-3.7)-x)/np.linalg.norm(x)
            need(dev<1e-5,'scale',label,k,dev)
            rows.append(dict(name=k,adapter=label,output=sha_array(x),gamma=sha_array(g),
                             scale=float(dev),odd=0,isolation=0,permutation=0,zero=0))
        if label=='Q':
            for j in (0,1):
                v,u=eb.apply(model.models[j],y,s)
                model.cost.update(dict(proof_reference_rows=int((u>0).sum())))
                need(np.array_equal(u,g) and v.tobytes()==a[BOTH[j]].tobytes(),
                     'shared versus direct Mode A',j)
    return dict(checks=rows,threads=torch.get_num_threads(),gamma=g.tolist(),preflight_net=dict(model.cost))
