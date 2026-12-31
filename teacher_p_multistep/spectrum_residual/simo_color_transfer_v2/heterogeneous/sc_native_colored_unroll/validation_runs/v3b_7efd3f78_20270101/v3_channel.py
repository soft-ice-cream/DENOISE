"""Only signed arms, on one unwindowed scalar record at a time."""
from boundary import AB, BOTH, VARIANTS, require
from collections import Counter
import numpy as np
import torch
import channel as ch

old=ch.old
single=old.single
eb=old.eb_core


class Restricted(old.Models):
    """Use the frozen ETH loaders and Mode A EB path. Never run the all-arm adapter."""
    def __init__(self):
        torch.set_num_threads(1)
        self.audit=old.lock()
        self.count=Counter()
        self.b=[old.frozen.load(i) for i in (0,1)]
        self.c=old.Control().eval().requires_grad_(False)
        path=old.ref.H/'mc_guard/artifacts/mgtrain/Tune0/weights_0512.pt'
        ck=torch.load(path,map_location='cpu',weights_only=True)
        require(ck['teacher']==old.backend.q.ps.teacher and ck['step']==512
                and ck['seed']==old.backend.q.SEEDS[0],'SC-Tune identity')
        self.head=old.Calibrated()
        self.head.load_state_dict(ck['state'],strict=True)
        require(old.backend.q.tr.weight_hash(self.head)==ck['model_hash'],'SC-Tune hash')
        self.head.eval().requires_grad_(False)
        require(all(sum(p.numel() for p in net.parameters())==162628 for net in self.b),
                'B2-TimeOnly identity')
        require(all(not net.training and not any(p.requires_grad for p in net.parameters())
                    for net in (*self.b,self.c,self.head)),'unfrozen networks')

    def outputs(self,*args,**kwargs):
        raise RuntimeError('The historical multi-arm panel is not allowed')

    def tune0(self,y,s):
        # Frozen eth_models.Models.outputs, restricted to its SC-Tune-s0 head.
        scale=np.sqrt((2*s.sum(1)-s[:,0]-s[:,-1])/2048)
        d=s/scale[:,None]**2
        d[np.max(abs(d-1),axis=1)<1e-12]=1.
        z=.03*y/scale[:,None]
        def head(u):
            c=single.odd_teacher(self.c,u)
            args=[torch.from_numpy(x) for x in single.mm.input_args(u,c,d)]
            return single.mm.launch(self.head,args).numpy()
        plus,minus=head(z),head(-z)
        self.count.update(dict(C_rows=2,Tune0_rows=2,protect_Tune_rows=1))
        return single.protect(y,s,.5*(plus.astype(float)-minus)*scale[:,None]/.03)

    @torch.inference_mode()
    def panel(self,y,s,variant):
        """No test, channel index, force, event, reference or tail stratum input."""
        require(variant in VARIANTS,'input family')
        y,s=ch.validate(y,s)
        methods=VARIANTS[variant]
        out={a:y.copy() for a in methods}
        g=np.zeros(len(y))
        self.count['inputs']+=len(y)
        for r in range(len(y)):
            u=np.ascontiguousarray(y[r:r+1],dtype=np.float64)
            v=np.ascontiguousarray(s[r:r+1],dtype=np.float64)
            if not v.max()>0:
                self.count['zero_psd']+=1
                continue
            require(v.min()>0,('not a Welch power spectrum',r))
            gamma=eb.gamma_calib(u,v).item()
            require(0<=gamma<=1 and np.isfinite(gamma),'gamma')
            g[r]=gamma
            self.count['gamma_zero_inputs' if gamma==0 else 'gamma_one_inputs'
                       if gamma==1 else 'gamma_partial_inputs']+=1
            for m in methods:
                self.count['logical_'+m]+=1
                if m in BOTH:
                    val,q=self.eb(int(m[-1]),u,v)
                    require(q.item()==gamma,('gamma consistency',r,m))
                elif m=='B01.s0':
                    val=single.protect(u,v,eb.forward(self.b[0],u,v))
                    self.count['B01_rows']+=1
                elif m=='Wsingle':
                    val=ch._wiener(u,v)
                    self.count['Wsingle_rows']+=1
                elif m=='W-EBP':
                    if gamma==0:
                        val=u
                    else:
                        effective=v*gamma
                        val=single.protect(u,effective,ch._wiener(u,effective))
                        self.count['W_EBP_active']+=1
                elif m=='SC-Tune.s0':
                    val=self.tune0(u,v)
                else:
                    raise RuntimeError(('unapproved network',m))
                require(val.shape==(1,2048) and np.isfinite(val).all(),('invalid output',m,r))
                if (m in BOTH or m=='W-EBP') and gamma==0:
                    require(val.tobytes()==u.tobytes(), ('dead zone',m,r))
                out[m][r]=val[0]
            if methods==AB and gamma==1:
                require(np.array_equal(out['B11.s0'][r],out['B01.s0'][r]),('unit gamma',r))
        return out,g


@torch.inference_mode()
def entrance(y,psd):
    """Read-only gain calculation, no waveform output or additional denoising arm."""
    v,s=(torch.as_tensor(x[None],dtype=torch.float32) for x in (y,psd))
    sigma=ch.arm.scale(s)
    yf,noise=ch.arm.spectrum(v/sigma),s/sigma.square()
    avg=ch.arm.F.avg_pool1d(yf.abs().square()[:,None],5,stride=1,padding=2)[:,0]
    return ((avg-noise).clamp_min(0)/(avg+1e-8)).clamp_min(.05)[0].double().numpy()
