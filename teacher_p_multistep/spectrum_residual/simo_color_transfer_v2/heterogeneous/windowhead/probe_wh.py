"""P0 input-head intervention and P1 observable gate. No updates or pole readout here."""
from probes_xh import Tap
from teacher_p.model import _add_band
from adapter import smooth
import marginal_noise as mn
import numpy as np
import torch
from numpy.linalg import norm
def roll(y,views):
    block=y.reshape(4,-1,2048)
    return np.mean([L@z for z,(_,L,_) in zip(block,views,strict=True)],axis=0)/.03

class HeadProbe(Tap):
    per_only=0
    @torch.inference_mode()
    def predict(self,y,s):
        # The original checkpoint computes all three frozen stages on unmodified observations.
        result=super().predict(y,s)
        if self.perturbation is None:return result
        change=self.perturbation*(1 if len(self.traces)==1 else -1)
        assert y.shape==change.shape
        tr=self.traces[-1]
        head=self.net.physical_input
        def effects(start,stop):
            ix=slice(start,stop)
            z,a,c,d=[torch.tensor(w[ix],dtype=torch.float32) for w in (y,s,tr['C'],y+change)]
            # Read both inputs to the first summation, without editing its tensors.
            primary=[];dictionary=[]
            hooks=[layer.register_forward_hook(lambda m,i,o,q=q:q.append(o)) for layer,q in
                   [(head.net[0],primary),(head.extra,dictionary)]]
            try:
                _,orig=head(z,a,c,self.net.templates)
                _,both=head(d,a,c,self.net.templates)
            finally:
                for h in hooks:h.remove()
            def mixed(i,j):
                r=head.net[1:](primary[i]+dictionary[j])
                return _add_band(c,a,torch.complex(r[:,0],r[:,1]))
            replay=mixed(0,0)
            assert torch.equal(replay,orig) and torch.equal(mixed(1,1),both)
            delta=norm(orig.numpy()-tr['I'][ix])/max(1e-15,norm(orig.numpy()))
            assert delta<1e-6
            self.err['head_replay']=max(self.err['head_replay'],delta)
            return np.stack([u.numpy() for u in (mixed(0,1),mixed(1,0),both)])
        d0,s0,b0=np.concatenate([effects(i,i+32) for i in range(0,len(y),32)],axis=1)
        tr.update(dictOnly=d0,specOnly=s0,both=b0)
        self.per_only+=len(y)
        return result
    def run(self,jobs,native=None):
        self.perturbation=None
        if native is not None:
            # Pre-noise intervention arm ONLY. No observation taper, no input to the backbone.
            q=.5*(1+np.cos(np.linspace(0,np.pi,205)))-1
            def diff(x):
                dx=np.zeros_like(x);dx[:,-205:]=x[:,-205:]*q
                return dx
            self.perturbation=np.vstack([.03*(T@diff(x)) for (y,K),x in zip(jobs,native,strict=True)
                                        for T,L,d in mn.views(K)])
        parts=self.apply(jobs)
        self.perturbation=None
        for (y,K),(arms,views,t) in zip(jobs,parts,strict=True):
            t0=roll(t['C'],views)
            s0=roll(t['I'],views)
            v=dict(raw=y,Wjoint=mn.joint(y,K),MC=t0,MI=s0,MU=arms['MU'],M=arms['M'])
            white='C' in arms
            if white:
                assert np.array_equal(t0,arms['MC']) and np.array_equal(s0,arms['MI'])
                assert np.array_equal(v['M'],v['MU'])
                v.update(C=arms['C'],I=arms['I'])
            if native is not None and white:
                for k in ('dictOnly','specOnly','both'):v[k]=roll(t[k],views)
            meta={}
            if self.monitor:
                d=np.vstack([h for T,L,h in views])
                O=np.fft.rfft(t['Z']/.03,norm='ortho')
                # Mirror extension at zero and Nyquist. No external reference.
                ratio=(smooth((abs(O)**2).T)/smooth(d.T)).T-1
                db=10*np.log10(np.maximum(ratio,1e-12))
                def step(x):
                    z=np.clip(x,0.,1.)
                    return z*z*(3-2*z)
                mask=step(1+db/5)*step(3-db/5)
                A=np.fft.rfft(t['A'],norm='ortho')
                remove=roll(np.fft.irfft(A*mask,n=2048,norm='ortho'),views)
                v.update(G50=v['M']-.5*remove,G100=v['M']-remove)
                assert np.min(mask)>=0 and np.max(mask)<=1
                if white:assert norm(remove)==0 and np.array_equal(v['G100'],v['MU'])
                meta=dict(gate=mask.mean(),gate_power=norm(A*mask)**2/max(1e-30,norm(A)**2),
                          removed=norm(remove)/norm(v['MU']))
            if native is not None and white:
                base=max(1e-30,norm(v['MI']-v['MC']))
                for k in ('dictOnly','specOnly','both'):
                    meta['relative_'+k]=norm(v[k]-v['MI'])/base
                meta['interaction']=norm(v['both']-v['specOnly']-v['dictOnly']+v['MI'])/base
            assert all(w.shape==y.shape and np.isfinite(w).all() for w in v.values())
            yield v,meta
