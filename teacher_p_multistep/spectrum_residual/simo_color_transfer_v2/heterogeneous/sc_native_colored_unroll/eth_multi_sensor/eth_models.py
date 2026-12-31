"""Stage B. Only unwindowed response rows and independent PSDs enter inference."""
from collections import Counter
import sys
import numpy as np
import torch
import eth_ref_check as ref

sys.path[:0]=[str(ref.H/'sc_sigma_decouple_probe'),str(ref.BASE/'eb_calib'),str(ref.BASE)]
import runtime
import eb_invariants as frozen
import eb_core
backend=runtime.backend()
import single
from mg_head import Calibrated
from teacher_p.model import TeacherP, PreconditionedScore, C_CONFIG

ST='SC-Tune'
P='B2-TimeOnly+Protect'
EB='B2-TimeOnly+EB+Protect'
SEEDS=(ST,P,EB)


def lock():
    a=ref.read(ref.RES/'ref_modal_audit.json')
    assert __debug__ and a['gate_2_1b']=='PASS' and a['training']==a['model_calls']==0
    assert ref.sha(ref.OUT/'eth_ref_check.py')==a['ref_code_sha256']
    assert a['choice']==min((w for w,s in a['score'].items()
        if w!='rect' and s['coverage']==128 and s['cost']<a['score']['rect']['cost']),
        key=lambda w:a['score'][w]['cost'])
    assert a['alpha']==ref.WINDOWS[a['choice']] and len(a['groups'])==32
    for g in a['groups'].values():
        assert g['reference']==g[a['choice']]['modes']
        assert all(any(abs(m['f']-c)<=2*ref.DF for m in g['reference']) for c in ref.CENTERS)
    for path,h in ref.read(ref.RES/'data_manifest.json')['frozen_sha256'].items():
        assert ref.sha(ref.ROOT/path)==h,path
    return a


class Control(torch.nn.Module):
    # C only. odd_teacher uses templates.device solely for the inference context.
    _control=TeacherP._control

    @property
    def templates(self):
        return next(self.backbone.parameters())

    def __init__(self):
        super().__init__()
        self.backbone=PreconditionedScore(C_CONFIG,sigma_data=1.)
        ema=torch.load(ref.ROOT/'teacher_p/weights/C-ema.pt',map_location='cpu',weights_only=True)
        self.backbone.load_state_dict({k.removeprefix('net.'):v for k,v in ema.items()},strict=True)


class Models:
    def __init__(self):
        torch.set_num_threads(1)
        self.audit=lock()
        self.count=Counter()
        self.b=[frozen.load(i) for i in range(2)]
        self.c=Control().eval().requires_grad_(False)
        self.tune=[]
        for i in range(2):
            file=ref.H/f'mc_guard/artifacts/mgtrain/Tune{i}/weights_0512.pt'
            ck=torch.load(file,map_location='cpu',weights_only=True)
            assert ck['teacher']==backend.q.ps.teacher and ck['step']==512 and ck['seed']==backend.q.SEEDS[i]
            head=Calibrated()
            head.load_state_dict(ck['state'],strict=True)
            assert backend.q.tr.weight_hash(head)==ck['model_hash']
            self.tune.append(head.eval().requires_grad_(False))

    def eb(self,i,y,s):
        return eb_core.apply(self.b[i],y,s,self.count)

    @torch.inference_mode()
    def outputs(self,y,s):
        assert y.ndim==2 and y.shape[1]==2048 and s.shape==(len(y),1025)
        assert np.isfinite(y).all() and np.isfinite(s).all() and s.min()>0
        # Only the Ws and ST branches of single.single, without unrelated A heads.
        scale=np.sqrt((2*s.sum(1)-s[:,0]-s[:,-1])/2048)
        d=s/scale[:,None]**2
        d[np.max(abs(d-1),axis=1)<1e-12]=1.
        out={'Raw':y,'Wsingle':single.wiener(y,scale,d)}
        z=.03*y/scale[:,None]
        def heads(u):
            c=single.odd_teacher(self.c,u)
            args=[torch.from_numpy(x) for x in single.mm.input_args(u,c,d)]
            return [single.mm.launch(head,args).numpy() for head in self.tune]
        plus,minus=heads(z),heads(-z)
        self.count.update(dict(input_rows=len(y),C_rows=2*len(y),Tune_rows=4*len(y),
                               Wsingle_rows=len(y),protect_B2_rows=2*len(y)))
        for i,net in enumerate(self.b):
            suffix=f'-s{i}'
            x=.5*(plus[i].astype(float)-minus[i])*scale[:,None]/.03
            out[ST+suffix]=single.protect(y,s,x)
            out[P+suffix]=single.protect(y,s,eb_core.forward(net,y,s))
            out[EB+suffix],gamma=self.eb(i,y,s)
        assert all(v.shape==y.shape and np.isfinite(v).all() for v in out.values())
        return out,gamma
