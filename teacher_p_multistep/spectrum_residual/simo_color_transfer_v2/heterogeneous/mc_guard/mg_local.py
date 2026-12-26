"""Single-hit SI-MO inference. Calibrations and spectrum tests come only from quiet records.
No measurement label, force, mechanical metadata or second observation."""
from qe_core import mm,mn,np,torch,odd_teacher,roll
from mg_white import softshape
from mg_gate import local,trust,blend
from mg_phys import dynamic

def stack(sw,views):
    both=.5*(sw[0].astype(float)-sw[1])
    return np.stack([roll(v,w) for v,w in zip(both.reshape(len(views),-1,2048),views,strict=True)])
@torch.inference_mode()
def outputs(net,heads,z,d,views,soft_L=0):
    # Preserve the source grouping of signed teacher calls and 96-row heads.
    buf={}
    for v in (z,-z):
        c=odd_teacher(net,v)
        pred=dict(MC=c)
        a=[torch.from_numpy(q) for q in mm.input_args(v,c,d)]
        for k,head in heads.items():
            pred[k]=mm.launch(head,a).numpy()
        if soft_L:
            a=[torch.from_numpy(q) for q in mm.input_args(v,c,softshape(d,soft_L))]
            for k,head in heads.items():
                pred['Soft'+k[-1]]=mm.launch(head,a).numpy()
        for k,b in pred.items():buf.setdefault(k,[]).append(b)
    return {k:stack(w,views) for k,w in buf.items()}

def combination(raw,a,mc,active):
    return np.where(active[:,None,None],a,mc)

LIMIT=.18
@torch.inference_mode()
def apply(net,heads,jobs,active,full=True,soft_L=0,extra=None):
    # The level .03 is the physical-model interface, K contains the physical noise scale.
    raw=np.stack([y for y,k in jobs]); n=len(raw)
    assert len(active)==n
    z,d,views=mm.project(jobs)
    dz=z.reshape(n,-1,2048)
    rms=np.sqrt(np.mean(dz**2,axis=(1,2)))
    # Cap the *internal* scale and apply its exact inverse on synthesis.
    c=np.minimum(1.,LIMIT/np.maximum(rms,1.e-20))
    r=np.stack([local(y,k) for y,k in jobs])
    beta=trust(r)
    s=outputs(net,heads,z,d,views,soft_L)
    if np.all(d==1):
        assert all(np.array_equal(s[k],s['MC']) for k in heads)
    s.update(raw=raw,Wjoint=np.stack([mn.joint(y,k) for y,k in jobs]))
    calls=2*len(z)
    if full:
        capped=s
        if np.any(c<1):
            v=(dz*c[:,None,None]).reshape(z.shape)
            capped=outputs(net,heads,v,d,views)
            calls+=2*len(z)
            assert np.max(np.sqrt(np.mean(v.reshape(dz.shape)**2,axis=(1,2))))<=LIMIT+1e-10
        for i in '01':
            ca=capped['A'+i]/c[:,None,None]
            cm=capped['MC']/c[:,None,None]
            s['Cap'+i]=ca
            s['Bound'+i]=blend(raw,combination(raw,ca,cm,active),beta)
            s['Local'+i]=blend(raw,s['A'+i],beta)
            s['Dead'+i]=combination(raw,s['A'+i],s['MC'],active)
    for i in '01':
        s['Guard'+i]=blend(raw,combination(raw,s['A'+i],s['MC'],active),beta)
    if extra is not None:
        more=extra(net,z,d,views,active,raw,beta,s)
        calls+=more
    assert all(np.isfinite(a).all() and a.shape==raw.shape for a in s.values())
    return s,calls,[dict(dynamic(u),cap=float(c0),beta=float(w.mean()),protected=float((w==0).mean()),
            untouched=float((w==1).mean()),active=int(v),snr50=float(np.median(r0)),snr95=float(np.quantile(r0,.95)))
            for u,c0,w,v,r0 in zip(dz,c,beta,active,r,strict=True)]
