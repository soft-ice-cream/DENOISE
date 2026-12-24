"""A shared blind FRF readout, followed by evaluation against simulated structure."""
from ema_physics import *
def blind(h,info):
    return backend.detect(h,backend.weights(info,np.ones_like(h.real)),info)
def mpc(v):
    return float(abs(v@v)**2/max(norm(v)**4,1e-80))
def avg0(v):return float(np.mean(v)) if len(v)>0 else None
def evaluate(t,h,est,sp,db,arm,nhit):
    meta=t['meta'];q=meta['q']
    label=dict(meta,spectrum=sp,db=db,method=arm,n=nhit)
    old,pairs,goals,use=rd.score_modes(t['truth'],est,t['info']['mask'],'full',rd.HISTORICAL_CUT)
    assert old['n_eligible']==len(t['fd']) and goals==list(range(len(t['fd'])))
    by=dict(pairs);hit=set()
    matches=[]
    for i in goals:
        v=t['coef'][:,i];k=v[q]
        amp=abs(v); scale=max(amp)
        node=amp<=.1*scale
        interior=amp>=.2*scale
        record=dict(label,mode=i,level_db=t['level'][i],weak=int(-30<=t['level'][i]<=-15),
             natural=t['fn'][i],fd=t['fd'][i],zeta=t['zeta'][i],
             matched=int(i in by),passed=0,mode_mpc=mpc(v),nodes=sum(node),reference_abs=abs(k))
        if i in by:
            p=est[by[i]]
            u=p['shape_re']+1j*p['shape_im']
            assert norm(u)>0.
            gain=np.vdot(u,v)/(norm(u)**2)
            uv=gain*u
            mac=min(float(abs(np.vdot(v,u))**2/(norm(v)*norm(u))**2),1.)
            if mac>=.8:hit.add(i)
            fn=np.hypot(p['fd'],p['alpha']/(2*np.pi))
            good=bool(u[q].real>0) if not meta['beta'] else None
            d=abs(uv-v)/scale
            phase=interior&(abs(uv)>1.e-12*scale)
            record.update(passed=int(i in hit),estimate=by[i],df=abs(t['fd'][i]-p['fd']),
                fn_hat=fn,fn_rel=abs(fn/t['fn'][i]-1),z_hat=p['zeta'],dz_signed_pp=100*(p['zeta']-t['zeta'][i]),
                dzpp=100*abs(p['zeta']-t['zeta'][i]),dz_rel=(p['zeta']/t['zeta'][i]-1),
                mac=mac,mpc=mpc(u),dmpc=abs(mpc(u)-mpc(v)),node_error=avg0(d[node]),
                nonnode_error=avg0(d[interior]),angle_deg=avg0(abs(np.angle(uv[phase]/v[phase],deg=True))),
                qcoef_rel=abs(u[q]-k)/abs(k),qcoef_amp=abs(u[q])/abs(k),
                mass_valid=int(good) if good is not None else None,Meq=1/k.real if not meta['beta'] else None,
                mass_rel=abs(k.real/u[q].real-1) if good else None,mass_hat=1/u[q].real if good else None)
        matches.append(record)
    near=np.flatnonzero(t['near'])
    cnt=lambda a:sum(bool(a(i)) for i in goals)
    weak=lambda i:-30<=t['level'][i]<=-15
    strong=lambda i:t['level'][i]>-15
    ref=t['h']
    data=dict(label,**old,joint=len(hit),joint_f1=2.*len(hit)/(len(goals)+len(use)),
               recall=len(hit)/len(goals),f1=2.*len(pairs)/(len(goals)+len(use)),
               weak_n=cnt(weak),weak_success=cnt(lambda i:i in hit and weak(i)),
               strong_n=cnt(strong),strong_success=cnt(lambda i:i in hit and strong(i)),
               close_n=len(near),close_both=sum((j in hit and j+1 in hit) for j in near),
               rel_frf=norm(h-ref)/norm(ref),drive_frf=norm(h[q]-ref[q])/norm(ref[q]),
               energy_error=norm((h-ref)*t['info']['spectrum'][t['bins']])/norm(ref*t['info']['spectrum'][t['bins']]))
    assert np.isfinite(data['rel_frf']) and data['joint_f1']<=1
    return data,matches

def score(t,z,sp,db,name,n):
    h=np.fft.rfft(z)[:,t['bins']]/t['info']['spectrum'][t['bins']]
    return evaluate(t,h,blind(h,t['info']),sp,db,name,n)
