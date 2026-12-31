"""Reference-ID geometry. Never clip small nonzero components to zero."""
import numpy as np
from vcommon import require
import eth_ref_check as ref

RATIOS=('C/A','D/B','E/A','F/B')
Q=np.array([0,1,0,1])
J=np.array([2,3,4,5])


def ratio(r,p):
    """Return phase, amplitude (dB), relative reference strength for [...]x6 modes."""
    r,p=np.asarray(r),np.asarray(p)
    a,b,c,d=r[...,J],r[...,Q],p[...,J],p[...,Q]
    ok=(a!=0)&(b!=0)&(c!=0)&(d!=0)
    strength=np.minimum(abs(a),abs(b))/np.max(abs(r),axis=-1,keepdims=True)
    with np.errstate(divide='ignore',invalid='ignore'):
        v=(c/d)/(a/b)
        phase=abs(np.angle(v,deg=True))
        amp=abs(20*np.log10(abs(v)))
    require(np.isfinite(phase[ok]).all() and np.isfinite(amp[ok]).all(),'non-finite valid ratio')
    return np.where(ok,phase,np.nan),np.where(ok,amp,np.nan),strength


def modes(rows):
    return [dict(m,shape=np.array(m['shape'])@np.array([1,1j])) for m in rows]


def phys(arr):
    return np.array([2*np.pi*m['f']*(-m['z']+1j*np.sqrt(1-m['z']**2)) for m in arr])


def relative(x,y):
    den=np.linalg.norm(y)
    return float(np.linalg.norm(x-y)/den) if den else None


def test():
    r=np.array([1,1j,np.exp(1j*np.deg2rad(179)),-.4,1e-16j,0],complex)
    p=r.copy()
    p[2]=np.exp(-1j*np.deg2rad(179))
    a=ratio(r,p)
    b=ratio(r*(.9-1.2j),p*(-1.9+4.7j))
    err=max(np.nanmax(abs(v-u)) for v,u in zip(a,b))
    me=abs(ref.mac(r,p)-ref.mac(r*(.9-1.2j),p*(-1.9+4.7j)))
    require(err<1e-10 and me<1e-12 and abs(a[0][0]-2)<1e-10,'phase convention')
    require(np.isnan(a[0][3]) and np.isnan(a[1][3]) and np.isfinite(a[0][:3]).all(),'validity')
    t=[dict(f=x,shape=r,z=.02) for x in (1.62,1.70)]
    k=[dict(f=x,shape=p,z=.023) for x in (1.69,1.72)]
    links=ref.compare(t,k)
    require(len(links)==len({v['i'] for v in links})==len({v['k'] for v in links})==2 and
            len(ref.compare(t,k[:1]))==1,'adjacent match')
    return dict(max_error=err,mac_error=me,wrap_deg=a[0][0],zero_marked_NA=True,
                nonzero_1e16_inverse_preserved=True,two_candidates=len(links),single_link=1)
