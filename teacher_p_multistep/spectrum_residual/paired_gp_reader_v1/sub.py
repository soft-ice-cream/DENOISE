"""Frozen complex FRF readers W, S, J. No truth or second record input."""
import numpy as np
from scipy.linalg import eigvals, lstsq
from scipy.optimize import linear_sum_assignment
from numpy.polynomial.chebyshev import chebvander, chebder, chebval
from functools import lru_cache
import reader as rd
import stable as sk
F=rd.FREQ
TAU=2*np.pi
EPS=np.finfo(float).eps
BANDS=((10,75,10,65),(55,130,65,120),(110,180,120,170),(160,220,170,220))
K=tuple(range(2,17,2))
@lru_cache(None)
def basis(lo,hi):
    # q=s/(2*pi*hi), t=(-q^2-b)/g gives real t on the positive imaginary axis.
    b=(1+(lo/hi)**2)/2; g=1-b
    v=np.empty((len(F),17),complex)
    v[:,::2]=chebvander(((F/hi)**2-b)/g,8)
    v[:,1::2]=(1j*F/hi)[:,None]*v[:,:-1:2]
    return b,g,v
@lru_cache(None)
def pencil(n,b,g):
    C=np.zeros((n+1,n+1)); E=np.eye(n+1); E[-1,-1]=0.
    for j in range(0,n,2):
        C[j,j+1]=1.; C[j+1,j]=-b
        C[j+1,j+2]=-g if j==0 else -g/2
        if j:C[j+1,j-2]=-g/2
    return C,E
def realfit(A,y,w):
    aw=np.asfortranarray(A*w[:,None]); sc=np.linalg.norm(aw,axis=0)
    sc[sc==0]=1.
    return lstsq(aw/sc,y*w,cond=max(aw.shape)*EPS,lapack_driver='gelsd',check_finite=False)[0]/sc
def subroots(h,w,idx,band):
    lo,hi,_,_=band; b,g,V=basis(lo,hi); v=V[idx]
    if len(idx)<34:return []
    scale=np.sqrt(np.mean(abs(h)**2))
    if scale==0:return []
    z=h/scale; rhs=-np.r_[z.real,z.imag]
    v0=np.r_[v.real,v.imag]; hv=v*z[:,None]; u=np.r_[hv.real,hv.imag]
    roots=[]
    for n in K:
        A=np.column_stack((u[:,1:n+1],-v0[:,:n+1])); denabs=np.ones(len(h))
        for _ in range(3):
            fit=realfit(A,rhs,np.tile(w/denabs,2))
            den=np.r_[1.,fit[:n]]; val=abs(v[:,:n+1]@den)
            denabs=np.maximum(val,np.sqrt(EPS)*val.max())
        num=scale*fit[n:]; C,E=pencil(n,b,g); C=C.copy(); C[-1]=den/np.linalg.norm(den)
        q=eigvals(C,E,check_finite=False)
        keep=np.flatnonzero(np.isfinite(q)&(q.real<0)&(q.imag>0)&(abs(q)*hi>=lo)&(abs(q)*hi<=hi))
        if not len(keep):continue
        q=q[keep]; t=(-q*q-b)/g
        val=chebval(t,num[::2])+q*chebval(t,num[1::2])
        A0=den[::2]; B0=den[1::2]
        deriv=(chebval(t,B0)-2*q/g*(chebval(t,chebder(A0))+q*chebval(t,chebder(B0))))/(TAU*hi)
        for i,z0,v0p,dv in zip(keep,q,val,deriv):
            if abs(dv)<1e-14:continue
            r=v0p/dv
            if not np.isfinite(r) or abs(r)<rd.FS*1e-8*abs(h).max():continue
            roots.append(dict(order=n,pole_index=int(i),reason='accepted',frequency_Hz=float(abs(z0)*hi),damping=float(-z0.real/abs(z0)),residue_real=float(r.real),residue_imag=float(r.imag)))
    return roots

def local_dist(a,b):
    fa,fb=a['frequency_Hz'],b['frequency_Hz']; za,zb=a['damping'],b['damping']
    df=abs(fa-fb)/max(fa,fb); dz=abs(za-zb)/max(za,zb)
    if df>.005 or dz>.10:return None
    cen=(fa+fb)/2
    lines=1j*TAU*F[np.searchsorted(F,cen-2.5):np.searchsorted(F,cen+2.5,side='right')]
    def curve(x,f,z):
        s=TAU*f*(-z+1j*np.sqrt(1-z*z)); r=complex(x['residue_real'],x['residue_imag'])
        return r/(lines-s)+r.conjugate()/(lines-s.conjugate())
    ha=curve(a,fa,za); hb=curve(b,fb,zb)
    dh=np.linalg.norm(ha-hb)/max(np.linalg.norm(ha),np.linalg.norm(hb),1e-300)
    if dh>.2:return None
    return df/.005+dz/.10+dh/.2

def jump(roots):
    paths=[]
    for n in K:
        cur=sorted((p for p in roots if p['order']==n),key=lambda p:(p['frequency_Hz'],p['damping'],p['pole_index']))
        prev=[c for c in paths if n-c[-1]['order'] in (2,4)]
        used=set()
        if prev and cur:
            cost=np.full((len(prev),len(cur)+len(prev)),10.)
            for i,c in enumerate(prev):
                cost[i,len(cur)+i]=4.
                for j,x in enumerate(cur):
                    d=local_dist(c[-1],x)
                    if d is not None:cost[i,j]=d+.35*(n-c[-1]['order']==4)+1e-12*(i*len(cur)+j)
            for i,j in zip(*linear_sum_assignment(cost)):
                if j<len(cur) and cost[i,j]<4:
                    prev[i].append(cur[j]);used.add(j)
        paths.extend([x] for j,x in enumerate(cur) if j not in used)
    out=[]
    for c in paths:
        if len(c)<3:continue
        v={k:float(np.median([r[k] for r in c])) for k in ('frequency_Hz','damping','residue_real','residue_imag')}
        v['orders']=','.join(str(r['order']) for r in c);out.append(v)
    return out

def convert(chains,band,jumping):
    lo,hi,a,b=band; rows=[]
    for x in chains:
        fn=x['frequency_Hz']; z=x['damping']; fd=fn*np.sqrt(1-z*z)
        if not (a<=fd<b or (b==220 and fd==220)):continue
        o=list(map(int,x['orders'].split(','))); gaps=sum(y-x0==4 for x0,y in zip(o,o[1:]))
        L=len(o)-.5*gaps if jumping else sk.longest(x['orders'])
        rows.append(dict(fd=float(fd),alpha=float(TAU*fn*z),zeta=float(z),orders=float(L),members=x['orders'],gaps=int(gaps),band=a,physical_r_re=float(x['residue_real']),physical_r_im=float(x['residue_imag']),gain=None))
    return rows
def score(rows,h,info):
    if not rows:return []
    rows.sort(key=lambda x:(x['fd'],x['alpha']))
    fd=np.array([r['fd'] for r in rows]); alpha=np.array([r['alpha'] for r in rows])
    coef,_,_,strength=rd.complex_fit(h[info['mask']],fd,alpha,info)
    for j,(r,c,e) in enumerate(zip(rows,coef,strength)):
        r.update(candidate=j,residue_real=float(c.real),residue_imag=float(c.imag),fitted_energy_norm_ratio=float(e),score=float(r['orders']+2/np.pi*np.arctan(e)))
    return rows
def held(x,h,w,mask):
    f=x['fd']; ind=np.flatnonzero(mask&(abs(F-f)<=2.5)); even=ind%2==0; odd=~even
    if min(even.sum(),odd.sum())<5:return None
    y=h[ind]; wt=w[ind]; t=(F[ind]-f)/2.5
    P=np.column_stack((np.ones(len(t)),t)); D=P[even]*wt[even,None]
    bg=P@np.linalg.lstsq(D,y[even]*wt[even],rcond=None)[0]
    e=y-bg; s=-x['alpha']+1j*TAU*f; z=1j*TAU*F[ind]
    a=1/(z-s); b=1/(z-s.conjugate())
    V=np.column_stack((a+b,1j*(a-b)))
    Ve=V[even]; ee=e[even]
    coef=realfit(np.r_[Ve.real,Ve.imag],np.r_[ee.real,ee.imag],np.tile(wt[even],2))
    den=float(np.sum(abs(e[odd]*wt[odd])**2))
    if den<=0:return None
    raw=den-float(np.sum(abs((e[odd]-V[odd]@coef)*wt[odd])**2))
    return raw/den,raw,den
def attach(rows,evenrows,h,w,mask):
    gain=[held(x,h,w,mask) for x in evenrows]
    if not rows or not evenrows:return
    C=np.full((len(rows),len(evenrows)+len(rows)),10.)
    for i,x in enumerate(rows):
        C[i,len(evenrows)+i]=4.
        for j,r in enumerate(evenrows):
            df=abs(x['fd']-r['fd'])/max(x['fd'],r['fd']); dz=abs(x['zeta']-r['zeta'])/max(x['zeta'],r['zeta'])
            if df<=.005 and dz<=.10:C[i,j]=df/.005+dz/.1
    for i,j in zip(*linear_sum_assignment(C)):
        if j>=len(evenrows) or C[i,j]>=4 or gain[j] is None:continue
        x=rows[i];r=evenrows[j]
        if 3.5<=x['orders']<sk.CUT:
            g,raw,den=gain[j]
            x.update(gain=g,raw_gain=raw,odd_null=den,even_fd=r['fd'],even_alpha=r['alpha'])
def solve(h,info,d):
    mask=info['mask']; d=np.asarray(d,float)
    assert d.shape==F.shape and np.isfinite(d[mask]).all() and np.min(d[mask])>0
    w=np.zeros_like(F); w[mask]=abs(info['spectrum'][mask])/np.sqrt(np.maximum(d[mask],EPS*d[mask].max()))
    w[mask]/=np.sqrt(np.mean(w[mask]**2))
    W=rd.detect(h,dict(info,w=w[mask]))[0]
    for x in W:x.update(gain=None)
    S=[]; J=[]
    for band in BANDS:
        lo,hi,_,_=band; idx=np.flatnonzero(mask&(F>=lo)&(F<=hi))
        roots=subroots(h[idx],w[idx],idx,band)
        S.extend(convert(sk.stable_chains(roots,'sub'),band,False))
        jr=convert(jump(roots),band,True)
        if any(3.5<=x['orders']<sk.CUT for x in jr):
            ev=idx[idx%2==0]
            je=convert(jump(subroots(h[ev],w[ev],ev,band)),band,True)
            attach(jr,je,h,w,mask)
        J.extend(jr)
    return dict(W=W,S=score(S,h,info),J=score(J,h,info))
