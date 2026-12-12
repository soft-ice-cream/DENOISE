"""Sealed OOD mechanical systems. Truth is used only by simulation and scoring."""
from __future__ import annotations
import math
import numpy as np
import scipy.linalg as la
from scipy.integrate import solve_ivp

N=2048;FS=512.;T=np.arange(N)/FS;J=np.array([.7,-.9,1.1,-1.3]);JREF=math.sqrt(1.05)
def system(masses,K,C,b,c,kind,extra=None):
 M=np.diag(np.asarray(masses,float));K=np.asarray(K,float);C=np.asarray(C,float)
 assert np.allclose(K,K.T) and np.allclose(C,C.T)
 assert np.min(la.eigvalsh(K))>0 and np.min(la.eigvalsh(C))>0
 return {'m':len(masses),'M':M,'K':K,'C':C,'b':np.asarray(b,float),'c':np.asarray(c,float),'kind':kind,'extra':extra or {}}
def original_system(theta,detail):
 m=int(theta['m']);q=detail['Q'];mass=detail['mass'];omega=2*np.pi*np.asarray(detail['f']);zeta=np.asarray(detail['zeta'])
 sq=np.diag(np.sqrt(mass));K=sq@q@np.diag(omega**2)@q.T@sq;C=sq@q@np.diag(2*zeta*omega)@q.T@sq
 b=np.eye(m)[-1];c=np.eye(m)[0]
 z=system(mass,K,C,b,c,'original',{'Q':q,'f_original':detail['f'],'zeta_original':detail['zeta'],'source':theta['source']})
 return z
def state_matrix(s):
 m=s['m'];mi=la.solve(s['M'],np.eye(m),assume_a='pos')
 return np.block([[np.zeros((m,m)),np.eye(m)],[-mi@s['K'],-mi@s['C']]])
def eig_response(s,t,impulse=1.):
 t=np.asarray(t,float);m=s['m'];A=state_matrix(s);lam,V=la.eig(A)
 v0=np.r_[np.zeros(m),la.solve(s['M'],s['b'],assume_a='pos')*impulse]
 coeff=la.solve(V,v0)
 q=((V[:m,:]*coeff[None,:])@np.exp(lam[:,None]*t.reshape(1,-1))).real
 return q.reshape((m,)+t.shape)
def impulse(s,t,gain):
 q=eig_response(s,t)
 out=(gain*np.tensordot(s['c'],q,axes=(0,0))).real
 # q(0)=0 by the physical initial condition; remove eigensolver roundoff only there.
 return np.where(np.asarray(t)==0,0.,out)
def poles(s):
 lam=la.eigvals(state_matrix(s));lam=lam[(lam.imag>1e-8)&(lam.real<0)]
 f=abs(lam)/(2*np.pi);z=-lam.real/abs(lam)
 order=np.argsort(f);return np.asarray(f[order],float),np.asarray(z[order],float)
def modal_diagnostics(s):
 f,z=poles(s);return {'f':f,'zeta':z,'min_gap':float(np.min(np.diff(f))) if len(f)>1 else None}
def nonprop_commutator(s):
 m=s['m'];ms=np.diag(1/np.sqrt(np.diag(s['M'])));k=ms@s['K']@ms;c=ms@s['C']@ms
 return float(la.norm(k@c-c@k)/(la.norm(k)*la.norm(c)))
def chain_or_graph(r,kind,idx,gain):
 for attempt in range(200):
  m=int(r.integers(2,7)) if kind=='chain' else int(r.integers(4,7))
  mass=r.uniform(.7,1.3,m);K=np.zeros((m,m));edges=[]
  if kind=='chain':edges=[(j,j+1) for j in range(m-1)]
  else:
   # Uniform Prufer code conditioned on a genuine branch node.
   for _ in range(200):
    code=r.integers(0,m,m-2);degree=np.ones(m,int)
    for v in code:degree[v]+=1
    if np.max(degree)<3:continue
    degree2=degree.copy();edges=[]
    for v in code:
     leaf=next(j for j in range(m) if degree2[j]==1)
     edges.append((leaf,int(v)));degree2[leaf]-=1;degree2[v]-=1
    rem=np.flatnonzero(degree2==1);edges.append((int(rem[0]),int(rem[1])))
    if r.random()<.25:
     candidates=[(a,b) for a in range(m) for b in range(a+1,m) if (a,b) not in edges and (b,a) not in edges]
     if candidates:edges.append(candidates[int(r.integers(len(candidates)))])
    break
   else:raise RuntimeError('graph Prufer branch rejection exhausted')
  kval=np.exp(r.uniform(np.log(.5),np.log(2.),len(edges)))
  for (a,b),k in zip(edges,kval):K[a,a]+=k;K[b,b]+=k;K[a,b]-=k;K[b,a]-=k
  ground=np.zeros(m)
  if kind=='chain':ground[[0,-1]]=np.exp(r.uniform(np.log(.5),np.log(2.),2))
  else:ground=np.exp(r.uniform(np.log(.25),np.log(1.),m))
  K+=np.diag(ground);base=np.sqrt(la.eigvalsh(K,np.diag(mass)))/(2*np.pi)
  target=np.exp(r.uniform(np.log(40.),np.log(100.)))
  scale=(target/np.exp(np.mean(np.log(base))))**2;K*=scale;freq=base*np.sqrt(scale)
  if np.min(freq)<10 or np.max(freq)>220:continue
  zlow=r.uniform(.004,.012);rho=r.uniform(.2,.8);wmin=2*np.pi*np.min(freq)
  aa=2*zlow*wmin*rho;bb=2*zlow*(1-rho)/wmin
  zeta=aa/(4*np.pi*freq)+bb*np.pi*freq
  if np.min(zeta)<.001 or np.max(zeta)>.05:continue
  C=aa*np.diag(mass)+bb*K
  s=system(mass,K,C,np.eye(m)[-1],np.eye(m)[0],kind,{'edges':edges,'edge_k':kval.tolist(),'ground':ground.tolist(),'scale':scale,'a':aa,'b':bb,'attempts':attempt+1})
  assert len(poles(s)[0])==m
  return s
 raise RuntimeError(kind+' 200 attempts exhausted at '+str(idx))
def nonprop(s,r,strength,idx):
 m=s['m'];q=s['extra']['Q'];omega=2*np.pi*np.asarray(s['extra']['f_original']);z=np.asarray(s['extra']['zeta_original']);sq=np.diag(np.sqrt(np.diag(s['M'])))
 D0=q@np.diag(2*z*omega)@q.T
 for attempt in range(200):
  a=r.normal(size=(m,m));R,rr=la.qr(a);R=R@np.diag(np.where(np.diag(rr)<0,-1.,1.))
  D1=R@np.diag(r.permutation(2*z*omega))@R.T
  C=sq@((1-strength)*D0+strength*D1)@sq
  t=system(np.diag(s['M']),s['K'],C,s['b'],s['c'],'nonprop',{'strength':strength,'attempts':attempt+1})
  f,ze=poles(t);comm=nonprop_commutator(t)
  if len(f)==m and np.min(f)>=10 and np.max(f)<=220 and np.min(ze)>=.001 and np.max(ze)<=.05 and comm>.025:
   t['extra']['commutator']=comm;return t
 raise RuntimeError('nonprop 200 attempts exhausted at '+str(idx))
def altered_mode(s,which,index,value):
 q=s['extra']['Q'];mass=np.diag(s['M']);freq=np.asarray(s['extra']['f_original']).copy();ze=np.asarray(s['extra']['zeta_original']).copy()
 if which=='f':freq[index]=value
 else:ze[index]=value
 sq=np.diag(np.sqrt(mass));om=2*np.pi*freq
 K=sq@q@np.diag(om**2)@q.T@sq;C=sq@q@np.diag(2*ze*om)@q.T@sq
 return system(mass,K,C,s['b'],s['c'],which+'_shift',{'Q':q,'f_original':freq,'zeta_original':ze,'changed_index':index,'changed_value':value})
def high_modes(r,idx):
 m=7+idx//6
 for attempt in range(200):
  f=np.sort(r.uniform(10,220,m))
  if np.min(np.diff(f))>=1:break
 else:raise RuntimeError('m7-10 frequency rejection exhausted')
 ze=np.exp(r.uniform(np.log(.001),np.log(.05),m));mass=1+.2*np.arange(m);a=r.normal(size=(m,m));q,rr=la.qr(a);q=q@np.diag(np.where(np.diag(rr)<0,-1.,1.));sq=np.diag(np.sqrt(mass));om=2*np.pi*f
 K=sq@q@np.diag(om**2)@q.T@sq;C=sq@q@np.diag(2*ze*om)@q.T@sq
 return system(mass,K,C,np.eye(m)[-1],np.eye(m)[0],'high_modes',{'Q':q,'f_original':f,'zeta_original':ze,'attempts':attempt+1})
def pulse_shape(delta,s):return np.where((s>=0)&(s<=delta),np.pi/(2*delta)*np.sin(np.pi*s/delta),0.)
def gauss_interval(delta,order):
 z,w=np.polynomial.legendre.leggauss(order);return (z+1)*delta/2,w*delta/2
def pulse_output(s,delta,gain,order=64):
 nodes,weights=gauss_interval(delta,order)
 # Vectorized complete-pulse integral, with separate intervals only before the pulse ends.
 out=np.zeros(N);late=np.flatnonzero(T>=delta)
 if len(late):
  lag=T[late,None]-nodes[None,:]
  h=impulse(s,lag,gain)
  out[late]=h@(weights*pulse_shape(delta,nodes))
 for i in np.flatnonzero((T>0)&(T<delta)):
  ss,ww=gauss_interval(float(T[i]),order)
  out[i]=float(np.sum(ww*pulse_shape(delta,ss)*impulse(s,T[i]-ss,gain)))
 return out
def pulse_spectrum(delta,order=128):
 s,w=gauss_interval(delta,order);freq=np.fft.rfftfreq(N,1/FS)
 g=np.exp(-2j*np.pi*freq[:,None]*s[None,:])@(w*pulse_shape(delta,s))
 return g
def nonlinear(s,gamma,gain,rtol=1e-9,atol=1e-11):
 m=s['m'];qline=eig_response(s,T,impulse=JREF);amp=np.max(abs(qline),axis=1);amp=np.maximum(amp,.05*np.median(amp));k3=gamma*np.diag(s['K'])/amp**2
 mi=la.solve(s['M'],np.eye(m),assume_a='pos')
 def ode(t,v):
  q=v[:m];vel=v[m:];return np.r_[vel,-mi@(s['C']@vel+s['K']@q+k3*q**3)]
 v0=np.r_[np.zeros(m),mi@s['b']*JREF]
 sol=solve_ivp(ode,(0,T[-1]),v0,t_eval=T,method='DOP853',rtol=rtol,atol=atol)
 if not sol.success or not np.isfinite(sol.y).all():raise RuntimeError('nonlinear DOP853 failed: '+str(sol.message))
 return gain*(s['c']@sol.y[:m]),{'k3':k3,'amp':amp,'nfev':sol.nfev}
