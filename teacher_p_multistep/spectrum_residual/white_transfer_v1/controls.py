"""Independent analytic controls. No teacher or mechanical truth used."""
from pathlib import Path
import sys,numpy as np, scipy.linalg as la
from scipy.special import softmax
import modal as m
from transfer import chain,krylov,rat,norms
dst=Path('artifacts')/sys.argv[1]
rng=np.random.default_rng(271420)
d=24
U,_=la.qr(rng.normal(size=(d,d)))
C=(U*np.geomspace(.002,4,d))@U.T
k=np.geomspace(.02,1,d)
t=k.max();Q=k/t;K=np.diag(k);I=np.eye(d)
y=rng.multivariate_normal(np.zeros(d),C+K,size=40)
def mat(w):return la.solve(C+w,C,assume_a='pos').T
J=mat(t*I); truth=y@mat(K).T
op=lambda x:x*Q+((1-Q)*x)@J.T
rhs=y@(J-I).T
rec={}
for n in (16,d):
    z,res=krylov(rhs,op,n)
    rec[str(n)]=dict(residual_max=res.max(),mean_relative_error=np.mean(rat(y+Q*z-truth,truth)),
                     max_score_error=abs(z/t-(truth-y)/k).max())
assert rec[str(d)]['max_score_error']<1e-10
# Analytical mean and stationary variance in the linear Gaussian OU test
t=k.min();H=1-t/k;J=mat(t*I);F=H[:,None]*J
r=np.exp(-.5);A=r*I+(1-r)*F
mu=la.solve(I-F,((1-H)*y).T).T
dis=la.solve_discrete_lyapunov(A,t*(1-r*r)*np.diag(H))
cont=la.solve_continuous_lyapunov(I-F,2*t*np.diag(H))
assert abs(mu@J.T-truth).max()<1e-11
init=np.stack([y,y,y@mat(np.mean(k)*I).T,y@mat(np.mean(k)*I).T])
gauss=dict(noncommuting_norm=norms((C@K-K@C).ravel()),krylov=rec,OU_mean_error=abs(mu@J.T-truth).max(),
           OU_discrete_cov_relative=la.norm(dis-cont)/la.norm(cont),OU_spectral_radius=max(abs(la.eigvals(A))))
for steps in [48,512]:
    av,zs,_,_=chain(y,t,lambda w:H*w,lambda w:np.sqrt(H)*w,lambda w:w@J.T,init,35477,steps)
    gauss['OU_'+str(steps)]=dict(mse=np.mean((av.mean((0,1))-truth)**2),relative_RMS=la.norm(av.mean((0,1))-truth)/la.norm(truth))
# GMM with isotropic nonzero component covariance, exact mean & score.
def mixture(means,scale,w,y,k):
    total=k+scale
    p=softmax(np.log(w)-.5*np.sum((y[:,None,:]-means)**2/total,-1),axis=1)
    return y+k*(p@means-y)/total,p
modes=np.array([[1.,0.],[-.5,np.sqrt(.75)],[-.5,-np.sqrt(.75)]])
K=np.array([1.,.25]);counts=[]
for sign in [1,-1]:
    u=np.zeros((1,2));f=sign*modes
    for c in [.0,.04]:
        v,p=mixture(f,c,np.ones(3)/3,u,K)
        r,prob=mixture(f,c,np.ones(3)/3,u,1.)
        j=c/(1+c)*np.eye(2)+(f.T@f)/3/(1+c)**2
        jac=u+K*la.solve(np.diag(K)+j@np.diag(1-K),(r-u).T).T
        counts.append(dict(sign=sign,variance=c,white=r,J=j,truth=v,Jacobian=jac,responsibility=p))
assert abs(counts[0]['truth'][0,0])>.4 and np.allclose(counts[0]['J'],counts[2]['J'])
# Non-symmetric two-dimensional mixture panel
u=rng.normal(size=(48,2))*.65; w=np.array([.45,.35,.2]);c=.04
v,p=mixture(modes,c,w,u,K)
base,_=mixture(modes,c,w,u,np.mean(K));white,pw=mixture(modes,c,w,u,1.)
mean=pw@modes
j=c/(1+c)*np.eye(2)+(np.einsum('nk,ki,kj->nij',pw,modes,modes)-mean[:,:,None]*mean[:,None,:])/(1+c)**2
jac= u+K*np.linalg.solve(np.diag(K)+j@np.diag(1-K),(white-u)[...,None])[...,0]
def loss(a):return dict(mean_mse=np.mean((a-v)**2),score_mse=np.mean(((a-v)/K)**2))
gmm=dict(white_total=loss(base),white_max=loss(white),Jacobian=loss(jac))
H=1-K.min()/K
for h,n,nc in [(.5,48,4),(.25,96,4),(.5,256,64),(.125,1024,64)]:
    init=np.stack([u,base]*(nc//2))
    av,zs,_,_=chain(u,K.min(),lambda w:H*w,lambda w:np.sqrt(H)*w,
                 lambda z:mixture(modes,c,w,z,K.min())[0],init,20261221,n,h)
    gmm[f'OU_{h}_{n}_{nc}']=loss(av.mean((0,1)))
m.save(dst/'controls.json',dict(gaussian=gauss,reflections=counts,mixture=gmm))
m.done(dst,passes=True,teacher_calls=0)
print(gauss,gmm)
