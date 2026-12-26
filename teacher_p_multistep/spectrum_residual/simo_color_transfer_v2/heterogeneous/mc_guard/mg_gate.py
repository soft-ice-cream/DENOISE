"""Observable noise trust: per frequency, one coefficient for all sensors of each hit."""
import numpy as np
from adapter import smooth
def local(y,K):
    # Ratio of local sums not the mean of dangerous inverse eigenvalues.
    F=np.fft.rfft(y,norm='ortho')
    p=(abs(F)**2).sum(axis=0)
    b=K.real.trace(axis1=-2,axis2=-1)
    return np.maximum(0.,smooth(p,width=5)/np.maximum(smooth(b,width=5),1e-15*b.mean())-1)
def trust(rho):
    u=np.clip((10*np.log10(np.maximum(rho,1.e-15))-12.)/8.,0.,1.)
    return 1.-u*u*(3.-2.*u)
def blend(raw,pred,beta):
    assert beta.shape==(len(raw),1025)
    assert np.isfinite(beta).all() and beta.min()>=0 and beta.max()<=1
    v=raw+np.fft.irfft(np.fft.rfft(pred-raw,axis=-1)*beta[:,None,:],n=2048,axis=-1)
    yes=(beta==1).all(1);v[yes]=pred[yes]
    return v
