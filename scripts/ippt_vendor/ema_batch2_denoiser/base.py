import numpy as np
from ema_multi_denoiser.base import PerChannel,BaseDenoiser
from ema_multi_denoiser.bao2014_cadzow import H,inverse,counts,components,prony
from scipy.signal import fftconvolve
def rect(x,m):
    A=np.ascontiguousarray(np.lib.stride_tricks.sliding_window_view(x,m).T)
    e,U=np.linalg.eigh(A@A.T)
    return A,U[:,::-1],np.sqrt(e[::-1].clip(min=0))

def rank_gap(s,rmax=40,even=False):
    t=s[:rmax+1]
    a=-np.diff(t)/(t[1:]+max(1.e-25,1.e-14*t[0]))
    r=int(a.argmax())+1
    if even and r%2:r+=1
    return r,a/max(float(a.max()),1.e-30)
def reconstruct(A,U,k):
    q=U[:,:k];return inverse(q@(q.T@A))
