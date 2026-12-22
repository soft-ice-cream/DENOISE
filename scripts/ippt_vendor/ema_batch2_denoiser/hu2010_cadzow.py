from .base import *
from ema_multi_denoiser.bao2014_cadzow import Cadzow
class HuLi(PerChannel):
    def run(self,a,fs,rank=None,n_iter=5,tol=1.e-5,extract=False):
        z,d=Cadzow().run(a,fs,rank=rank,max_iter=n_iter,tol=tol)
        if extract and d['rank']:d['prony']=prony(z,d['rank'],fs)
        return z,d
denoise=HuLi().denoise
