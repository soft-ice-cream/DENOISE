import numpy as np
from abc import ABC, abstractmethod

def validate(y,fs):
    y=np.asarray(y,float)
    if y.ndim not in (1,2) or y.shape[-1]<8 or not np.isfinite(y).all() or not np.isfinite(fs) or fs<=0:
        raise ValueError('finite, channels x samples, positive sample rate')
    return np.atleast_2d(y)

def result(y,z,meta):
    a=np.asarray(z,float).reshape(np.shape(y))
    if not np.isfinite(a).all():raise FloatingPointError()
    return dict(y_denoised=a,meta=meta)

class BaseDenoiser(ABC):
    @abstractmethod
    def denoise(self,y,fs,u=None,**kwargs): ...

class PerChannel(BaseDenoiser):
    def denoise(self,y,fs,u=None,**kwargs):
        pairs=[self.run(a,fs,**kwargs) for a in validate(y,fs)]
        return result(y,[z for z,m in pairs],dict(channels=[m for z,m in pairs]))
