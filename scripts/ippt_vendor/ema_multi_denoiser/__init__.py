from . import he2017_stsa,bao2014_cadzow,golnary2026_hankel,liu2020_bilateral,liu2022_smoothing
from .base import BaseDenoiser
import numpy as np
methods=['He','Bao','HLR','Nuclear','OSM','TSVD','Bilateral','Triangle']
def process(name,y,fs,guard=0,pre=False):
    if name=='He':return he2017_stsa.denoise(y,fs,preimpact=pre)
    if name=='Bilateral':return liu2020_bilateral.denoise(y,fs)
    if name=='Triangle':return liu2022_smoothing.denoise(y,fs)
    x=y[guard:]
    if name=='Bao':res=bao2014_cadzow.denoise(x,fs)
    elif name in methods:res=golnary2026_hankel.denoise(x,fs,method=name.lower())
    else:raise ValueError(name)
    res['y_denoised']=np.r_[y[:guard],res['y_denoised']]
    return res
