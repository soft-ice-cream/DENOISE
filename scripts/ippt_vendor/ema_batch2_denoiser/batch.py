from . import wang_dwt_wma as w,ravizza2021_dwt_svd as r,zhu2020_mphsvd as z,bao2020_peisvp as b,hu2010_cadzow as h,sanliturk2005_tsvd as s
import numpy as np
methods=['Wang','RavDWT','RavSVD','Zhu','Bao20','HuLi','SC','Liang']
def single(name,a,fs,guard=0):
    m={'Wang':w,'RavDWT':r,'RavSVD':r,'Zhu':z,'Bao20':b,'HuLi':h,'SC':s}[name]
    start=0 if name in ('Wang','RavDWT') else guard
    q=m.denoise(a[start:],fs,**({'method':'svd'} if name=='RavSVD' else {}))
    return np.r_[a[:start],q['y_denoised']],q['meta']['channels'][0]
