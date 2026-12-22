import numpy as np
def snr(clean,x):
    return float(20*np.log10(np.linalg.norm(clean)/max(np.linalg.norm(clean-x),1e-150)))
def rsd(x,axis=0):
    return 100*np.std(x,axis=axis,ddof=1)/np.maximum(1e-15,np.abs(np.mean(x,axis=axis)))
def mac(x,y):
    v=np.linalg.norm(x)*np.linalg.norm(y)
    return float(abs(np.vdot(x,y)/v)**2) if v else None
def relative_error(x,target):
    return np.abs(np.asarray(x)-target)/np.abs(target)
