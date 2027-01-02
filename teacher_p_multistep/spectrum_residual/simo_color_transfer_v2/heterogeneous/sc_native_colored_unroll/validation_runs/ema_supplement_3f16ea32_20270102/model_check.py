from control import *
def run():
    passed('G0_hash')
    import importlib.util
    import v2fit as f
    spec=importlib.util.spec_from_file_location('supplement_v01_checks',V/'checks.py')
    t=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(t)
    need(t.ch is f.ch and Path(t.__file__).resolve()==V/'checks.py','module identity')
    import numpy as np
    x,q,_,_=f.ref.group(1)
    y,s=x[0,:6,:2048],f.ref.ambient(q)
    m=f.models()
    tests={str(i):t.candidate(m,i,y,s) for i in (0,1)}
    return dict(B11=tests,counts=dict(m.count),rejected=t.invalid_inputs(y,s,x[0,6,:2048],np.arange(2048)/100),
                boundaries=t.gamma_boundaries(),pLSCF=0,LSFD=0)
if __name__=='__main__':gate('G0_model',run)
