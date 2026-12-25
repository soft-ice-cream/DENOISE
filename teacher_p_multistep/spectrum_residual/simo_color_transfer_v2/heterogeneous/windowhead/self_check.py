"""Verified small control, excluded from all empirical comparisons."""
from terminal_wh import *
def check(part):
    st=Study(part,True)
    # A deterministic non-benchmark impulse checks axes and FOH identities.
    F=np.zeros((4,3,p.n))
    F[...,305]=1;F[...,306]=.8;F[...,304]=.9
    F[:,:,-1]=.0006
    G=p.structure(810,4)
    t,s,n,q=next(seek(F,G,[.01]))
    G=change(G,s)
    X,f,H,c=p.response(F,G)
    x,z,closure,gap=response(F,G,True)
    xb,pb,pe,ratio,equal,outgap=coupled(x,z)
    ref=H[:,None]*tx(f,p.bins)[:,:,None]
    ic=norm(x-X)/norm(X);per=norm(tx(z,p.bins)-ref)/norm(ref)
    assert max(ic,per,closure)<1e-8
    print('FOH control',closure,ic,per,t,tail(x[:,:2]))
    st.calc(dict(dataset='control'),x,f,771120,711100,*actual(G),head=True)
    st.tap.monitor=False
    st.calc(dict(dataset='control'),xb,f,771120,711100,*actual(G),control=x,split=False)
    assert len(st.scores)==2*(15+3*10+7)
    st.history=[dict(target=t,observed=tail(x[:,:2]),closure=closure,forward=ic,steady=per,
                     gain=ratio.mean(),match=equal,outgap=outgap)]
    st.close(synthetic_only=True)
if __name__=='__main__':check(sys.argv[1])
