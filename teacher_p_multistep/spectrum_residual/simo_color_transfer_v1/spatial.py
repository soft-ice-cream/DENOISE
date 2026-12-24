"""Frequency-wise projection, no fitting. Noise and signals are real in time."""
from confirm import locked
from panel import *
import sys
def project(b,j):
    if np.array_equal(b,j):
        return {k:b.copy() for k in ('Mean','Span','Ray','Perp')},None
    B,J=[np.fft.rfft(a.astype(float),norm='ortho') for a in (b,j)]
    R=J-B
    q=(abs(B)**2).sum(0)
    c=np.divide(np.sum(B.conj()*R,axis=0),q,out=np.zeros_like(q,dtype=complex),where=q>0)
    c[[0,-1]]=c[[0,-1]].real
    r,p,h=(B*c.real,1j*B*c.imag,R-B*c)
    assert np.max(abs(np.sum(B.conj()*h,axis=0)))<=1.e-11*(np.max(q)+np.max(abs(J)**2))
    def inv(v):return np.fft.irfft(v,n=2048,norm='ortho')
    parts=np.stack([inv(a) for a in (r,p,h)])
    dh=j-b
    e=np.sum(dh**2)
    assert np.linalg.norm(parts.sum(0)-dh)<1.e-10*np.linalg.norm(dh)
    assert abs(np.sum(parts**2)-e)<1.e-10*e
    maps=dict(Mean=(b+j)*.5,Span=inv(B*(1+c)),Ray=inv(B*np.maximum(0,1+c.real)),Perp=inv(B+h))
    assert all(np.isfinite(v).all() for v in maps.values())
    return maps,parts

def identity_test():
    g=np.random.default_rng(273129)
    for n in (2,3):
        x=g.normal(size=(n,2048));y=g.normal(size=(n,2048))
        x[0]=0.
        assert all(np.array_equal(v,x) for v in project(x,x)[0].values())
        a,_=project(x,y);b,_=project(x[::-1],y[::-1])
        for k in a:assert np.allclose(a[k],b[k][::-1],atol=1e-10,rtol=1e-10)
        c,_=project(x,-x)
        assert np.linalg.norm(c['Ray'])<1e-10 and np.linalg.norm(c['Span']+x)<1e-10
        c,_=project(x*0,y)
        assert np.linalg.norm(c['Span'])==0 and np.allclose(c['Perp'],y)
def code():
    return save_source('panel.py','calibrator.py','assemble.py','confirm.py','spatial.py','spatial.md','spatial_stats.py')
@torch.inference_mode()
def main(tag):
    identity_test()
    net=init();pick,old,fit=locked()
    assert pick['candidate']=='J' and not pick['eligible'] and pick['incumbent']=='BS'
    single=tag[0]=='Y'
    d=out/tag
    if not single:
        assert tag[0]=='Z'
        verify(out/'spatial_dev')
        win=read(out/'spatial_dev'/'frozen.json')['winner']
        assert win in ('Mean','Ray','Span')
    else:win=None
    seed,split=(273126,273106) if single else (273127,273107)
    q=int(tag[1:]);bs,bsh=bs_load()
    model={'J':load_head('J')[0]}
    x,ps,ix=new_panel(q*8,(q+1)*8,split)
    assert len(ps)==32 and len(x)==88
    check_ids(ps,old)
    data=[];diag=[];counts=0;hashes={}
    for db in (0,5):
        sd=amplitudes(x,ix,db)
        z=innovation(ps,db,seed)
        # Same W/D/L stream and a direct check of the flat-spectrum bypass.
        allpred={}
        for n,shape in zip('WDL',train.shapes()):
            y=x+sd[:,None]*(z if n=='W' else filt(z,np.sqrt(shape)))
            pred,eff=predict_many(net,y,sd,np.broadcast_to(shape,(len(y),1025)),ix,model,bs,doce=False)
            assert eff==len(x)
            counts+=eff
            if n=='W':
                assert all(np.array_equal(v,pred['U']) for v in project(pred['BS'],pred['J'])[0].values())
                allpred['W','U']=pred['U'];allpred['W','raw']=y
                continue
            for k in ['raw','U','J','BS']:allpred[n,k]=pred[k]
            for k in (['Mean','Ray','Span','Perp'] if single else [win]):
                allpred[n,k]=np.empty_like(y)
            for p,l,h in zip(ps,ix,ix[1:]):
                b,j=[pred[k][l:h] for k in ('BS','J')];truth=x[l:h]
                # Attribute measurement error only after obtaining all four estimates.
                outputs,r=project(b,j)
                for m,v in outputs.items():
                    if (n,m) in allpred:allpred[n,m][l:h]=v
                strength=np.sum(truth**2)
                if r is None:r=np.zeros((3,)+b.shape)
                change=np.sum(2*(b-truth)*r+r**2,axis=(1,2))/strength
                change_all=(np.sum((j-truth)**2)-np.sum((b-truth)**2))/strength
                gap=abs(change.sum()-change_all)
                assert gap<1.e-11
                diag.append(dict(id=p['id'],st=p['stratum'],db=db,spectrum=n,radial=change[0],
                      phase=change[1],orthogonal=change[2],total=change_all,error=gap,
                      e_radial=np.sum(r[0]**2)/strength,e_phase=np.sum(r[1]**2)/strength,
                      e_orthogonal=np.sum(r[2]**2)/strength))
        hashes[str(db)]={n+'_'+k:sha_bytes(y) for (n,k),y in allpred.items()}
        data+=scorepack(ps,x,sd,ix,allpred,db)
        print(tag,db,counts,flush=True)
    save(d/'parents.json',ps);tab(d/'parts.csv',diag);save(d/'hashes.json',hashes)
    rec=log_rec(d,data)
    assert train.weight_hash(net)==TEACHER and counts==528 and len(diag)==128
    assert len(rec)==64*(18 if single else 12)
    write_ok(d,source=code(),seed=seed,split=split,teacher=TEACHER,nfe=counts,
      bs=bsh,updates=0,records=len(rec),fit=fit,chosen=win,white_invariant=True,
      development=None if single else sha(out/'spatial_dev'/'OK.json'))
if __name__=='__main__':main(sys.argv[1])
