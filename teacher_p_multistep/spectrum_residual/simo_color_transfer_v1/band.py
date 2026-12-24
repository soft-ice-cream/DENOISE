"""Paired equal-in-band exposure. Only change the expected perturbation level."""
from confirm import locked
from panel import *
import injection as lab
from lab_transfer import reduce_rows

@torch.inference_mode()
def main():
    d=out/'band'
    verify(out/'checks');verify(out/'lab')
    pick,_,_=locked()
    k=pick['candidate']
    assert k in ('R','S','J','JW')
    net=init()
    X,groups=lab.panels('MANDI')
    assert X.shape==(72,2048) and np.isfinite(X).all()
    assert lab.old.files['mandi/pilot']=='a84cd3d0378e4f254a11ae02d03dd9e60a251783aff23683f0d11346fa306512'
    hist=read(root.parent/'p1_white_simo_v1/artifacts/field/OK.json')
    assert lab.old.files['mandi/pilot']==hist['archives']['mandi/pilot']
    assert hist['field_reader']==sha(archive/'field.py') and hist['source']==sha(root.parent/'p1_white_simo_v1/injection.py')
    panel=lab.prepare('MANDI',X,groups)
    assert len(panel)==6
    bs,bsh=bs_load()
    m=load_head(k)[0]
    mask=torch.ones((6,12),dtype=torch.bool)
    counts={'nfe':0}
    def D(v,t):
        counts['nfe']+=len(v)
        return net.predict(v,t)
    def seq(x):return torch.tensor(x.reshape(6,12,-1),dtype=torch.float32)
    rec=[];gains=[];ids=[];exposure=[]
    for rep in range(4):
        z=np.random.default_rng([273120,rep]).standard_normal(X.shape)
        for db in (0,5):
            s=np.full(72,.03)
            for n,shape in zip('WDL',train.shapes()):
                sd=X.std(1)*10**(-db/20)
                noise=z if n=='W' else filt(z,np.sqrt(shape))
                for group,f,force,ii,bins,refs in panel:
                    assert len(ii)==12 and np.all((bins>0)&(bins<1024))
                    power=np.sum((X[ii]-X[ii].mean(1,keepdims=True))**2)
                    def band_energy(v):return 2*np.sum(abs(np.fft.rfft(v,norm='ortho')[:,bins])**2)
                    frac=band_energy(X[ii])/power
                    q=2*shape[bins].sum()/2048
                    sd[ii]*=np.sqrt(frac/q)
                    truth=10*np.log10(frac*power/(2048*q*np.sum(sd[ii]**2)))
                    assert abs(truth-db)<1.e-10
                    actual=10*np.log10(frac*power/band_energy(sd[ii,None]*noise[ii]))
                    exposure.append(dict(db=db,n=n,rep=rep,group=group,signal_fraction=frac,noise_fraction=q,
                                 actual_band_db=actual,nominal_full_db=db-10*np.log10(frac/q),expected_band_db=truth))
                assert (sd>0).all()
                unit=sd[:,None]/.03
                y=X+sd[:,None]*noise
                v=(y/unit).astype('f4').astype(float)
                known=np.broadcast_to(shape,(72,1025)).copy()
                p=D(v,s)
                j=m(seq(v),seq(p),torch.full((6,),.03),seq(known),mask).numpy().reshape(72,2048)
                b=bs(v,p,s,known)
                if n=='W':
                    assert np.array_equal(j,p) and np.array_equal(b,p)
                resp={'raw':y,'P1':p*unit,'BS':b*unit,k:j*unit,
                    'CE4':(p if n=='W' else ce(v,s,known,D,(4,),p)[0]['CE4'])*unit,
                    'Wiener':wiener(v,s,known)*unit}
                for arm,w in resp.items():
                    assert w.shape==X.shape and np.isfinite(w).all()
                    ids.append(dict(spectrum=n,db=db,rep=rep,method=arm,input_hash=sha_bytes(y),wave_hash=sha_bytes(w)))
                    gain=20*np.log10(np.linalg.norm(y-X,axis=1)/np.linalg.norm(w-X,axis=1))
                    for c in range(len(w)):
                        gains.append(dict(spectrum=n,db=db,rep=rep,method=arm,channel=c,sd=sd[c],
                          realized=20*np.log10(X[c].std()/(y[c]-X[c]).std()),gain=gain[c]))
                    rec.extend(dict(spectrum=n,**r) for r in lab.compare('MANDI',panel,w,rep,db,arm))
            print(rep,db,len(rec),counts,flush=True)
    assert counts['nfe']==5184 and len(rec)==1728 and len(gains)==10368
    assert train.weight_hash(net)==TEACHER
    tab(d/'levels.csv',exposure);tab(d/'trials.csv',rec);tab(d/'channels.csv',gains);tab(d/'hashes.csv',ids)
    tab(d/'summary.csv',reduce_rows(rec,False));tab(d/'streams.csv',reduce_rows(rec,True))
    write_ok(d,nfe=counts['nfe'],updates=0,seed=273120,teacher=TEACHER,bs=bsh,chosen=k,
        chosen_eligible=pick['eligible'],chosen_sha=pick['frozen'],sources=source('band.py','band.md','lab_transfer.py','stress.md','confirm.py',
          'calibrator.py','../p1_white_simo_v1/injection.py','../p1_simo_validation_v1/field.py','../../..'+'/scripts/ippt_plscf.py'),
        inputs=lab.old.files,selection=sha(out/'selection'/'OK.json'),groups=[dict(name=r[0],bins=len(r[1]),
          lo=r[1][0],hi=r[1][-1],force_spec_sha=sha_bytes(r[2])) for r in groups])
if __name__=='__main__':main()
