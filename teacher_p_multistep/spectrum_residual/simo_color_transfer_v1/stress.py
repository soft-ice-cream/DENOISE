"""Additional fixed SD/PSD and spatial perturbations, separate from main confirmation."""
from confirm import locked
from panel import *
from views import history
from physical import physical
from scipy.ndimage import gaussian_filter1d
from calibrator import gate

def removed(begin,end):
    pairs=[];skipped=[]
    for i in range(begin,end):
        try:v=physical(5,i,273105)
        except AssertionError as e:
            if e.args!=(f'273105-5-{i:03}',):raise
            skipped.append(dict(draw=i,reason='no isolated mode'))
            continue
        x,p=v
        f=np.asarray(p['fd_hz'])
        k=p['hidden_index']
        assert np.all(np.abs(np.delete(f,k)-f[k])>2.)
        mask=rd.setup(*(a*p['impulse'] for a in mech.acquisition()[7:9]))['mask']
        if not rd.eligible(f,mask,'full')[k]:
            skipped.append(dict(draw=i,reason='force support'))
            continue
        pairs.append((x,p))
    x,ps=zip(*pairs)
    check_ids(ps,history())
    return np.vstack(x).astype(float),list(ps),np.cumsum([0]+[len(a) for a in x]),skipped

def draws(ps,split,idx):
    return [np.random.default_rng([273118,split,p['stratum'],p['draw'],idx]).standard_normal((1 if idx==1 else len(p['nodes']),N)) for p in ps]

def estimate(ps,ix,s,g,no):
    results={}
    raw=[]
    for p,j in zip(ps,ix[:-1]):
        quiet=np.random.default_rng([273118,273104,p['stratum'],p['draw'],2,no]).standard_normal((8,len(p['nodes']),N))
        quiet=filt(quiet,np.sqrt(g))*s[j]
        raw.append(abs(np.fft.rfft(quiet,norm='ortho'))**2)
    for n in ([8] if no==0 else [1,8]):
        pow=gaussian_filter1d(np.stack([r[:n].mean((0,1)) for r in raw]),2.,axis=-1,mode='reflect')
        sd=np.sqrt(avg(pow))
        d=pow/sd[:,None]**2
        assert (d>0).all() and np.allclose(avg(d),1.)
        results[n]=np.repeat(sd,np.diff(ix)),np.repeat(d,np.diff(ix),axis=0)
    return results

@torch.inference_mode()
def run(tag):
    target=out/tag;net=init();q=int(tag[1:])
    pick,old,fit=locked()
    k=pick['candidate']
    heads={k:load_head(k)[0]}
    bs,bsh=bs_load()
    x,ps,ix=new_panel(4*q,4*(q+1),273104)
    xn,pn,inull,skip=removed(16*q,16*(q+1))
    assert len(ps)==16 and len(pn)+len(skip)==16 and len(x)==44
    check_ids(ps+pn,old)
    meta=[];events=[];nfe=0;digests={}
    W,D,L=train.shapes()
    freq=np.arange(1025)/4.
    comb=D+20*sum(np.exp(-np.log(2)*((freq-f0)/.75)**2) for f0 in (50,100,150))
    comb=comb/avg(comb)
    for cx,pp,ii,split in [(x,ps,ix,273104),(xn,pn,inull,273105)]:
        w={}
        sf=amplitudes(cx,ii,0)
        innov=np.vstack(draws(pp,split,0))
        cs=np.repeat(np.vstack(draws(pp,split,1)),np.diff(ii),axis=0)
        corr=(innov+cs)/np.sqrt(2.)
        keys=[('W',W),('D',D),('L',L)]
        if split==273104:keys+=[('COMB',comb),('Lcorr',L)]
        for idx,(ns,g) in enumerate(keys):
            y=cx+sf[:,None]*filt(corr if ns=='Lcorr' else innov,np.sqrt(g))
            supplied={0:(sf,np.broadcast_to(g,(len(cx),1025)))}
            if idx<3 and split==273104:supplied.update(estimate(pp,ii,sf,g,idx))
            for n,(sd,d) in supplied.items():
                name=ns if not n else ns+str(n)
                v,cost=predict_many(net,y,sd,d,ii,heads,bs,doce=(idx!=0 or n>0))
                if not n and idx==0:v['CE4']=v['U']
                nfe+=cost
                assert set(v)=={'raw','U','P1','BS','Wiener','CE4',k}
                if n:assert np.array_equal(w[ns,'raw'],v['raw'])
                w.update({(name,h):b for h,b in v.items()})
                digests[f'{split}_{name}']={h:sha_bytes(b) for h,b in v.items()}
                sg=gate(torch.tensor(d[ii[:-1]],dtype=torch.float32)).numpy()
                for r,p,i,j in zip(sg,pp,ii,ii[1:]):
                    er=10*np.log10(d[i]/g)
                    meta.append(dict(id=p['id'],case=name,true_spectrum=ns,segments=n,
                        sd=sf[i],supplied=sd[i],supplied_active=int(noise_domain(sd)[i]),gate=r,
                        abs_sd_fraction=abs(sd[i]/sf[i]-1),rms_db=np.sqrt(avg(er**2)),
                        hash_response=sha_bytes(y[i:j]),hash_psd=sha_bytes(d[i]),
                        spectral_max=np.max(g),spectral_min=np.min(g)))
                if not q:print(split,name,nfe,flush=True)
        events+=scorepack(pp,cx,sf,ii,w,0)
    # The records table always displays the true injected SD. Information available to each algorithm is in inputs.csv.
    save(target/'parents.json',ps+pn);save(target/'skipped.json',skip)
    save(target/'digests.json',digests);tab(target/'inputs.csv',meta)
    z=log_rec(target,events)
    assert len(z)==7*(10*len(ps)+3*len(pn)) and train.weight_hash(net)==TEACHER
    assert nfe==len(x)*37+len(xn)*9
    write_ok(target,nfe=nfe,updates=0,seed=273118,chosen=k,teacher=TEACHER,bs=bsh,
       selection=sha(out/'selection'/'OK.json'),fit=fit,positive=len(ps),null=len(pn),omitted=skip,
       source=save_source('stress.md','stress.py','panel.py','confirm.py','calibrator.py','assemble.py'))
if __name__=='__main__':run(sys.argv[1])
