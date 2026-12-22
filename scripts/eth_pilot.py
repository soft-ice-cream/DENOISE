"""Frozen Teacher P on ETH impacts. No added noise or training."""
import os, hashlib, io, json, zipfile, csv
from pathlib import Path
import numpy as np
from scipy import signal

import torch
from teacher_p import load_model, ACCELERATION_SCALE
from teacher_p.model import _inference_context
from teacher_p_multistep import predict
root=Path('outputs/eth_frame/pilot')
def sha(b):return hashlib.sha256(b).hexdigest()
def write(name,rows):
    with (root/(name+'.csv')).open('w') as fp:
        w=csv.DictWriter(fp,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
def ft(x):return np.fft.rfft(x,norm='ortho')
def inv(x):return np.fft.irfft(x,norm='ortho')
def D(x,s):
    with _inference_context(torch.device('cpu')):
        return model(torch.as_tensor(x,dtype=torch.float32),torch.as_tensor(s[:,0],dtype=torch.float32))[-1].numpy()
def trajectory(y,sd,d,eps,arm,D,log=None):
    s0=sd*np.sqrt(d.max(-1,keepdims=True)) if arm in ('C','R') else sd
    r=sd*np.sqrt(d)
    Y=ft(y)
    if arm in ('C','R'):z=y+inv(ft(eps[0])*np.sqrt(np.maximum(0,s0*s0-r*r)))
    elif arm=='W':z=inv(Y/np.sqrt(d))
    else:z=y
    ss=np.linspace(s0,.015,4)
    for step,s in enumerate(ss):
        pred=D(z,s)
        if log is not None:
            power=abs(ft(pred-y))**2
            log.append(np.stack([np.mean(power[:,(freq>=a)&(freq<b)],1) for a,b in [(0,10),(10,100),(100,160),(160,221)]]+[np.mean(r<=s,1)],1))
        if step==3:
            if arm=='W':return inv(ft(pred)*np.sqrt(d))
            if arm=='C':return inv(np.where(r>=s,ft(pred),Y+(r/s)**2*ft(pred-z)))
            return pred
        t=ss[step+1]
        if arm=='C':
            b=np.where(t>=r,s,np.minimum(s,r))
            tau=.5*t*np.sqrt(np.maximum(0,1-(t/b)**2))
            v=np.where(r<s,Y,ft(z))
            X=ft(pred);u=ft(eps[step+1])
            z=inv(np.where(t>=r,Y+np.sqrt(np.maximum(0,t*t-r*r))*u,
                           X+np.sqrt(t*t-tau*tau)/b*(v-X)+tau*u))
        else:
            tau=.5*t*np.sqrt(1-(t/s)**2)
            z=pred+np.sqrt(t*t-tau*tau)/s*(z-pred)+tau*eps[step+1]


# Locate impact members by the central directory, verify all read payloads with ZipFile CRC.
import urllib.request as req
import io,os,zipfile,json,hashlib,csv,re
from pathlib import Path
import scipy.io as sio
import numpy as np
import h5py
dest=Path('outputs/eth_frame')
dest.mkdir(exist_ok=True,parents=True)
tmp=Path(os.environ['RUNNER_TEMP'])/'eth-data'
tmp.mkdir(exist_ok=True)
p=tmp/'LabStructure_DynamicTestData.zip'
def span(start,end):
    url='https://zenodo.org/api/records/15516419/files/LabStructure_DynamicTestData.zip/content'
    with req.urlopen(req.Request(url,headers={'Range':f'bytes={start}-{end-1}'}),timeout=260) as r:
        print(r.status,r.headers.get('Content-Range'),flush=True)
        assert r.status==206 and r.headers.get('Content-Range')==f'bytes {start}-{end-1}/497238336'
        body=r.read()
        assert len(body)==end-start
        return body
if p.exists() and hashlib.md5(p.read_bytes()).hexdigest()=='1058d5c7cb370d0b9139ece36929ca0b':
    arc=zipfile.ZipFile(p)
    origin='verified full ZIP'
else:
    base=497238336-65536
    tail=span(base,497238336)
    q=tmp/'partial.zip'
    with q.open('wb') as h:
        h.seek(base);h.write(tail)
    z=zipfile.ZipFile(q)
    entries=z.infolist()
    end=max(entries[i+1].header_offset for i,k in enumerate(entries) if 'Phase1of2_Impacts/' in k.filename and not k.is_dir())
    z.close()
    print('Impact members span',end,flush=True)
    assert end<100000000
    with q.open('r+b') as h:h.write(span(0,end))
    arc=zipfile.ZipFile(q)
    origin='range read with individual CRCs'

torch.set_num_threads(1)
assert sha(Path('teacher_p_multistep/sampler.py').read_bytes())=='b3b36eb9234a0469f6ed19d66172f75daeabb7d5dfd0fb706a594dd102584f28'
model=load_model('cpu')
screen=list(csv.DictReader((dest/'impact_events.csv').open()))
source={int(r['test']):r for r in csv.DictReader((dest/'impact_files.csv').open()) if int(r['test']) in (26,9,15)}
cases=[(26,4),(9,3),(15,5)]
bank={};signals=[];betas=[];psds=[];chrows=[];hitrows=[];qc=[]
for i,(n,h) in enumerate(cases):
    pref='LabStructure_DynamicTestData/Phase1of2_Impacts/Test-'+str(n)
    b=arc.read(pref+'.mat')
    assert sha(b)==source[n]['sha256'] and sha(arc.read(pref+'_Impacts.txt'))==source[n]['txt_sha256']
    z=sio.loadmat(io.BytesIO(b),simplify_cells=True)
    Y=np.stack([z['Data1_'+c] for c in 'ABCDEF'])
    force=z['Data1_HAMMER']
    assert z['Sample_rate']==100 and z['Data1_Ave_Count']==8
    sel=[r for r in screen if int(r['test'])==n and r['stable_ch']=='6' and r['secondary_count']=='0']
    order=[h]+[int(r['hit']) for r in sel if int(r['hit'])!=h]
    assert order[1:]==[[2,5,7,8],[2,5,7,8],[2,3,4,6,8]][i]
    Ys=[];Fs=[];Fs_full=[]
    for j in order:
        row=next(r for r in sel if int(r['hit'])==j)
        peak=int(row['sample'])
        assert abs(abs(force[peak]-np.median(force))-float(row['force_peak']))<1.e-10
        P=Y[:,peak-825:peak-25]
        sd=P.std(1);assert sd.min()>0
        U=Y[:,peak-10:peak+3190]-P.mean(1,keepdims=True)
        Fl=force[peak-10:peak+3190]-np.median(force[peak-825:peak-25])
        F=Fl.copy();F[31:]=0
        assert len(F)==3200 and abs(F).argmax()==10
        Ys.append(U);Fs.append(F);Fs_full.append(Fl)
        db=20*np.log10(Y[:,peak:peak+400].std(1)/sd)
        assert abs(np.median(db)-float(row['pre8_med']))<1.e-6
        qc.append(dict(test=n,hit=j,role='test' if h==j else 'ref',peak=peak,force=abs(F[10]),db_screen=np.median(db),
                       tail4_vs_bg=np.median(U[:,350:400].std(1)/sd),tail32_vs_bg=np.median(U[:,-400:].std(1)/sd),rho=np.median(abs(np.corrcoef(P)[np.triu_indices(6,1)]))))
        if h!=j:continue
        U4=U[:,:400]
        Uup=signal.resample(U4,2048,axis=1)
        Fu=signal.resample(F[:400],2048)
        back=signal.resample(Fu,400)
        ur=signal.resample(Uup,400,axis=1)
        assert np.allclose(back,F[:400],atol=1e-12) and np.allclose(ur,U4,atol=1e-12)
        def band(x):return np.fft.rfft(x)[...,8:161]/x.shape[-1]
        fft_err=max(np.linalg.norm(band(z1)-band(z0))/np.linalg.norm(band(z0)) for z0,z1 in ((U4,Uup),(F[:400],Fu)))
        assert fft_err<1e-10
        fre,d=signal.welch(P,fs=100,nperseg=200,noverlap=100,window='hann',axis=1)
        ff=np.arange(1025)*.25
        diag=np.stack([np.interp(ff,fre,v,right=0.) for v in d])
        diag/=np.average(diag,axis=1,weights=np.r_[1.,np.full(1023,2.),1.])[:,None]
        psds.append(diag);signals.append(Uup);betas.append(sd)
        bank['bg'+str(n)]=P
        hitrows.append(dict(test=n,hit=h,direction=row['direction'],nodes='29|'+row['rover1']+'|'+row['rover2'],refs='|'.join(map(str,order[1:])),med_db=np.median(db),fourier_error=fft_err,
            max_force_error=max(abs(back-F[:400])),max_y_error=abs(ur-U4).max(),max_sigma_PC=.03*np.sqrt(diag.max())))
        for ch in range(6):
            chrows.append(dict(test=n,hit=h,channel='ABCDEF'[ch],ratio=db[ch],sd=sd[ch],sigma_SI=sd[ch]/ACCELERATION_SCALE,lag1=np.corrcoef(P[ch,1:],P[ch,:-1])[0,1]))
    bank['order'+str(n)]=order;bank['Y'+str(n)]=np.stack(Ys);bank['F'+str(n)]=np.stack(Fs);bank['Ffull'+str(n)]=np.stack(Fs_full)
write('quality',qc)
Y=np.array(signals);noise=np.array(betas)
print('shapes',Y.shape,'sigma physical',noise.min()/ACCELERATION_SCALE,noise.max()/ACCELERATION_SCALE)
assert np.max(noise/ACCELERATION_SCALE)<.003
assert np.array_equal(predict(model,(Y/ACCELERATION_SCALE).reshape(-1,2048),noise.ravel()/ACCELERATION_SCALE),(Y/ACCELERATION_SCALE).reshape(-1,2048).astype('f4'))
scale=noise[:,:,None]/.03
x=(Y/scale).astype('f4')
out=dict(raw=Y)
out['P1']=model.predict(x.reshape(-1,2048),.03).reshape(x.shape)*scale
P4=[];PC=[]
for i,xx in enumerate(x):
    index=1551600+i
    p,nfe=predict(model,xx,.03,rng_index=index,return_nfe=True)
    assert np.all(nfe==16)
    P4.append(p)
    def colored(Di):
        assert np.sqrt(Di.max())*.03<1
        a=[]
        for draw in range(4):
            e=np.random.default_rng(np.random.SeedSequence([202601,index,draw])).standard_normal((3,len(xx),2048),dtype='f4')
            e0=np.random.default_rng(np.random.SeedSequence([20261222,index,draw])).standard_normal((1,len(xx),2048),dtype='f4')
            a.append(trajectory(xx.astype(float),np.full((len(xx),1),.03),Di,np.concatenate([e0,e]),'C',D))
        return np.mean(a,axis=0)
    if not i:
        white_limit=np.linalg.norm(colored(np.ones_like(psds[i]))-p)/np.linalg.norm(p)
        assert white_limit<1.e-4,white_limit
    PC.append(colored(psds[i]))
    print(i,hitrows[i],flush=True)
out['P4']=np.array(P4)*scale
out['PC']=np.array(PC)*scale
for m,val in out.items():
    assert np.isfinite(val).all()
    for row,diff in zip(chrows,(np.linalg.norm(val-Y,axis=2)/np.linalg.norm(Y,axis=2)).ravel()):row[m+'_change']=diff
write('impacts',hitrows);write('channels',chrows)

p=root/'measurements.npz'
np.savez_compressed(p,**bank,**out,sd=noise,d=psds)
(root/'source.json').write_text(json.dumps(dict(source=source,archive=origin,cases=cases,sha=sha(p.read_bytes()),raw_shape=Y.shape,model=json.loads(Path('teacher_p/manifest.json').read_text()),index0=1551600,white_limit=white_limit,checks={t:sha((root.parent/t).read_bytes()) for t in ['impact_files.csv','impact_events.csv']}),indent=2))
print('Cache OK',p.stat().st_size,white_limit)
