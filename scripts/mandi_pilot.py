"""Frozen Teacher P on actual IIT Mandi impacts. No added noise or training."""
import os, hashlib, io, json, zipfile, csv
from pathlib import Path
import numpy as np
from scipy import signal
from openpyxl import load_workbook
import requests, torch
from teacher_p import load_model, ACCELERATION_SCALE
from teacher_p.model import _inference_context
from teacher_p_multistep import predict
root=Path('outputs/mandi/pilot')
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


fs=500
torch.set_num_threads(1)
assert sha(Path('teacher_p_multistep/sampler.py').read_bytes())=='b3b36eb9234a0469f6ed19d66172f75daeabb7d5dfd0fb706a594dd102584f28'
model=load_model('cpu')
names=['Damaged_type3/reduc_position1_27th_jan.xlsx','Damaged_type1/heavy_position1_28th_jan.xlsx']
source={r['source']:r for r in csv.DictReader((root.parent/'inventory.csv').open()) if r['source'] in names}
url="https://data.mendeley.com/public-api/zip/bxmd7c78zf/download/4"
tmp=Path(os.environ["RUNNER_TEMP"])/'mandi.zip'
import subprocess
subprocess.run(['curl','--fail','-sS','-L','--max-time','360','--retry','2',url,'-o',str(tmp)],check=True)
arc=zipfile.ZipFile(tmp)
M=[]; signals=[];forces=[];uncut=[]; hitrows=[];chrows=[];betas=[];psds=[];bg=[];cors=[];checks=[]
for gid,name in enumerate(names):
    print('Reading',name,flush=True)
    b=arc.read(next(t for t in arc.namelist() if t.endswith('/'+name)))
    assert sha(b)==source[name]['sha']
    tab=load_workbook(io.BytesIO(b),read_only=True,data_only=True)['Data1'].values
    cols=next(tab);units=next(tab)
    y=np.array(list(tab),dtype=float)
    ix=[cols.index('A'+str(i)) for i in range(1,13)]
    k=cols.index('F')
    assert units[k]=='N' and all(units[i]=='g' for i in ix)
    assert np.max(abs(np.diff(y[:,0])-1/fs))<.0001
    u=y[:,ix].T*9.80665
    force=y[:,k]
    peaks=np.rint(fs*np.array(source[name]['times'].split('|'),float)).astype(int)
    assert len(peaks)==3 and np.diff(peaks).min()>fs*7
    for h,j in enumerate(peaks):
        row=dict(file=name,hit=h+1,time_s=j/fs)
        pre=slice(j-1125,j-125)
        seg=slice(j-20,j+1980)
        P=u[:,pre]
        U=u[:,seg]-P.mean(1,keepdims=True)
        full=force[seg]-np.median(force[pre])
        F=full.copy()
        F[:5]=0; F[46:]=0 # fixed force gate from -30 to +50 ms, no response taper
        assert abs(F).argmax()==20 and len(full)==U.shape[-1]==2000
        # Same periodic band-limited map for input force and every acceleration.
        U1=signal.resample(U,2048,axis=1)
        F1=signal.resample(F,2048)
        err=max(float(np.max(abs(np.fft.rfft(u1)[...,:880]*2000/2048-np.fft.rfft(u0)[...,:880]))/np.max(abs(np.fft.rfft(u0)))) for u1,u0 in [(U1,U),(F1,F)])
        assert err<1e-10
        U1=np.ascontiguousarray(U1)
        P=P-P.mean(1,keepdims=True)
        sd=P.std(1)
        assert (sd>0).all()
        fre,d=signal.welch(P,fs=fs,nperseg=250,noverlap=125,window='hann',axis=1,detrend='constant')
        # 7 overlapping periodograms. These are short-window estimates only.
        reps=np.stack([np.interp(np.arange(1025)/4,fre,d0) for d0 in d])
        reps[:,1001:]=0
        reps/=np.average(reps,axis=1,weights=np.r_[1.,np.full(1023,2.),1.])[:,None]
        xcorr=np.corrcoef(P)
        co=abs(xcorr[np.triu_indices(12,1)])
        cors.append(xcorr);bg.append(P);betas.append(sd);psds.append(reps)
        signals.append(U1);forces.append(F1);uncut.append(signal.resample(full,2048))
        pk=abs(F[20]);second=max(abs(full[46:]))
        imp=signal.find_peaks(abs(full),height=.15*pk,distance=5)[0]
        hitrows.append(dict(**row,peak_N=pk,force_sigma_N=force[pre].std(),secondary_force_ratio=second/pk,n_force_peaks15=len(imp),force_peaks_ms='|'.join(map(str,(imp-20)*2)),bg_corr_med=np.median(co),bg_corr_max=max(co),bg_std_med_g=np.median(sd)/9.80665,ratio_db=np.median(20*np.log10(U.std(1)/sd)),tail_over_bg=np.median(U[:,-250:].std(1)/sd),resample_error=err))
        for a in range(12):
            l=10*np.log10(max(1e-20,d[a,(fre>=2)&(fre<=30)].mean())/max(1e-20,d[a,(fre>=80)&(fre<=200)].mean()))
            chrows.append(dict(**row,channel='A'+str(a+1),background_ms2=sd[a],sd_ratio_dB=20*np.log10(P[a,:500].std()/P[a,500:].std()),lag1=np.corrcoef(P[a,1:],P[a,:-1])[0,1],low_high_psd_db=l,psd_flatness=np.exp(np.log(d[a,1:]+1e-30).mean())/d[a,1:].mean(),response_bg_dB=20*np.log10(U[a].std()/sd[a]),sigma_native=sd[a]/ACCELERATION_SCALE))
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
    index=351000+i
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
np.savez_compressed(p,**out,force=forces,full_force=uncut,pre=bg,sd=noise,d=psds,corr=cors)
(root/'source.json').write_text(json.dumps(dict(source=source,url=url,sha=sha(p.read_bytes()),raw_shape=Y.shape,model=json.loads(Path('teacher_p/manifest.json').read_text()),index0=351000,white_limit=white_limit,ids=names),indent=2))
print('Cache OK',p.stat().st_size,white_limit)
