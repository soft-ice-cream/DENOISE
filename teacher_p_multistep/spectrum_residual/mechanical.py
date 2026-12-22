"""Portable frozen acceleration generator, extracted from batch1/2, PV1 laws and covariance_pilot."""
import math, hashlib
from functools import lru_cache
from collections import Counter
from types import SimpleNamespace
import numpy as np
from scipy.signal import kaiserord,firwin,fftconvolve
from pathlib import Path
import json

ROOT=2026122117
N=2048
FS=512
FREQ=np.fft.rfftfreq(N,1/FS)
HIGH=32768
SCALE=69332.40595134764
CONTACT=.004
G=1022.0828063074888
TEMPLATES=[{"mode_count":1,"natural_frequencies_hz":[30],"damping_ratios":[0.006],"quadrature_std_raw":[1],"residual_std_raw":0.025},{"mode_count":1,"natural_frequencies_hz":[30],"damping_ratios":[0.024],"quadrature_std_raw":[1],"residual_std_raw":0.025},{"mode_count":2,"natural_frequencies_hz":[30,84],"damping_ratios":[0.006,0.012],"quadrature_std_raw":[1,0.055],"residual_std_raw":0.025},{"mode_count":2,"natural_frequencies_hz":[30,84],"damping_ratios":[0.006,0.012],"quadrature_std_raw":[1,0.55],"residual_std_raw":0.025},{"mode_count":2,"natural_frequencies_hz":[60,62],"damping_ratios":[0.008,0.009],"quadrature_std_raw":[1,0.8],"residual_std_raw":0.03},{"mode_count":2,"natural_frequencies_hz":[60,62],"damping_ratios":[0.024,0.026],"quadrature_std_raw":[1,0.8],"residual_std_raw":0.03},{"mode_count":3,"natural_frequencies_hz":[60,62,140],"damping_ratios":[0.008,0.009,0.012],"quadrature_std_raw":[1,0.8,0.035],"residual_std_raw":0.03},{"mode_count":3,"natural_frequencies_hz":[22,70,150],"damping_ratios":[0.012,0.008,0.006],"quadrature_std_raw":[1,0.6,0.3],"residual_std_raw":0.02},{"mode_count":3,"natural_frequencies_hz":[22,70,150],"damping_ratios":[0.012,0.008,0.006],"quadrature_std_raw":[1,0.6,0.3],"residual_std_raw":0.06},{"mode_count":4,"natural_frequencies_hz":[25,48,94,170],"damping_ratios":[0.008,0.012,0.01,0.005],"quadrature_std_raw":[1,0.65,0.4,0.2],"residual_std_raw":0.025},{"mode_count":4,"natural_frequencies_hz":[25,48,50,170],"damping_ratios":[0.008,0.012,0.013,0.005],"quadrature_std_raw":[1,0.65,0.05,0.2],"residual_std_raw":0.025},{"mode_count":5,"natural_frequencies_hz":[18,40,75,115,185],"damping_ratios":[0.015,0.012,0.009,0.006,0.004],"quadrature_std_raw":[1,0.75,0.5,0.3,0.15],"residual_std_raw":0.035},{"mode_count":6,"natural_frequencies_hz":[18,40,75,115,117,185],"damping_ratios":[0.015,0.012,0.009,0.006,0.007,0.004],"quadrature_std_raw":[1,0.75,0.5,0.3,0.025,0.15],"residual_std_raw":0.035},{"mode_count":1,"natural_frequencies_hz":[95],"damping_ratios":[0.004],"quadrature_std_raw":[0.8],"residual_std_raw":0.02},{"mode_count":2,"natural_frequencies_hz":[95,97],"damping_ratios":[0.004,0.005],"quadrature_std_raw":[0.8,0.08],"residual_std_raw":0.02},{"mode_count":2,"natural_frequencies_hz":[40,120],"damping_ratios":[0.01,0.01],"quadrature_std_raw":[0.8,0.65],"residual_std_raw":0.06}]
BASELINE=[{"i":"dev-1-00","h":"9fb5332c604f151fb0eeea4f6b6dd395d57ed259fc611aafe68b8358ef0cd2c5","f":[193.98236421279756],"y":[0.2549212872982025,-0.5453227162361145,0.3545388877391815,-0.23000842332839966,0.14887431263923645,-0.09611865133047104,0.06188851594924927,-0.03972956910729408,0.025420643389225006,-0.016205845400691032,0.010289224795997143,-0.00650271400809288,0.004088211338967085,-0.002554814564064145,0.001585426740348339,-0.0009757689549587667]},{"i":"dev-2-01","h":"3d8c0b422bedda7380c1a38d8248823775cabb33207df6fb53d1f9d219714ee3","f":[22.344533495774932,70.52200424430626,149.7749234861221],"y":[-0.12122221291065216,0.7362895607948303,-0.3538476526737213,0.27161356806755066,-0.18069295585155487,0.08660154044628143,-0.015992775559425354,-0.022459182888269424,0.03408680483698845,-0.02952728420495987,0.01867499016225338,-0.00806752685457468,0.0007034699083305895,0.0029684193432331085,-0.0038253189995884895,0.003106689313426614]},{"i":"dev-3-08","h":"b07ab845dfa8fd98d8bbaa02faa246121ccf98b040949e1379850b3d86e61ccb","f":[78.93047978978234,146.55372015037233,177.40880377433726,180.4093634280794,208.0572681283564],"y":[0.021324407309293747,0.07500723004341125,-0.049629464745521545,-0.06660507619380951,0.012773226015269756,-0.02278231270611286,-0.009813259355723858,0.0008898325031623244,-0.005769889336079359,-0.0009665077668614686,-0.0003042981552425772,-0.0011739202309399843,-0.00004143497426412068,-0.00017623452004045248,-0.00020142579160165042,0.00000741516487323679]},{"i":"dev-4-00","h":"07260492a762eb99f46bfb5c7b14dd2649f8e333156a07e77d3cc63d2c299bf0","f":[19.813826036900444,21.703742129765367,86.61909729114369,102.82025024291319,116.31260589668639,118.1382718701007,137.89839298469406],"y":[-0.029990393668413162,0.17787915468215942,0.4317444860935211,-0.12376487255096436,-0.05202610418200493,0.045829951763153076,0.00047106691636145115,-0.010355016216635704,0.002443550620228052,0.0019327944610267878,-0.001096629654057324,-0.00020517397206276655,0.00033643905771896243,-0.00004079091377207078,-0.00007438774628099054,0.00003139900945825502]}]

class Law:
    version='continuous_modal_local_v1'
    def __init__(self,c):
        self.pars=TEMPLATES
        self.f0=np.zeros((16,6));self.z0=self.f0.copy();self.b0=self.f0.copy();self.m=np.array([p['mode_count'] for p in self.pars])
        self.r0=np.array([p['residual_std_raw'] for p in self.pars])
        for k,p in enumerate(self.pars):
            n=self.m[k];self.f0[k,:n]=p['natural_frequencies_hz'];self.z0[k,:n]=p['damping_ratios'];self.b0[k,:n]=p['quadrature_std_raw']
    def theta(self,rng,count,ids=None):
        ids=rng.integers(0,16,count) if ids is None else np.asarray(ids,dtype=np.int64)
        # Each active latent independent Uniform[-1,1]. Unused padded draws have no physical effect.
        z=rng.uniform(-1,1,(count,19));f=np.zeros((count,6));zeta=f.copy();b=f.copy();mask=np.arange(6)[None,:]<self.m[ids,None]
        f[:,0]=self.f0[ids,0]*1.05**z[:,0]
        for i in range(1,6):f[:,i]=f[:,i-1]+(self.f0[ids,i]-self.f0[ids,i-1])*1.10**z[:,i]
        f=np.where(mask,f,0);zeta=np.where(mask,self.z0[ids]*1.25**z[:,6:12],0);b=np.where(mask,self.b0[ids]*1.25**z[:,12:18],0)
        rho=self.r0[ids]*1.10**z[:,18]
        assert np.all(f[mask]>0) and np.all(f[mask]<.45*512) and np.all((zeta[mask]>0)&(zeta[mask]<1)) and np.all(b[mask]>0) and np.all(rho>0)
        for j in range(1,6):assert np.all((f[:,j]-f[:,j-1])[mask[:,j]]>0)
        return {'anchor_template_id':ids,'z':z,'f':f,'zeta':zeta,'b':b,'rho':rho,'mode_count':self.m[ids]}

LocalLaw=Law
PROB=np.array([.1875,.375,.1875,.125,.0625,.0625])

class GlobalLaw(LocalLaw):
    def __init__(self,c):self.scale=c['meta']['scale'];self.attempts=0;self.rejections=0;self.branch_counts=np.zeros(2,dtype=np.int64)
    def theta(self,rng,count):
        m=rng.choice(np.arange(1,7),count,p=PROB);f=np.zeros((count,6));z=f.copy();b=f.copy();rho=np.empty(count)
        branch=np.zeros(count,dtype=np.int64);anchor=np.zeros(count,dtype=np.int64);attempts=np.zeros(count,dtype=np.int64)
        for i,n in enumerate(m):
            near=bool(n>=2 and rng.random()<.25);branch[i]=int(near);self.branch_counts[int(near)]+=1
            for attempt in range(1,10001):
                if near:
                    low=rng.uniform(10,220);gap=rng.uniform(1,4);freq=np.sort(np.r_[low,low+gap,rng.uniform(10,220,n-2)])
                else:freq=np.sort(rng.uniform(10,220,n))
                self.attempts+=1
                if freq[-1]<=220 and np.all(np.diff(freq)>=1):break
                self.rejections+=1
            else:raise RuntimeError('Global frequency rejection exceeded10000 attempts; law unchanged')
            attempts[i]=attempt;f[i,:n]=freq;z[i,:n]=np.exp(rng.uniform(np.log(.001),np.log(.05),n))
            amp=float(np.exp(rng.uniform(np.log(.6),np.log(1.5))));a=int(rng.integers(n));anchor[i]=a
            relative=np.ones(n);mask=np.arange(n)!=a;relative[mask]=np.exp(rng.uniform(np.log(.015),0,int(mask.sum())))
            b[i,:n]=amp*relative;rho[i]=np.exp(rng.uniform(np.log(.015),np.log(.10)))
        return {'anchor_template_id':np.full(count,-1,dtype=np.int64),'f':f,'zeta':z,'b':b,'rho':rho,'mode_count':m,
                'near_pair_branch':branch,'amplitude_anchor':anchor,'frequency_attempts':attempts}


def make_theta(rng, n, kind, law):
    if kind not in ('highcount', 'nearfreq'):
        return law.theta(rng, n)
    rows=[]
    for i in range(n):
        if kind == 'highcount':
            m=int(rng.integers(7,11))
            for _ in range(10000):
                f=np.sort(rng.uniform(10,220,m))
                if np.min(np.diff(f))>=1:break
            else: raise RuntimeError('frequency rejection exhausted')
            z=np.exp(rng.uniform(math.log(.001),math.log(.05),m))
        else:
            m=int(rng.integers(2,5));f0=float(rng.uniform(20,160))
            gap=float([.25,.5,1.,2.][i%4]);pair=[f0,f0+gap]
            rest=[]
            while len(rest)<m-2:
                a=float(rng.uniform(10,220))
                if min(abs(a-b) for b in pair+rest)>6:rest.append(a)
            f=np.sort(np.array(pair+rest));z=np.exp(rng.uniform(math.log(.001),math.log(.025),m))
        rows.append({'source':kind,'m':m,'f':f,'zeta':z,'latent':{'purpose':kind}})
    return rows


def drawJ(r,n):return np.where(r.random(n)<.5,-1.,1.)*np.exp(r.uniform(np.log(.7),np.log(1.3),n))

def state(p,t,d,onset):
    age=np.maximum(t-onset,0.)
    b=np.minimum(age,d)
    w=np.pi/d
    pp=p[:,None]
    ip=1j*w-pp
    im=-1j*w-pp
    return w/(4j)*np.exp(pp*age)*(np.expm1(ip*b)/ip-np.expm1(im*b)/im)


def force(t,d,onset):
    phase=(t-onset)/d
    return np.pi/(2*d)*np.sin(np.pi*np.clip(phase,0,1))*((phase>=0)&(phase<=1))


def pulses(hammer):
    if hammer=="double": return ((.004,0.,1/1.65),(.004,.012,.65/1.65))
    return ((.012 if hammer=="soft" else .004,0.,1.),)


@lru_cache(None)
def filt(fs,high):
    size,beta=kaiserord(80,fs*(36/512)/(high/2))
    return firwin(size|1,fs*238/512,window=("kaiser",beta),fs=high)


@lru_cache(None)
def layout(fs,high,hammer):
    fir=filt(fs,high);delay=len(fir)//2
    stride=high//fs
    first=int(np.ceil(fs*(max(d+s for d,s,_ in pulses(hammer))+delay/high)))
    pre=int(np.ceil(delay/stride))
    hi=np.arange(-pre*stride-delay,(first-1)*stride+delay+1)/high
    lags=(np.arange(len(fir))-delay)/high
    drives=sum(w*force(hi,d,t0) for d,t0,w in pulses(hammer))
    measured=np.minimum(drives,.6*np.pi/(2*.004)) if hammer=="clipped" else drives
    def native(h):
        return fftconvolve(h,fir,mode="valid")[::stride]
    return fir,stride,first,pre,hi,lags,drives,native(drives),native(measured)



def force_spectrum(force,pre):
    joined=np.asarray(force,dtype=float).copy()
    if len(pre):joined[-len(pre):]+=pre
    return np.fft.rfft(joined)



def rms(x, axis=None):
    return np.sqrt(np.mean(np.asarray(x, dtype=np.float64)**2, axis=axis))


def relative(x, y):
    return float(np.linalg.norm(x-y)/max(np.linalg.norm(y), np.finfo(float).tiny))



def poles(K, C, mass, drive, sensor):
    """Modes in mass-weighted coordinates. Output normalized using the frozen scale."""
    n = len(K)
    A = np.block([[np.zeros_like(K), np.eye(n)], [-K, -C]])
    vals, V = np.linalg.eig(A)
    ids = np.flatnonzero(vals.imag > 0)
    if len(ids) != n or np.any(vals.real >= 0):
        return None
    ids = ids[np.argsort(vals.imag[ids])]
    b = np.eye(n)[drive]/np.sqrt(mass[drive])
    c = np.eye(n)[sensor]/np.sqrt(mass[sensor])*(G/SCALE)
    R = ((c @ V[:n])*np.linalg.solve(V, np.r_[np.zeros(n), b]))[ids]
    shape = V[:n, ids]
    shape /= np.linalg.norm(shape, axis=0)
    p = vals[ids]
    return {"pole": p, "rx": R, "shape": shape, "mpc": abs(np.sum(shape**2, axis=0))**2,
            "direct": float(c @ b), "b": b, "c": c, "A": A,
            "fd": p.imag/(2*np.pi), "zeta": -p.real/abs(p)}


def isolated_peaks(q):
    # Used only for physical enrollment and independent scoring.
    p = q["pole"]
    w = 2j*np.pi*q["fd"][:, None]
    part = p**2*q["rx"]
    return abs(part/(w-p)+part.conj()/(w-p.conj())).diagonal()


def transfer(d, f=FREQ):
    s = 2j*np.pi*f[None, :]
    p = d["pole"][:, None]
    r = p**2*d["rx"][:, None]
    return d["direct"]+(r/(s-p) + r.conj()/(s-p.conj())).sum(axis=0)


@lru_cache(None)
def acquisition(high=HIGH):
    fir, stride, first, pre, early, lags, force_high, _, force_native = layout(FS, high, "hard")
    unit = np.pad(force_native[pre:], (0, N-first))
    keep = force_native[:pre]
    spectrum = force_spectrum(unit, keep)
    passband = abs(np.fft.rfft(fir, high*4)[:len(FREQ)]) >= 10**(-.5/20.)
    return fir, stride, first, pre, early, lags, force_high, unit, keep, spectrum, passband


def filtered_states(p, high=HIGH):
    """State convolution of the unit pulse, including acquisition and the entire tail."""
    fir, stride, first, pre, early, lags, _, _, _, _, _ = acquisition(high)
    z = state(p, early, CONTACT, 0.)
    front = fftconvolve(z, fir[None, :], mode="valid", axes=-1)[:, pre*stride::stride]
    transfer = np.exp(p[:, None]*lags) @ fir
    t = np.arange(first, N)/FS
    tail = transfer[:, None]*state(p, t, CONTACT, 0.)
    return np.concatenate((front, tail), axis=1)


def response(d, impulse, high=HIGH):
    p = d["pole"]
    cols = filtered_states(p, high)
    unit = acquisition(high)[7]
    return impulse*(2*np.real((p**2*d["rx"]) @ cols) + d["direct"]*unit)



def serialize_modes(d, mode_ids):
    return dict(fd_hz=d["fd"].tolist(), alpha=(-d["pole"].real).tolist(),
                zeta=d["zeta"].tolist(), mpc=d["mpc"].tolist(), parent_mode_ids=mode_ids.tolist(),
                residue=np.c_[d["rx"].real, d["rx"].imag].tolist(),
                shape_real=d["shape"].real.tolist(), shape_imag=d["shape"].imag.tolist(),
                direct_normalized=d["direct"], isolated_h_peak=isolated_peaks(d).tolist())


def as_latent(draw, i):
    return {key: np.asarray(v[i]).tolist() for key, v in draw.items()}



def in_stratum(fd, spacing):
    gap = min(np.diff(fd), default=float("inf"))
    return spacing == "natural" or (1. <= gap <= 4. if spacing == "near" else gap > 4.)



def specs(st):
    for i in range(16):
        if st==1:n=1+i//8;space='natural';branch=['global','local'][i%2]
        elif st<=3:
            n=3+i//4;space='separated' if st==2 else 'near'
            branch=['global','local'][i%2] if n<=4 else ('local' if (n==5)==(st==2) else 'global')
        elif st==4:n=7+i//4;space=['near','separated'][i%2];branch='highcount'
        else:n=3+i//2;space='natural';branch='highcount' if n>=7 else ['global','local'][i%2]
        yield dict(draw=i,tier='paired',order=n,branch=branch,spacing=space,kind='removed' if st==5 else 'positive')

MAX_PROPOSALS=100000
def require(check,msg):
    if not check:raise ValueError(msg)
def geometry(module,split,spec,law):
    """Rejection uses frozen order, frequency band and spacing only."""
    n,branch,index = (spec[k] for k in ("order","branch","draw"))
    theta = stream(module,split,"structure",index)
    orientation = stream(module,split,"orientation",index)
    impact = stream(module,split,"impact",index)
    j = float(drawJ(impact,1)[0])
    # The same nominal impulse is retained at every pulse width and every amplitude control.
    nominal_gain = float(np.exp(impact.uniform(np.log(.125),np.log(8.)))) if impact.random()<.25 else 1.
    impulse = j*nominal_gain
    reject = Counter()

    def candidates():
        for start in range(0,MAX_PROPOSALS,64):
            count = min(64,MAX_PROPOSALS-start)
            if branch=="highcount":
                for item in make_theta(theta,count,"highcount",law):
                    yield item["m"],np.asarray(item["f"]),np.asarray(item["zeta"]),item["latent"]
            else:
                generator = law.local if branch=="local" else law.global_law
                draw = generator.theta(theta,count)
                for i,k in enumerate(draw["mode_count"]):
                    yield k,draw["f"][i,:k],draw["zeta"][i,:k],as_latent(draw,i)

    for tries,(k,f,z,latent) in enumerate(candidates(),1):
        if k!=n:
            reject["order"]+=1
            continue
        fd = f*np.sqrt(1-z*z)
        if fd.min()<10 or fd.max()>220 or not in_stratum(fd,spec["spacing"]):
            reject["frequency_or_spacing"]+=1
            continue
        omega = 2*np.pi*f
        q,r = np.linalg.qr(orientation.standard_normal((n,n)))
        q *= np.where(np.diag(r)<0,-1.,1.)
        m = 1+.2*np.arange(n)
        K,C = (q*omega**2)@q.T,(q*(2*omega*z))@q.T
        drive,sensor = n-1,0
        d = poles(K,C,m,drive,sensor)
        require(d is not None,"Oscillatory geometry expected")
        return f,z,q,m,K,C,drive,sensor,j,nominal_gain,tries,dict(reject),latent,d
    raise RuntimeError(f"No geometry after {MAX_PROPOSALS} proposals for {module}/{split}/{spec}: {reject}")



def stream(st,split,purpose,index):
    src=20261215 if split==1 else ROOT
    return np.random.default_rng([src,split,dict(structure=1,orientation=2,impact=3)[purpose],st,index,0,0])

def parent(st,split,index):
    spec=list(specs(st))[index%16]
    spec['draw']=index
    law=SimpleNamespace(local=LocalLaw(None),global_law=GlobalLaw({'meta':{'scale':1}}))
    f,z,q,m,K,C,drive,sensor,j,g,tries,reject,latent,d=geometry(st,split,spec,law)
    wave=response(d,j*g).astype('<f4')
    truth=serialize_modes(d,np.arange(len(f)))
    assert np.isfinite(wave).all() and rms(wave)>0
    row=dict(**spec,id=f'{split}-{st}-{index:03}',stratum=st,f_hz=f.tolist(),impulse=j*g,hidden_index=None,
             attempts=tries,**truth,geometry=hashlib.sha256(np.r_[f,z,q.ravel()].astype('<f8')).hexdigest(),
             clean=hashlib.sha256(wave.tobytes()).hexdigest())
    return wave,row
def check():
    res=[]
    for r in BASELINE:
        _,st,i=r['i'].split('-')
        w,p=parent(int(st),1,int(i))
        err=relative(w[::128],np.array(r['y']))
        assert np.allclose(p['f_hz'],r['f'],rtol=1e-12,atol=1e-12) and err<2e-6, (p,err)
        res.append(dict(source=r['i'],rel16=err,exact_hash=p['clean']==r['h']))
    return res
def panel(split,per):
    rows=[];waves=[]
    for st in range(1,5):
        for j in range(per):
            w,r=parent(st,split,j)
            rows.append(r);waves.append(w)
    assert len({r['geometry'] for r in rows})==len(rows)==len({r['clean'] for r in rows})
    return np.stack(waves),rows
