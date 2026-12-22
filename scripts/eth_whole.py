"""Frozen Teacher P on ETH impacts. No added noise or training."""
import os, hashlib, io, json, zipfile, csv
from pathlib import Path
import numpy as np
from scipy import signal

import torch
from teacher_p import load_model, ACCELERATION_SCALE
from teacher_p.model import _inference_context
from teacher_p_multistep import predict
root=Path('outputs/eth_frame/whole')
def sha(b):return hashlib.sha256(b).hexdigest()
def write(name,rows):
    with (root/(name+'.csv')).open('w') as fp:
        w=csv.DictWriter(fp,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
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

import math
from teacher_p_multistep.sampler import STEPS, SEED, STOP, DRAWS, ETA, RHO
assert (STEPS,DRAWS,RHO,STOP,ETA)==(4,4,1,.015,.5)
hist=json.loads((dest/'pilot/source.json').read_text())
assert hist['sha']==sha((dest/'pilot/measurements.npz').read_bytes())
assert all(sha((dest/k).read_bytes())==v for k,v in hist['checks'].items())
old=np.load(dest/'pilot/measurements.npz')
def direct(x,s):
    c=model._control(x,s)
    b,n=x.shape
    assert c.shape==x.shape
    k=(n+2047)//2048
    L=k*2048
    idx=k*torch.arange(40,881)[None,:]+(torch.arange(k)-k//2)[:,None]
    assert idx.min()>0 and idx.max()<L//2 and idx.unique().numel()==k*841
    def band(y):
        return (torch.fft.rfft(y,n=L)[:,idx]/math.sqrt(n)).reshape(b*k,841)
    raw,ctrl=band(x),band(c)
    sd=s.repeat_interleave(k)[:,None]
    channels=[]
    for z in (raw/sd,ctrl/sd,raw/sd-ctrl/sd):
        channels.extend((z.real.asinh(),z.imag.asinh()))
    channels.extend((torch.linspace(-1.,1.,841).expand(b*k,-1),sd.log().expand(-1,841)))
    packed=torch.cat([raw.real,raw.imag],1)*math.sqrt(2.)
    d=(packed@model.templates.T).reshape(b*k,4,841)/sd[:,:,None]
    head=model.physical_input
    layers=list(head.net.children())
    h=layers[0](torch.stack(channels,1))+head.extra(d.asinh())
    for layer in layers[1:-1]:h=layer(h)
    corr=layers[-1](h)
    re,im=(model.synthesis(h).flatten(1)@model.templates).split(841,1)
    total=(torch.complex(corr[:,0],corr[:,1])+torch.complex(re,im)/math.sqrt(2.))*sd
    spec=raw.new_zeros((b,L//2+1))
    spec[:,idx]=total.reshape(b,k,841)
    return c+torch.fft.irfft(spec*math.sqrt(n),n=L)[:,:n],c
def window(n):
    starts=np.rint(np.linspace(0,n-2048,1+math.ceil((n-2048)/1024))).astype(int)
    weights=torch.tensor(np.hanning(2050)[1:-1],dtype=torch.float32)
    acc=torch.zeros(n)
    for j in starts:acc[j:j+2048]+=weights
    assert torch.all(acc>0)
    def fn(x,s):
        cum=torch.zeros_like(x)
        for j in starts: cum[:,j:j+2048]+=weights*model(x[:,j:j+2048],s)[-1]
        return cum/acc,None
    return fn,starts.tolist()
def roll(raw,idx,fn):
    with _inference_context(torch.device("cpu")):
        b,n=raw.shape
        init=torch.full((b,),.03)
        schedule=init+torch.linspace(0,1,4)[:,None]*(STOP-init)
        schedule[0],schedule[-1]=init,STOP
        first,c=fn(torch.from_numpy(raw),init)
        avg=np.zeros_like(raw,dtype=float)
        for draw in range(DRAWS):
            e=np.random.default_rng(np.random.SeedSequence([SEED,idx,draw])).standard_normal((3,b,n),dtype='f4')
            x=torch.from_numpy(raw)
            for t,s in enumerate(schedule):
                p=first if t==0 else fn(x,s)[0]
                if t==3:avg+=p.numpy();break
                r=schedule[t+1]
                tau=ETA*r*(1-(r/s).square()).clamp_min(0).sqrt()
                coef=(r.square()-tau.square()).clamp_min(0).sqrt()/s
                x=p+coef[:,None]*(x-p)+tau[:,None]*torch.from_numpy(e[t])
        return first.numpy(),avg/DRAWS,None if c is None else c.numpy()
checks=[]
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

    bank['order'+str(n)]=order
    assert np.array_equal(order,old['order'+str(n)])
    peaks=list(map(int,source[n]['positions'].split('|')))
    for ix,j in enumerate(order):
        row=next(r for r in sel if int(r['hit'])==j)
        peak=int(row['sample'])
        assert peak==peaks[j-1]
        start=peak-10
        end=peaks[j]-10 if j<len(peaks) else len(force)
        P=Y[:,peak-825:peak-25]
        sd=P.std(1)
        U=Y[:,start:end]-P.mean(1,keepdims=True)
        Ffull=force[start:end]-np.median(force[peak-825:peak-25])
        F=Ffull.copy();F[31:]=0
        assert 3200<len(F)<=10000 and np.array_equal(U[:,:3200],old['Y'+str(n)][ix])
        assert np.array_equal(F[:3200],old['F'+str(n)][ix]) and np.array_equal(Ffull[:3200],old['Ffull'+str(n)][ix])
        key=f'{n}_{j}'
        bank['Y'+key]=U;bank['F'+key]=F;bank['force'+key]=Ffull;bank['bg'+key]=P
        qc.append(dict(test=n,hit=j,role='target' if j==h else 'reference',start=start,end_exclusive=end,peak=peak,N=len(F),seconds=len(F)/100,
                       tail8_over_pre8=np.median(U[:,-800:].std(1)/sd),post_gate_max_ratio=abs(Ffull[31:]).max()/abs(F[10])))
        if j!=h:continue
        print('input',qc[-1],flush=True)
        idx=1551600+i
        scale=sd[:,None]/.03
        bank['scale'+key]=scale
        xx=(U/scale).astype('f4')
        short=xx[:,:2048].copy()
        p1=model.predict(short,.03)
        p4=predict(model,short,.03,rng_index=idx)
        cmp=roll(short,idx,direct)
        err=[float(np.linalg.norm(r-y)/np.linalg.norm(y)) for r,y in zip(cmp,[p1,p4])]
        assert max(err)<1e-4,err
        print('control',err,flush=True)
        fn,starts=window(len(F))
        single,multi,control=roll(xx,idx,direct)
        print('global done',flush=True)
        o1,o4,_=roll(xx,idx,fn)
        for name,v in dict(Prefix1=p1,Prefix4=p4,Full1=single,Full4=multi,C=control,OLA1=o1,OLA4=o4).items():
            assert np.isfinite(v).all()
            bank[name+key]=v*scale
        checks.append(dict(test=n,hit=j,rel_P1=err[0],rel_P4=err[1],starts=starts,idx=idx,scale=scale.ravel().tolist()))
        print('done',checks[-1])
write('quality',qc)
p=root/'measurements.npz'
np.savez_compressed(p,**bank)
(root/'source.json').write_text(json.dumps(dict(source=source,archive=origin,cases=cases,sha=sha(p.read_bytes()),model=hist['model'],pilot_sha=hist['sha'],controls=checks,seed=SEED),indent=2))
print('cache ok',p.stat().st_size)
