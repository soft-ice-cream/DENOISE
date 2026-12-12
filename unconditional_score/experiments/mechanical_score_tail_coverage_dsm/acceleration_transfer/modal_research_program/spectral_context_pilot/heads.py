"""Matched learned corrections to a frozen single-pass acceleration denoiser."""
import argparse
import importlib.util
import math
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location("frozen_c_io",HERE.parent/"structured_dsm_pilot/train.py")
t=importlib.util.module_from_spec(spec);spec.loader.exec_module(t)
torch,np=t.torch,t.np
nn=torch.nn
ARMS=("permuted","adjacent")
N=2048
SL=slice(40,881)


class SpectralCorrection(nn.Module):
    def __init__(self,permuted):
        super().__init__()
        idx=np.random.default_rng(120264425).permutation(841) if permuted else np.arange(841)
        self.register_buffer("order",torch.tensor(idx,dtype=torch.long))
        self.register_buffer("restore",torch.tensor(np.argsort(idx),dtype=torch.long))
        self.net=nn.Sequential(nn.Conv1d(8,24,5,padding=2),nn.SiLU(),
                               nn.Conv1d(24,24,5,padding=4,dilation=2),nn.SiLU(),
                               nn.Conv1d(24,24,3,padding=1),nn.SiLU(),nn.Conv1d(24,2,1))
        nn.init.zeros_(self.net[-1].weight);nn.init.zeros_(self.net[-1].bias)

    def correction(self,features):
        res=self.net(features.index_select(-1,self.order)).index_select(-1,self.restore)
        return torch.complex(res[:,0],res[:,1])

    def forward(self,obs,sd,base):
        delta=self.correction(make_features(obs,sd,base))
        sp=torch.zeros((len(base),N//2+1),dtype=delta.dtype,device=delta.device)
        sp[:,SL]=delta*sd[:,None]
        return base+torch.fft.irfft(sp,n=N,norm="ortho")


def make_features(obs,sd,base):
    def transform(x):
        return torch.fft.rfft(x,norm="ortho")[:,SL]/sd[:,None]
    a,b=transform(obs),transform(base)
    chans=[]
    for v in (a,b,a-b):chans.extend((torch.asinh(v.real),torch.asinh(v.imag)))
    freq=torch.linspace(-1.,1.,841,device=obs.device).expand(len(obs),-1)
    chans.extend((freq,sd.log()[:,None].expand_as(freq)))
    return torch.stack(chans,dim=1)


def make_cache():
    meta=HERE/"CACHE.json";dst=HERE/"training_observations.npz"
    dpath=HERE/"data/train.npz"
    if meta.exists():
        ck=t.read(meta);assert ck["data"]==t.sha(dpath) and ck["npz"]==t.sha(dst);return
    d=t.arrays(dpath);assert len(d["x"])==1536
    ids=np.repeat(np.arange(len(d["x"])),4);obs=[];ss=[]
    for j in ids[::4]:
        x=d["x"][j];rms=np.linalg.norm(x.astype(float))/np.sqrt(N)
        rng=np.random.default_rng(np.random.SeedSequence([120264423,int(j)]))
        db=rng.uniform(max(7.,20*np.log10(rms)),min(15.,20*np.log10(rms/.003)),size=4)
        sd=(rms/10**(db/20)).astype(np.float32);ss.extend(sd)
        obs.extend(x+sd[:,None]*rng.standard_normal((4,N),dtype=np.float32))
    y=np.stack(obs);sd=np.array(ss);net=t.build(t.source())
    _,c=t.infer_net(net,y,sd)
    assert t.lineage_digest(net.state_dict())==t.C_EMA
    t.write_npz(dst,idx=ids,sd=sd,noisy=y,C=c)
    t.write_json(meta,dict(npz=t.sha(dst),data=t.sha(dpath),parents=len(d["x"]),noise_realizations=len(y),
                 seed=120264423,C_state=t.C_EMA,cache_implementation=t.sha(Path(__file__))))


def train():
    make_cache()
    d=t.arrays(HERE/"data/train.npz");cache=t.arrays(HERE/"training_observations.npz")
    modeldir=HERE/"models";modeldir.mkdir(exist_ok=True)
    out=modeldir/"ENDPOINTS.json"
    cfg=dict(protocol=t.sha(HERE/"PROTOCOL.md"),cache_signature=t.sha(HERE/"CACHE.json"),code=t.sha(Path(__file__)),
             source=t.C_EMA,confirm_sha=t.sha(HERE/"data/confirm.npz"),permutation_seed=120264425,training_seed=120264424)
    cp=modeldir/"CONFIG.json"
    if cp.exists():assert t.read(cp)==cfg
    else:t.write_json(cp,cfg)
    if out.exists():
        assert t.read(out)["config_sha"]==t.sha(cp);return
    gpu=lambda v:torch.as_tensor(v,device="cuda")
    y,c,s=[gpu(cache[k]) for k in ("noisy","C","sd")]
    x=gpu(d["x"][cache["idx"]])
    z=make_features(y,s,c);err=torch.fft.rfft((c-x)/s[:,None],norm="ortho")[:,SL].detach()
    assert torch.isfinite(z).all() and torch.isfinite(err).all()
    results={};start_hash=None
    for arm in ARMS:
        torch.manual_seed(120264424)
        head=SpectralCorrection(arm=="permuted").cuda()
        with torch.no_grad():assert torch.equal(head(y[:4],s[:4],c[:4]),c[:4])
        wh=t.lineage_digest(head.net.state_dict())
        assert start_hash in (None,wh);start_hash=wh
        opt=torch.optim.AdamW(head.parameters(),lr=.001,weight_decay=0)
        path=modeldir/arm/"last.pt";history=[]
        if path.exists():
            ck=torch.load(path,map_location="cpu",weights_only=False)
            assert ck["config"]==t.sha(cp) and ck["arm"]==arm
            head.load_state_dict(ck["head"]);opt.load_state_dict(ck["optimizer"]);history=ck["history"]
        for epoch in range(len(history)+1,13):
            order=np.random.default_rng(np.random.SeedSequence([120264424,epoch])).permutation(len(x));loss_sum=0.
            for start in range(0,len(order),48):
                ii=order[start:start+48]
                v=err[ii]+head.correction(z[ii])
                loss=2/N*(v.real.square()+v.imag.square()).sum(1).mean()
                opt.zero_grad(set_to_none=True);loss.backward()
                assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in head.parameters());opt.step()
                loss_sum+=float(loss.detach())*len(ii)
            history.append(dict(epoch=epoch,loss_band=loss_sum/len(order),order_sha=t.hashlib.sha256(order.tobytes()).hexdigest()))
            state=dict(head=t.cpu_state(head),optimizer=opt.state_dict(),epoch=epoch,history=history,config=t.sha(cp),arm=arm)
            assert t.finite_state((state["head"],state["optimizer"],history))
            t.atomic(path,lambda p:torch.save(state,p))
            ck=torch.load(path,map_location="cpu",weights_only=False)
            assert t.same_state(ck["head"],state["head"]) and t.same_state(ck["optimizer"],state["optimizer"])
            if epoch%4==0:print(arm,epoch,flush=True)
        t.write_csv(path.parent/"trajectory.csv",history)
        results[arm]=dict(checkpoint_sha256=t.sha(path),parameters=sum(p.numel() for p in head.parameters()),
                          updates=12*math.ceil(len(x)/48),seen=12*len(x),initial_trainable_sha=start_hash,
                          paired_order_sha=[r["order_sha"] for r in history])
    assert results["permuted"]["paired_order_sha"]==results["adjacent"]["paired_order_sha"]
    t.write_json(out,dict(config_sha=t.sha(cp),confirmation_input_sha256=cfg["confirm_sha"],C_ema=t.C_EMA,**results))


def predict(split):
    out=HERE/"predictions"/(split+".npz");meta=out.with_suffix(".json")
    p=(t.OLD if split=="dev" else HERE)/"data"/(split+".npz")
    seal=HERE/"models/ENDPOINTS.json";ends=t.read(seal)
    if split=="confirm":assert (HERE/"predictions/dev.json").exists() and t.sha(p)==ends["confirmation_input_sha256"]
    if meta.exists():
        info=t.read(meta);assert info["output_sha256"]==t.sha(out) and info["endpoints_sha256"]==t.sha(seal);return
    d=t.arrays(p);y=d["noisy"];s=d["sigma"];net=t.build(t.source())
    _,c=t.infer_net(net,y,s);assert t.lineage_digest(net.state_dict())==t.C_EMA
    waves=dict(parent=d["parent"],raw=y,C=c)
    with torch.inference_mode():
        for arm in ARMS:
            ck=HERE/"models"/arm/"last.pt";assert t.sha(ck)==ends[arm]["checkpoint_sha256"]
            head=SpectralCorrection(arm=="permuted").cuda().eval()
            head.load_state_dict(torch.load(ck,map_location="cpu",weights_only=False)["head"])
            result=[]
            for j in range(0,len(y),32):
                v=[torch.from_numpy(a[j:j+32]).cuda() for a in (y,s,c)]
                result.extend(head(*v).cpu().numpy())
            waves[arm]=np.stack(result)
    t.write_npz(out,**waves);back=t.arrays(out)
    assert all(np.isfinite(waves[k]).all() and np.array_equal(waves[k],back[k]) for k in ("raw","C",*ARMS))
    t.write_json(meta,dict(input_sha256=t.sha(p),output_sha256=t.sha(out),endpoints_sha256=t.sha(seal),
                 parents=len(y),inference_input="observed normalized time waveform and sigma",frozen_base_forwards=len(y)))


if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("stage",choices=("train","dev","confirm"));stage=ap.parse_args().stage
    t.configure();torch.backends.cudnn.deterministic=True;torch.backends.cudnn.benchmark=False
    with t.sdpa_kernel(t.SDPBackend.MATH):
        if stage=="train":train()
        else:predict(stage)
