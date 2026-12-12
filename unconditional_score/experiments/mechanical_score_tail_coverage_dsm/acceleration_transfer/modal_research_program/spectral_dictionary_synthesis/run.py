"""Train paired coefficient heads on one frozen physical-input denoiser."""
import argparse
import math
from pathlib import Path
import shutil
import sys
import time

HERE=Path(__file__).resolve().parent
BASE=HERE.parent/"spectral_matched_atoms"
sys.path.insert(0,str(HERE.parent))
from spectral_matched_atoms import run as matched
t,torch,np=matched.t,matched.torch,matched.np
nn=torch.nn
N,F=2048,841
SL=matched.heads.SL
ARMS=("rotated","physical")


def seal():
    names=("PROTOCOL.md","run.py","score.py","generate.py","data/manifest.json","CACHE.json",
           "../spectral_matched_atoms/run.py","../spectral_matched_atoms/models/ENDPOINTS.json",
           "../spectral_matched_atoms/models/physical/last.pt","../spectral_matched_atoms/TEMPLATES.npz",
           "../spectral_matched_atoms/TEMPLATES.json","../spectral_matched_atoms/EVALUATION_LOCK.json",
           "../spectral_temporal_context/run.py","../spectral_context_pilot/heads.py",
           "../spectral_context_pilot/evaluate.py","../score_peak_groups.py")
    info=dict(cutoff=4.0264551179034065,arms=["raw","C","initial",*ARMS],files={n:t.sha(HERE/n) for n in names})
    lock=HERE/"EVALUATION_LOCK.json"
    if lock.exists():assert t.read(lock)==info
    else:t.write_json(lock,info)
    ev=HERE/"EVALUATION_PROTOCOL.md"
    if not ev.exists():shutil.copyfile(HERE/"PROTOCOL.md",ev)
    assert t.sha(ev)==t.sha(HERE/"PROTOCOL.md")
    return t.sha(lock)


def frozen():
    ck=BASE/"models/physical/last.pt"
    ends=t.read(BASE/"models/ENDPOINTS.json")
    assert ends["physical"]["checkpoint_sha256"]==t.sha(ck) and ends["C_ema"]==t.C_EMA
    assert ends["lock"]==t.sha(BASE/"EVALUATION_LOCK.json")
    for name,digest in t.read(BASE/"EVALUATION_LOCK.json")["files"].items():
        assert t.sha(BASE/name)==digest
    model=matched.WithTemplates().eval()
    model.load_state_dict(torch.load(ck,map_location="cpu",weights_only=False)["head"])
    model.requires_grad_(False)
    tp=BASE/"TEMPLATES.npz"
    assert t.sha(tp)==t.read(BASE/"TEMPLATES.json")["sha"]
    with np.load(tp,allow_pickle=False) as z:
        banks={a:torch.from_numpy(z[a]).cuda() for a in ARMS}
        phase=torch.from_numpy(z["phase"]).cuda()
        assert np.array_equal(z["freq"],np.arange(40,881)/4)
    return model,banks,phase


def features(y,s,c,base,physical):
    z=matched.heads.make_features(y,s,c)
    extra=matched.extra(y,s,physical)
    ls=list(base.core.net.children())
    h=ls[0](z)+base.extra(extra)
    for layer in ls[1:-1]:
        h=layer(h)
    v=ls[-1](h)
    wave=matched.prev.waveform(c,s,torch.complex(v[:,0],v[:,1]))
    return h,wave


def new_head():
    torch.manual_seed(120264604)
    model=nn.Sequential(nn.Conv1d(24,24,5,padding=2),nn.SiLU(),nn.Conv1d(24,16,3,padding=1),
                        nn.SiLU(),nn.Conv1d(16,4,1)).cuda()
    nn.init.zeros_(model[-1].weight)
    nn.init.zeros_(model[-1].bias)
    return model


def pack(v):
    return torch.cat((v.real,v.imag),dim=-1)*math.sqrt(2.)


def complex_band(packed):
    return torch.complex(packed[:,:F],packed[:,F:])/math.sqrt(2.)


def band_of(wave):
    return pack(torch.fft.rfft(wave,norm="ortho")[:,SL])


def synthesis(h,model,bank):
    return model(h).flatten(1)@bank


def waveform(base,s,packed):
    return matched.prev.waveform(base,s,complex_band(packed))


def training_data():
    man=t.read(HERE/"data/manifest.json")
    ck=t.read(HERE/"CACHE.json")
    path=HERE/"data/train.npz"
    ar=HERE/"training_observations.npz"
    assert ck["data"]==man["splits"]["train"]["npz_sha256"]==t.sha(path)
    assert ck["C_state"]==t.C_EMA and ck["npz"]==t.sha(ar)
    cache=t.arrays(ar)
    idx=cache["idx"]
    assert len(idx)==6144 and np.array_equal(np.bincount(idx),np.full(1536,4))
    with np.load(path,allow_pickle=False) as z:
        clean=z["x"][idx]
    return tuple(torch.from_numpy(v).cuda() for v in (cache["noisy"],cache["sd"],cache["C"],clean))


@torch.no_grad()
def startup(base,banks,phase,y,s,c,x):
    b0=banks["physical"].double()
    b1=banks["rotated"].double()
    expected=torch.complex(b0[:,:F],b0[:,F:])*phase
    rotation=float((torch.cat((expected.real,expected.imag),dim=1)-b1).abs().max())
    gram=0.
    for j in range(0,len(b0),128):
        gram=max(gram,float((b0[j:j+128]@b0.T-b1[j:j+128]@b1.T).abs().max()))
    norm=max(float((b.norm(dim=1)-1).abs().max()) for b in (b0,b1))
    assert max(rotation,gram,norm)<3e-7
    torch.manual_seed(120264606)
    coef=torch.randn((12,4*F),device="cuda",dtype=torch.float64)
    random_wave=torch.randn((12,N),device="cuda",dtype=torch.float64)
    one=torch.ones(12,device="cuda",dtype=torch.float64)
    checks={}
    for arm,bank in (("physical",b0),("rotated",b1)):
        band=coef@bank
        wave=waveform(torch.zeros_like(random_wave),one,band)
        rhs=(coef*(band_of(random_wave)@bank.T)).sum(1)
        lhs=(wave*random_wave).sum(1)
        adjoint=float((lhs-rhs).abs().max())
        fft=torch.fft.rfft(wave,norm="ortho")
        outside=float(torch.cat((fft[:,:SL.start],fft[:,SL.stop:]),1).abs().max())
        # The quadratic loss difference cancels all frequencies outside the model band.
        timediff=((random_wave+wave).square()-random_wave.square()).mean(1)
        spectraldiff=((band_of(random_wave)+band).square()-band_of(random_wave).square()).sum(1)/N
        parseval=float((timediff-spectraldiff).abs().max())
        assert adjoint<1e-9 and max(outside,parseval)<1e-11
        checks[arm]=dict(adjoint_max_abs=adjoint,offband_max_abs=outside,loss_difference_max_abs=parseval)
    init=new_head().eval()
    initial_hash=t.lineage_digest(init.state_dict())
    restore=0.
    for j in range(0,len(y),48):
        q,sd,b=(v[j:j+48] for v in (y,s,c))
        h,common=features(q,sd,b,base,banks["physical"])
        if j==0:
            old=matched.prev.waveform(b,sd,base.correction(matched.heads.make_features(q,sd,b),
                                                    matched.extra(q,sd,banks["physical"])))
            assert torch.equal(old,common)
        for name,bank in banks.items():
            added=waveform(common,sd,synthesis(h,init,bank))
            restore=max(restore,float((added-common).abs().max()))
            assert torch.equal(added,common)
    assert initial_hash==t.lineage_digest(new_head().state_dict())
    return dict(initial_state=initial_hash,base_state=t.lineage_digest(base.state_dict()),
                trainable_parameters=sum(p.numel() for p in init.parameters()),all_gram_max_abs=gram,
                rotation_max_abs=rotation,unit_error=norm,operator_checks=checks,
                bitwise_start_records=len(y),all_starts_max_abs=restore)


def train():
    lock=seal()
    src,banks,phase=frozen()
    y,s,c,x=training_data()
    controls=startup(src,banks,phase,y,s,c,x)
    cp=HERE/"CONTROLS.json"
    if cp.exists():assert t.read(cp)==controls
    else:t.write_json(cp,controls)
    hidden,errors=[],[]
    with torch.no_grad():
        for j in range(0,len(y),48):
            q,sd,b,target=(v[j:j+48] for v in (y,s,c,x))
            h,w=features(q,sd,b,src,banks["physical"])
            hidden.append(h)
            errors.append(band_of((w-target)/sd[:,None]))
    hidden,errors=torch.cat(hidden),torch.cat(errors)
    assert torch.isfinite(hidden).all() and torch.isfinite(errors).all()
    ends={}
    for arm in ARMS:
        model=new_head()
        assert t.lineage_digest(model.state_dict())==controls["initial_state"]
        opt=torch.optim.AdamW(model.parameters(),lr=.0003,weight_decay=0)
        p=HERE/"models"/arm/"last.pt"
        hist=[]
        if p.exists():
            ck=torch.load(p,map_location="cpu",weights_only=False)
            assert ck["seal"]==lock and ck["arm"]==arm
            model.load_state_dict(ck["head"])
            opt.load_state_dict(ck["optimizer"])
            hist=ck["history"]
        for epoch in range(len(hist)+1,7):
            order=np.random.default_rng(np.random.SeedSequence([120264605,epoch])).permutation(len(y))
            total=0.
            start=time.perf_counter()
            for j in range(0,len(order),48):
                ids=order[j:j+48]
                v=errors[ids]+synthesis(hidden[ids],model,banks[arm])
                loss=v.square().sum(1).mean()/N
                opt.zero_grad(set_to_none=True)
                loss.backward()
                assert torch.isfinite(loss) and all(torch.isfinite(p.grad).all() for p in model.parameters())
                opt.step()
                total+=float(loss.detach())*len(ids)
            hist.append(dict(epoch=epoch,loss=total/len(y),order=t.hashlib.sha256(order.tobytes()).hexdigest(),
                             seconds=time.perf_counter()-start))
            ck=dict(arm=arm,seal=lock,head=t.cpu_state(model),optimizer=opt.state_dict(),history=hist)
            t.atomic(p,lambda path:torch.save(ck,path))
            back=torch.load(p,map_location="cpu",weights_only=False)
            assert t.same_state(back["head"],ck["head"]) and t.same_state(back["optimizer"],ck["optimizer"])
            print(arm,epoch,hist[-1]["loss"],flush=True)
        t.write_csv(p.parent/"trajectory.csv",hist)
        ends[arm]=dict(checkpoint_sha256=t.sha(p),orders=[r["order"] for r in hist],updates=len(hist)*128)
    assert ends["physical"]["orders"]==ends["rotated"]["orders"] and ends["physical"]["updates"]==768
    assert t.lineage_digest(src.state_dict())==controls["base_state"]
    out=HERE/"models/ENDPOINTS.json"
    meta=dict(**ends,confirmation_input_sha256=t.sha(HERE/"data/confirm.npz"),C_ema=t.C_EMA,
              seal=lock,controls=t.sha(cp),base_endpoint=t.sha(BASE/"models/physical/last.pt"))
    if out.exists():assert t.read(out)==meta
    else:t.write_json(out,meta)


def predict():
    end=HERE/"models/ENDPOINTS.json"
    ends=t.read(end)
    path=HERE/"data/confirm.npz"
    assert ends["seal"]==seal() and ends["confirmation_input_sha256"]==t.sha(path)
    dest=HERE/"predictions/confirm.npz"
    if dest.with_suffix(".json").exists():
        old=t.read(dest.with_suffix(".json"))
        assert old["output_sha256"]==t.sha(dest) and old["endpoints_sha256"]==t.sha(end)
        return
    with np.load(path,allow_pickle=False) as z:
        y,s,parents=[z[k] for k in ("noisy","sigma","parent")]
    net=t.build(t.source())
    q,c=t.infer_net(net,y,s)
    assert t.lineage_digest(net.state_dict())==t.C_EMA and np.array_equal(y+s[:,None]*q,c)
    base,banks,_=frozen()
    models={}
    for arm in ARMS:
        m=new_head().eval()
        ck=HERE/"models"/arm/"last.pt"
        assert t.sha(ck)==ends[arm]["checkpoint_sha256"]
        m.load_state_dict(torch.load(ck,map_location="cpu",weights_only=False)["head"])
        models[arm]=m
    out=dict(parent=parents,raw=y,C=c)
    preds={name:[] for name in ("initial",*ARMS)}
    with torch.inference_mode():
        for j in range(0,len(y),32):
            obs,sd,b=(torch.from_numpy(v[j:j+32]).cuda() for v in (y,s,c))
            h,common=features(obs,sd,b,base,banks["physical"])
            preds["initial"].append(common.cpu().numpy())
            for a in ARMS:
                preds[a].append(waveform(common,sd,synthesis(h,models[a],banks[a])).cpu().numpy())
    out.update({name:np.concatenate(v) for name,v in preds.items()})
    assert all(np.isfinite(out[k]).all() and out[k].shape==(480,N) for k in preds)
    t.write_npz(dest,**out)
    with np.load(dest,allow_pickle=False) as z:
        assert all(np.array_equal(z[k],v) for k,v in out.items())
    t.write_json(dest.with_suffix(".json"),dict(input_sha256=t.sha(path),endpoints_sha256=t.sha(end),
                 output_sha256=t.sha(dest),parents=len(c),C_forwards=len(c),inputs=["noisy","sigma"]))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("stage",choices=("train","predict"))
    a=p.parse_args()
    t.configure()
    torch.backends.cudnn.deterministic=True
    with t.sdpa_kernel(t.SDPBackend.MATH):
        (train if a.stage=="train" else predict)()
