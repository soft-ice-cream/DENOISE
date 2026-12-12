"""Paired continuing DSM training with four chronological spectra or four identical controls."""
import argparse
from pathlib import Path
import sys
import shutil

HERE=Path(__file__).resolve().parent
PILOT=HERE.parent/"spectral_context_pilot"
CACHE=HERE.parent/"spectral_context_replication"
sys.path.insert(0,str(PILOT))
import heads
t,torch,np=heads.t,heads.torch,heads.np
ARMS=("placebo","sections")

def original():
    ck=PILOT/"models/adjacent/last.pt"
    assert t.sha(ck)==t.read(PILOT/"models/ENDPOINTS.json")["adjacent"]["checkpoint_sha256"]
    net=heads.SpectralCorrection(False).cuda()
    net.load_state_dict(torch.load(ck,map_location="cpu",weights_only=False)["head"])
    assert torch.equal(net.order,torch.arange(841,device="cuda")) and torch.equal(net.order,net.restore)
    return net

class Expanded(torch.nn.Module):
    # The first 16-channel convolution is evaluated as two additions. This
    # preserves the original eight-channel CUDA convolution exactly at startup.
    def __init__(self):
        super().__init__()
        self.core=original()
        self.extra=torch.nn.Conv1d(8,24,5,padding=2,bias=False).cuda()
        torch.nn.init.zeros_(self.extra.weight)

    def correction(self,base_features,extra_features):
        v=self.core.net[0](base_features)+self.extra(extra_features)
        for layer in list(self.core.net.children())[1:]:
            v=layer(v)
        return torch.complex(v[:,0],v[:,1])

def additional(obs,sigma,kind):
    full=torch.fft.rfft(obs,norm="ortho")[:,heads.SL]
    if kind=="placebo":
        four=(full[:,None,:]/4).expand(-1,4,-1)
    elif kind=="sections":
        masks=(torch.arange(heads.N,device=obs.device)[None,:]//512==torch.arange(4,device=obs.device)[:,None])
        four=torch.fft.rfft(obs[:,None,:]*masks[None,:,:],norm="ortho")[:,:,heads.SL]
    else:raise ValueError(kind)
    errors=torch.linalg.vector_norm(four.sum(1)-full,dim=1)/torch.linalg.vector_norm(full,dim=1).clamp_min(1e-12)
    scaled=four/(sigma[:,None,None]/2)
    return torch.stack([scaled.real.asinh(),scaled.imag.asinh()],dim=2).flatten(1,2),errors

def waveform(base,sd,correction):
    spec=torch.zeros((len(base),heads.N//2+1),device=base.device,dtype=correction.dtype)
    spec[:,heads.SL]=correction*sd[:,None]
    return base+torch.fft.irfft(spec,n=heads.N,norm="ortho")

def seal():
    names=("PROTOCOL.md","generate.py","run.py","score.py","subgroups.py","data/manifest.json","data/confirm.npz",
           "../spectral_context_pilot/models/ENDPOINTS.json","../spectral_context_pilot/heads.py",
           "../spectral_context_pilot/evaluate.py","../spectral_context_replication/CACHE.json")
    spec=dict(cutoff=4.0264551179034065,arms=["raw","C","initial",*ARMS],files={name:t.sha(HERE/name) for name in names})
    path=HERE/"EVALUATION_LOCK.json"
    if path.exists():assert t.read(path)==spec
    else:t.write_json(path,spec)
    protocol=HERE/"EVALUATION_PROTOCOL.md"
    if not protocol.exists():shutil.copyfile(HERE/"PROTOCOL.md",protocol)
    assert t.sha(protocol)==t.sha(HERE/"PROTOCOL.md")
    return t.sha(path)

def inputs():
    data=CACHE/"data/train.npz";saved=CACHE/"training_observations.npz"
    meta=t.read(CACHE/"CACHE.json")
    assert meta["data"]==t.sha(data) and meta["npz"]==t.sha(saved) and meta["C_state"]==t.C_EMA
    d=t.arrays(data);archive=t.arrays(saved)
    assert len(d["x"])==1536 and len(archive["idx"])==6144 and np.bincount(archive["idx"]).tolist()==[4]*1536
    with np.load(HERE/"data/confirm.npz",allow_pickle=False) as new:
        assert not set(d["geometry_sha256"]) & set(new["geometry_sha256"])
    gpu=lambda x:torch.from_numpy(x).cuda()
    y,c,s=[gpu(archive[k]) for k in ("noisy","C","sd")]
    x=gpu(d["x"][archive["idx"]])
    return y,c,s,x

def controls():
    signature=seal();y,c,s,_=inputs()
    orig=original().eval();models={a:Expanded().eval() for a in ARMS}
    state_hash=t.lineage_digest(models["sections"].state_dict())
    assert t.lineage_digest(models["placebo"].state_dict())==state_hash
    npar=sum(p.numel() for p in orig.parameters())
    assert all(sum(p.numel() for p in m.parameters())==npar+8*24*5 for m in models.values())
    sums={a:0. for a in ARMS};wave_diff={a:0. for a in ARMS}
    with torch.inference_mode():
        for j in range(0,len(y),48):
            q,b,sd=(item[j:j+48] for item in (y,c,s));z=heads.make_features(q,sd,b)
            baseline=orig(q,sd,b)
            for a,m in models.items():
                zz,errors=additional(q,sd,a)
                assert torch.isfinite(zz).all()
                output=waveform(b,sd,m.correction(z,zz))
                sums[a]=max(sums[a],float(errors.max()))
                wave_diff[a]=max(wave_diff[a],float((output-baseline).abs().max()))
                assert torch.equal(output,baseline)
    assert max(sums.values())<1e-5
    locked=dict(seal=signature,parents=1536,observations=len(y),starting_state_sha=state_hash,
        source_state_sha=t.lineage_digest(orig.state_dict()),original_parameters=npar,parameters=npar+960,
        max_relative_fft_closure=sums,max_time_output_difference=wave_diff)
    path=HERE/"CONTROLS.json"
    if path.exists():assert t.read(path)==locked
    else:t.write_json(path,locked)
    print(locked,flush=True)

def train():
    signature=seal();control=t.read(HERE/"CONTROLS.json")
    assert control["seal"]==signature
    y,c,s,x=inputs()
    z=heads.make_features(y,s,c)
    err=torch.fft.rfft((c-x)/s[:,None],norm="ortho")[:,heads.SL]
    endpoints={}
    for a in ARMS:
        model=Expanded()
        assert t.lineage_digest(model.state_dict())==control["starting_state_sha"]
        extra=torch.cat([additional(y[i:i+48],s[i:i+48],a)[0] for i in range(0,len(y),48)])
        path=HERE/"models"/a/"last.pt";opt=torch.optim.AdamW(model.parameters(),lr=.0003,weight_decay=0);hist=[]
        if path.exists():
            ck=torch.load(path,map_location="cpu",weights_only=False)
            assert ck["seal"]==signature and ck["arm"]==a
            model.load_state_dict(ck["head"]);opt.load_state_dict(ck["optimizer"]);hist=ck["hist"]
        for epoch in range(len(hist)+1,7):
            order=np.random.default_rng(np.random.SeedSequence([120264512,epoch])).permutation(len(y));total=0.
            for j in range(0,len(order),48):
                ids=order[j:j+48]
                v=(err[ids]+model.correction(z[ids],extra[ids])).abs().square()
                loss=2/heads.N*v.sum(1).mean()
                opt.zero_grad(set_to_none=True);loss.backward()
                assert torch.isfinite(loss) and all(torch.isfinite(p.grad).all() for p in model.parameters())
                opt.step();total+=float(loss.detach())*len(ids)
            hist.append(dict(epoch=epoch,loss=total/len(y),order=t.hashlib.sha256(order.tobytes()).hexdigest()))
            state=dict(seal=signature,arm=a,head=t.cpu_state(model),optimizer=opt.state_dict(),hist=hist)
            assert t.finite_state((state["head"],state["optimizer"]))
            t.atomic(path,lambda p:torch.save(state,p))
            back=torch.load(path,map_location="cpu",weights_only=False)
            assert t.same_state(back["head"],state["head"]) and t.same_state(back["optimizer"],state["optimizer"])
            print(a,epoch,hist[-1]["loss"],flush=True)
        t.write_csv(path.parent/"trajectory.csv",hist)
        assert len(hist)==6
        endpoints[a]=dict(checkpoint_sha256=t.sha(path),updates=768,orders=[v["order"] for v in hist])
        del extra,model,opt
    assert endpoints[ARMS[0]]["orders"]==endpoints[ARMS[1]]["orders"]
    old=t.read(HERE.parent/"spectral_observed_balance/models/ENDPOINTS.json")
    assert old["ordinary"]["orders"]==endpoints["sections"]["orders"]
    output=dict(**endpoints,seal=signature,controls=t.sha(HERE/"CONTROLS.json"),C_ema=t.C_EMA,
                confirmation_input_sha256=t.sha(HERE/"data/confirm.npz"))
    dest=HERE/"models/ENDPOINTS.json"
    if dest.exists():assert t.read(dest)==output
    else:t.write_json(dest,output)

def predict():
    path=HERE/"data/confirm.npz"
    end=HERE/"models/ENDPOINTS.json";sealfile=t.read(end)
    assert t.sha(path)==sealfile["confirmation_input_sha256"] and sealfile["seal"]==seal()
    dest=HERE/"predictions/confirm.npz";meta=dest.with_suffix(".json")
    if meta.exists():
        m=t.read(meta);assert m["endpoints_sha256"]==t.sha(end) and m["output_sha256"]==t.sha(dest) and m["input_sha256"]==t.sha(path);return
    with np.load(path,allow_pickle=False) as d:
        obs,sd,ids=(d[k] for k in ("noisy","sigma","parent"))
    src=t.build(t.source());_,c=t.infer_net(src,obs,sd);assert t.lineage_digest(src.state_dict())==t.C_EMA
    out=dict(parent=ids,raw=obs,C=c)
    with torch.inference_mode():
        for arm in ("initial",*ARMS):
            if arm=="initial":model=original().eval()
            else:
                model=Expanded().eval();ck=HERE/"models"/arm/"last.pt"
                assert t.sha(ck)==sealfile[arm]["checkpoint_sha256"]
                model.load_state_dict(torch.load(ck,map_location="cpu",weights_only=False)["head"])
            results=[]
            for j in range(0,len(obs),32):
                y,s,b=(torch.from_numpy(x[j:j+32]).cuda() for x in (obs,sd,c))
                if arm=="initial":w=model(y,s,b)
                else:
                    extra,err=additional(y,s,arm);assert float(err.max())<1e-5
                    w=waveform(b,s,model.correction(heads.make_features(y,s,b),extra))
                results.append(w.cpu().numpy())
            out[arm]=np.concatenate(results)
            assert np.isfinite(out[arm]).all()
    t.write_npz(dest,**out)
    t.write_json(meta,dict(endpoints_sha256=t.sha(end),input_sha256=t.sha(path),output_sha256=t.sha(dest),parents=len(ids)))

if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("stage",choices=("controls","train","predict"));a=ap.parse_args()
    t.configure();torch.backends.cudnn.deterministic=True;torch.backends.cudnn.benchmark=False
    with t.sdpa_kernel(t.SDPBackend.MATH):{"controls":controls,"train":train,"predict":predict}[a.stage]()

