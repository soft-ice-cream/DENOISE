from pathlib import Path
import shutil
import sys

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from spectral_temporal_context import run as prev

t,torch,np,heads=prev.t,prev.torch,prev.np,prev.heads
prev.HERE=HERE
ARMS=("rotated","physical")


class WithTemplates(prev.Expanded):
    def __init__(self):
        torch.nn.Module.__init__(self)
        self.core=prev.original()
        self.extra=torch.nn.Conv1d(4,24,5,padding=2,bias=False).cuda()
        torch.nn.init.zeros_(self.extra.weight)


def extra(y,sd,library):
    z=torch.fft.rfft(y,norm="ortho")[:,heads.SL]
    packed=torch.cat([z.real,z.imag],dim=1)*(2.**.5)
    channels=(packed@library.T).view(len(y),4,841)/sd[:,None,None]
    return channels.asinh()


def main():
    filenames=("PROTOCOL.md","run.py","score.py","templates.py","TEMPLATES.npz","TEMPLATES.json","generate.py",
               "data/manifest.json","../spectral_temporal_context/run.py","../spectral_context_pilot/evaluate.py",
               "../spectral_context_pilot/heads.py","../spectral_context_pilot/models/ENDPOINTS.json","../spectral_context_replication/CACHE.json")
    seal=dict(cutoff=4.0264551179034065,arms=["raw","C","initial",*ARMS],files={nm:t.sha(HERE/nm) for nm in filenames})
    lock=HERE/"EVALUATION_LOCK.json"
    if lock.exists():assert t.read(lock)==seal
    else:t.write_json(lock,seal)
    if not (HERE/"EVALUATION_PROTOCOL.md").exists():shutil.copyfile(HERE/"PROTOCOL.md",HERE/"EVALUATION_PROTOCOL.md")
    signature=t.sha(lock)
    assert t.read(HERE/"TEMPLATES.json")["sha"]==t.sha(HERE/"TEMPLATES.npz")
    y,c,sd,x=prev.inputs()
    z=heads.make_features(y,sd,c)
    err=torch.fft.rfft((c-x)/sd[:,None],norm="ortho")[:,heads.SL]
    ends={};start=None;controls={}
    with np.load(HERE/"TEMPLATES.npz") as data:
        libraries={arm:torch.from_numpy(data[arm]).cuda() for arm in ARMS}
    for arm in ARMS:
        v=torch.cat([extra(y[i:i+48],sd[i:i+48],libraries[arm]) for i in range(0,len(y),48)])
        assert torch.isfinite(v).all()
        model=WithTemplates();init=t.lineage_digest(model.state_dict())
        assert start in (None,init)
        start=init
        with torch.no_grad():
            local_z=heads.make_features(y[:48],sd[:48],c[:48])
            before=prev.waveform(c[:48],sd[:48],model.correction(local_z,v[:48]))
            difference=float((before-model.core(y[:48],sd[:48],c[:48])).abs().max())
            assert difference==0
        controls[arm]=dict(original_max_abs=difference,n_parameters=sum(p.numel() for p in model.parameters()))
        opt=torch.optim.AdamW(model.parameters(),lr=.0003,weight_decay=0)
        path=HERE/"models"/arm/"last.pt";hist=[]
        if path.exists():
            ck=torch.load(path,map_location="cpu",weights_only=False)
            assert ck["lock"]==signature and ck["arm"]==arm
            model.load_state_dict(ck["head"]);opt.load_state_dict(ck["optimizer"]);hist=ck["history"]
        for epoch in range(len(hist)+1,7):
            ix=np.random.default_rng(np.random.SeedSequence([120264512,epoch])).permutation(len(y));total=0.
            for j in range(0,len(ix),48):
                ids=ix[j:j+48]
                loss=2/heads.N*(err[ids]+model.correction(z[ids],v[ids])).abs().square().sum(1).mean()
                opt.zero_grad(set_to_none=True);loss.backward()
                assert torch.isfinite(loss) and all(torch.isfinite(p.grad).all() for p in model.parameters())
                opt.step();total+=float(loss.detach())*len(ids)
            hist.append(dict(epoch=epoch,order=t.hashlib.sha256(ix.tobytes()).hexdigest(),loss=total/len(y)))
            state=dict(arm=arm,lock=signature,head=t.cpu_state(model),optimizer=opt.state_dict(),history=hist)
            assert t.finite_state((state["head"],state["optimizer"]))
            t.atomic(path,lambda p:torch.save(state,p))
            saved=torch.load(path,map_location="cpu",weights_only=False)
            assert t.same_state(saved["head"],state["head"]) and t.same_state(saved["optimizer"],state["optimizer"])
        t.write_csv(path.parent/"trajectory.csv",hist)
        ends[arm]=dict(checkpoint_sha256=t.sha(path),orders=[e["order"] for e in hist],updates=768)
    assert ends[ARMS[0]]["orders"]==ends[ARMS[1]]["orders"]==t.read(HERE.parent/"spectral_observed_balance/models/ENDPOINTS.json")["ordinary"]["orders"]
    inp=HERE/"data/confirm.npz"
    end=HERE/"models/ENDPOINTS.json"
    t.write_json(end,dict(**ends,C_ema=t.C_EMA,confirmation_input_sha256=t.sha(inp),start=start,controls=controls,lock=signature))
    d=t.arrays(inp);obs,sigma=d["noisy"],d["sigma"]
    src=t.build(t.source());_,base=t.infer_net(src,obs,sigma)
    assert t.lineage_digest(src.state_dict())==t.C_EMA
    out=dict(parent=d["parent"],raw=obs,C=base)
    with torch.inference_mode():
        for arm in ("initial",*ARMS):
            model=prev.original() if arm=="initial" else WithTemplates()
            if arm!="initial":
                path=HERE/"models"/arm/"last.pt"
                assert t.sha(path)==ends[arm]["checkpoint_sha256"]
                model.load_state_dict(torch.load(path,map_location="cpu",weights_only=False)["head"])
            model.eval();pred=[]
            for i in range(0,len(obs),32):
                q,s,b=[torch.from_numpy(p[i:i+32]).cuda() for p in (obs,sigma,base)]
                if arm=="initial":
                    w=model(q,s,b)
                else:
                    w=prev.waveform(b,s,model.correction(heads.make_features(q,s,b),extra(q,s,libraries[arm])))
                pred.append(w.cpu().numpy())
            out[arm]=np.concatenate(pred)
            assert np.isfinite(out[arm]).all()
    dst=HERE/"predictions/confirm.npz";t.write_npz(dst,**out)
    t.write_json(dst.with_suffix(".json"),dict(input_sha256=t.sha(inp),endpoints_sha256=t.sha(end),output_sha256=t.sha(dst)))


if __name__=="__main__":
    t.configure()
    torch.backends.cudnn.deterministic=True;torch.backends.cudnn.benchmark=False
    with t.sdpa_kernel(t.SDPBackend.MATH):main()
