"""Only the three registered 3000-step arms. Run after the diagnostic has been published."""
import copy
import csv
import hashlib
import math
from pathlib import Path
import time
import torch

import sys
# The frozen backend imports spectrum_residual/train.py as top-level "train".
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from sc_native_colored_unroll.train import initialize, learning_rate, check
from losses import components
from ablation3k.model import AblationNet, ARMS
from ablation3k.losses import mmse_topk
from ablation3k.synth_data import paired_batch
from runtime import sha, save, read

HERE = Path(__file__).resolve().parent
OUT = HERE/"results/ablation3k"
DIAG = OUT/"zf0_diag.json"
LOG = OUT/"training.csv"


def checked(model, test):
    checks = check(model,test)
    for entry in checks.values():
        assert entry["relative_odd"] == 0
    return checks


def train():
    assert __debug__ and read(DIAG)["training"] == 0
    assert read(DIAG)["folds_sha256"] == sha(OUT/"diagnostic_folds.csv")
    env, synth, audit = initialize()
    torch.manual_seed(0)
    rng = torch.Generator(device="cuda").manual_seed(0)
    negative_rng = torch.Generator(device="cpu").manual_seed(0)
    test = synth.batch(8, torch.Generator(device="cuda").manual_seed(999))
    # Use a separate stream for the four indices to preserve the exact 3k Base stream.
    base = AblationNet(ARMS[0])
    time_net = AblationNet(ARMS[2])
    with torch.no_grad():
        common = dict(base.named_parameters())
        for key,p in time_net.named_parameters():
            if p.shape == common[key].shape:
                p.copy_(common[key])
            else:
                assert key.endswith("time.0.weight")
                p[:,:2].copy_(common[key])
    networks = [base, copy.deepcopy(base), time_net]
    configs = {}
    arms = {}
    for name,net in zip(ARMS, networks, strict=True):
        net.cuda()
        n = sum(p.numel() for p in net.parameters())
        assert 150000 <= n <= 400000
        configs[name] = dict(parameters=n, initial=checked(net,test))
        net.train()
        arms[name] = (net,torch.optim.AdamW(net.parameters(),lr=3e-4),
                      copy.deepcopy(net).eval().requires_grad_(False))
        print(name,n,flush=True)
    assert all(torch.equal(p,q) for p,q in zip(networks[0].parameters(),networks[1].parameters(),strict=True))
    paths = ["train_ablation.py","train.py","model.py","losses.py","audit.py","synth_data.py",
             "ablation3k/model.py","ablation3k/losses.py","ablation3k/synth_data.py"]
    pre = dict(environment=env,seed=0,batch=32,steps=3000,negative_seed=0,negative_rows=4,
               arms=configs, generator=audit, diag_sha256=sha(DIAG),
               code={k:sha(HERE/k) for k in paths})
    save(OUT/"preflight.json",pre)
    stream, negative_stream = hashlib.sha256(), hashlib.sha256()
    start = time.perf_counter()
    torch.cuda.reset_peak_memory_stats()
    with LOG.open("w",encoding="utf-8",newline="") as f:
        writer = csv.writer(f,lineterminator="\n")
        writer.writerow(["step","arm","lr","loss","wave","stft","extra","grad_norm","negative_rows"])
        for step in range(1,3001):
            normal, mixed, indices = paired_batch(synth,rng,negative_rng)
            lr = learning_rate(step,3000)
            sample = step==1 or step%100==0
            if sample:
                for t in normal:
                    stream.update(t.cpu().numpy().tobytes())
                for t in (*mixed,indices):
                    negative_stream.update(t.cpu().numpy().tobytes())
                assert mixed[1] is normal[1] and mixed[3] is normal[3]
                assert (mixed[2].abs().amax(1)==0).sum()==4 and (mixed[0][indices].abs().amax(1)>0).all()
            for name,(net,opt,ema) in arms.items():
                control = name==ARMS[0]
                y,k,target,truth = normal if control else mixed
                opt.param_groups[0]["lr"]=lr
                opt.zero_grad(set_to_none=True)
                pred = net(y,k)
                if control:
                    v=components(pred,target,k,truth)
                    w,s,extra=v["L_wave"],v["L_stft"],v["L_ripple"]
                    loss = w+.5*s
                else:
                    w,s,extra=mmse_topk(pred,target,k,truth)
                    loss = w+.5*s+.05*extra
                loss.backward()
                norm = torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
                opt.step()
                with torch.no_grad():
                    torch._foreach_lerp_(list(ema.parameters()),list(net.parameters()),.001)
                data=torch.stack([loss,w,s,extra,norm]).detach().tolist()
                assert all(map(math.isfinite,data)) and data[-1]>0
                writer.writerow([step,name,lr,*data,0 if control else 4])
                if sample:
                    print(step,name,round(time.perf_counter()-start,1),data,flush=True)
                    f.flush()
                del pred,w,s,extra,loss
    elapsed = time.perf_counter()-start
    assert stream.hexdigest()==read(HERE/"results/probe3k/B2-Base.json")["stream_sample_sha256"]
    for name,(net,opt,ema) in arms.items():
        assert all(int(v["step"].item())==3000 for v in opt.state.values())
        assert all(torch.isfinite(p).all() for p in ema.parameters())
        dest=OUT/f"{name}-ema-s0-step3000.pt"
        torch.save({k:v.cpu() for k,v in ema.state_dict().items()},dest)
    for name in ARMS:
        dest=OUT/f"{name}-ema-s0-step3000.pt"
        restored=AblationNet(name)
        restored.load_state_dict(torch.load(dest,weights_only=True,map_location="cpu"),strict=True)
        final=checked(restored.cuda().eval().requires_grad_(False),test)
        save(OUT/(name+".json"),dict(arm=name,seed=0,steps=3000,batch=32,warmup=500,ema_decay=.999,
            grad_clip=1.,extra_weight=0 if name==ARMS[0] else .05,negative_rows=0 if name==ARMS[0] else 4,
            file=dest.name,sha256=sha(dest),log_sha256=sha(LOG),stream_sample_sha256=stream.hexdigest(),
            mixed_sample_sha256=negative_stream.hexdigest() if name!=ARMS[0] else None,
            final=final,elapsed_seconds=elapsed,peak_MiB=torch.cuda.max_memory_allocated()/2**20))
        print(name,sha(dest),flush=True)


if __name__=="__main__":
    train()
