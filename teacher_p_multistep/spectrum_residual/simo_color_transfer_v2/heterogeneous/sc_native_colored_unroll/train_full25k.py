"""Frozen B2: 25k, three FP32 runs. No field access or checkpoint selection."""
import argparse
import copy
import hashlib
import math
from pathlib import Path
import time
import torch

from train_ablation import initialize, learning_rate, paired_batch, mmse_topk, AblationNet, ARMS
from audit import invariants
from runtime import REPO, read, save, sha

HERE=Path(__file__).resolve().parent
OUT=HERE/"results/full25k"
STEPS=25000
NAMES=("B2-TimeOnly-s0","B2-TimeOnly-s1","B2-MMSE-TopK-s0")


def initial(seed):
    # Match train_ablation.py including the matching of common initial kernels.
    torch.manual_seed(seed)
    base=AblationNet(ARMS[0])
    time_net=AblationNet(ARMS[2])
    common=dict(base.named_parameters())
    with torch.no_grad():
        for key,p in time_net.named_parameters():
            if p.shape==common[key].shape:
                p.copy_(common[key])
            else:
                assert key.endswith("time.0.weight")
                p[:,:2].copy_(common[key])
    return base,time_net


def hard_checks(net,test):
    checks=invariants(net,*test[:2],endpoint="outZ")
    for k in ("single_vs_batch","relative_odd","neighbor_change","off_row_gradient",
              "zero_noise_max","mixed_zero_max"):
        assert checks[k]==0, (k,checks[k])
    assert max(checks["relative_scale"].values()) < 1e-4
    return checks


def cpu_state(net):
    return {k:v.detach().cpu() for k,v in net.state_dict().items()}


def run(work,resume):
    if not __debug__: raise RuntimeError("Enable assertions")
    assert REPO not in work.parents and work!=REPO
    work.mkdir(parents=True,exist_ok=True)
    recovery=work/"recovery.pt"
    OUT.mkdir(exist_ok=True,parents=True)
    seal=read(HERE/"ABLATION3K_SEAL.json")["sha256"]
    files=["audit.py","train_ablation.py","train.py","model.py","synth_data.py","losses.py",
           "ablation3k/model.py","ablation3k/losses.py","ablation3k/synth_data.py"]
    hashes={n:sha(HERE/n) for n in files}
    assert all(seal[(HERE/n).relative_to(REPO).as_posix()]==h for n,h in hashes.items())
    hashes["train_full25k.py"]=sha(Path(__file__))
    env,synth,audit=initialize()
    assert env["precision"]=="fp32" and "3070" in env["device"]
    assert audit["scalar_max_error"]==0
    test=synth.batch(8,torch.Generator(device="cuda").manual_seed(999))
    rng=[(torch.Generator(device="cuda").manual_seed(i),
          torch.Generator(device="cpu").manual_seed(i)) for i in (0,1)]
    b0,c0=initial(0)
    _,c1=initial(1)
    arms={}
    report=dict(code=hashes,environment=env,generator=audit,endpoint="outZ",strict_single_channel=True,
                batch_size=32,negative_rows=4,steps=STEPS,lr_max=.0003,lr_min=.00001,
                warmup=500,ema_decay=.999,grad_clip=1.,optimizer="AdamW",arms={},windows=[],
                sampled_streams=[[],[]])
    for name,net,seed in zip(NAMES,[c0,c1,b0],[0,1,0],strict=True):
        net.cuda()
        params=sum(p.numel() for p in net.parameters())
        assert params==(162628 if name.startswith("B2-Time") else 185092)
        assert all(p.dtype==torch.float32 for p in net.parameters())
        report["arms"][name]=dict(seed=seed,parameters=params,initial=hard_checks(net,test))
        net.train()
        arms[name]=(net,torch.optim.AdamW(net.parameters(),lr=.0003),
                    copy.deepcopy(net).eval().requires_grad_(False),seed)
    last=0
    if resume:
        state=torch.load(recovery,map_location="cpu",weights_only=True)
        assert state["report"]["code"]==hashes and state["report"]["environment"]==env
        last=state["step"]
        assert last%5000==0 and 0<last<=STEPS
        for name,(net,opt,ema,_) in arms.items():
            a,b,c=state["arms"][name]
            net.load_state_dict(a)
            opt.load_state_dict(b)
            ema.load_state_dict(c)
        for pair,states in zip(rng,state["rng"],strict=True):
            for gen,val in zip(pair,states,strict=True): gen.set_state(val)
        report=state["report"]
        print("Recovered",last,flush=True)
        del state
    elif recovery.exists():
        raise FileExistsError("Use --resume with an existing recovery directory")
    stats={n:[] for n in NAMES}
    start=time.perf_counter()
    torch.cuda.reset_peak_memory_stats()
    for step in range(last+1,STEPS+1):
        batches=[]
        for seed,gens in enumerate(rng):
            _,mixed,idx=paired_batch(synth,*gens)
            batches.append(mixed)
            if step==1 or step%500==0:
                assert (mixed[2].abs().amax(1)==0).sum()==4
                assert mixed[1].min()>0 and torch.isfinite(mixed[1]).all()
                h=hashlib.sha256()
                for t in (*mixed,idx): h.update(t.cpu().numpy().tobytes())
                report["sampled_streams"][seed].append(h.hexdigest())
        lr=learning_rate(step,STEPS)
        for name,(net,opt,ema,seed) in arms.items():
            y,psd,target,truth=batches[seed]
            opt.param_groups[0]["lr"]=lr
            opt.zero_grad(set_to_none=True)
            pred=net(y,psd,endpoint="outZ")
            w,s,k=mmse_topk(pred,target,psd,truth)
            loss=w+.5*s+.05*k
            loss.backward()
            norm=torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
            opt.step()
            with torch.no_grad():
                torch._foreach_lerp_(list(ema.parameters()),list(net.parameters()),.001)
            values=torch.stack([loss,w,s,k,norm]).detach().tolist()
            assert all(map(math.isfinite,values)) and values[-1]>0
            stats[name].append(values)
            del pred,w,s,k,loss
        if step==1 or step%250==0:
            print(step,round(time.perf_counter()-start,1),lr,
                  {n:round(stats[n][-1][0],6) for n in NAMES},flush=True)
        if step%500==0:
            row=dict(step=step,lr=lr,seconds=time.perf_counter()-start,arms={})
            start=time.perf_counter()
            for n in NAMES:
                assert len(stats[n])==500
                mean=[sum(col)/len(col) for col in zip(*stats[n])]
                row["arms"][n]=dict(zip(["loss","wave","stft","topk","grad_norm"],mean,strict=True))
                stats[n].clear()
            report["windows"].append(row)
            save(work/"progress.json",report)
        if step%5000==0:
            state=dict(step=step,report=report,rng=[[g.get_state() for g in pair] for pair in rng],
                       arms={n:(cpu_state(net),opt.state_dict(),cpu_state(ema))
                             for n,(net,opt,ema,_) in arms.items()})
            tmp=work/"saving.pt"
            torch.save(state,tmp)
            tmp.replace(recovery)
            del state
            print("Recovery written",step,flush=True)
    report["peak_MiB"]=torch.cuda.max_memory_allocated()/2**20
    for name,(_,opt,ema,seed) in arms.items():
        assert all(int(s["step"].item())==STEPS for s in opt.state.values())
        dest=OUT/(name+"-step25000-ema.pt")
        torch.save(cpu_state(ema),dest)
        restored=AblationNet(name.rsplit("-s",1)[0])
        restored.load_state_dict(torch.load(dest,map_location="cpu",weights_only=True),strict=True)
        assert all(torch.isfinite(p).all() for p in restored.parameters())
        final=hard_checks(restored.cuda().eval().requires_grad_(False),test)
        report["arms"][name].update(file=dest.name,sha256=sha(dest),step=STEPS,final=final)
        print(dest.name,sha(dest),flush=True)
    save(OUT/"training.json",report)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--work",required=True,type=Path)
    parser.add_argument("--resume",action="store_true")
    args=parser.parse_args()
    run(args.work.resolve(),args.resume)
