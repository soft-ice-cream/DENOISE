"""Paired, fixed-budget single-step accelerance denoiser continuation."""
import argparse
import copy
import hashlib
import math
from pathlib import Path
import sys
import time

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from experiment import N, FS, arrays, atomic, np, read, require, sha, write_csv, write_npz, write_json
from network import configure, build, infer_net, valid_noise
from run_paired import (cpu_state, exclusive, finite_state, lineage_digest, lr_at,
                        new_optimizer, optimizer_step, same_state, training_seed, rng_snapshot, restore_rng)
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

SOURCE = HERE.parent / "long_tail_paired_pilot/run01/A/last.pt"
SOURCE_SHA = "4f93f4fc951bee542b3579e99b3a693b6938ce530f25c22be25142f763489802"
SOURCE_EMA = "7d7b1e0c67a7c3a13cdb8d8469e36a20cca47bba8714e692875ff7b912f329c4"
MODELS = HERE/"models"
DATA = HERE/"data"
PRED = HERE/"predictions"
GROUPS = ("dense5","dense8","guard")
CFG = dict(steps=400, batch_per_group=2, total_batch=6, microbatch=2, data_seed=2026120321,
           torch_seed=2026120322, lr=3e-5, warmup=40, clip=1., betas=[.9,.99],
           weight_decay=0., ema_decay=.99, auxiliary_weight=.15, snr_dB=[7.,15.],
           noise_support=[.003,1.], groups=list(GROUPS), grouping="per-group shuffled cycles",
           input_noise="Gaussian, independent by row/step; log SNR in dB uniform over support intersection",
           training_target="q target = -epsilon; D = u + sigma*q",
           auxiliary="Per row, per true mode: mean of squared complex orthonormal FFT(D-x) over |f-fd|<=max(1 Hz,alpha/(2pi)), 10-220 Hz, divided by mean band power of orthonormal FFT(x) plus sigma^2. Average equally over modes and rows; overlapping bands contribute once per mode.",
           train_score="uniform mean across all samples and time coordinates",
           state_selection="step 400 EMA for both; frozen A EMA as third reference; no model/threshold selection on dev or confirm")


def frozen_source():
    require(sha(SOURCE)==SOURCE_SHA,"Source checkpoint changed")
    c=torch.load(SOURCE,map_location="cpu",weights_only=False)
    require(c["step"]==500 and c["arm"]=="A" and c["ema_sha256"]==SOURCE_EMA and
            lineage_digest(c["ema"])==SOURCE_EMA and finite_state(c["ema"]),"Source EMA identity")
    return c["ema"]


def lock_config():
    p=MODELS/"TRAIN_PROTOCOL.json"
    obj=dict(config=CFG, checkpoint_SHA256=SOURCE_SHA, ema_SHA256=SOURCE_EMA,
             source=str(SOURCE.relative_to(HERE.parent)), train_sha256=sha(DATA/"train.npz"),
             script_sha256=sha(Path(__file__)), data_generator_sha256=sha(HERE/"data.py"))
    if p.exists():
        require(read(p)==obj,"Training contract differs")
    else:
        write_json(p,obj)
    return sha(p)


def hash_inputs(*values):
    h=hashlib.sha256()
    for v in values:
        h.update(np.ascontiguousarray(v).tobytes())
    return h.hexdigest()


class Batches:
    def __init__(self,d):
        self.d=d
        self.order=[]
        for g,group in enumerate(GROUPS):
            ids=np.flatnonzero(d["group"].astype(str)==group)
            require(len(ids)>1,"Missing training group "+group)
            r=np.random.default_rng(np.random.SeedSequence([CFG["data_seed"],g,0]))
            length=CFG["steps"]*CFG["batch_per_group"]
            perm=np.concatenate([r.permutation(ids) for _ in range(math.ceil(length/len(ids)))])[:length]
            self.order.append(perm.reshape(CFG["steps"],CFG["batch_per_group"]))
        self.windows=[]
        self.energy=[]
        freq=np.fft.rfftfreq(N,1/FS)
        for i,x in enumerate(d["x"]):
            n=int(d["n_modes"][i])
            fd,alpha=d["fd"][i,:n],d["alpha"][i,:n]
            bins=(np.abs(freq[None,:]-fd[:,None])<=np.maximum(1.,alpha/(2*np.pi))[:,None])
            bins &= ((freq>=10)&(freq<=220))[None,:]
            require(np.all(bins.any(axis=1)),f"Training-mode window outside useful band for row {i}")
            bins=bins.astype(float)/bins.sum(axis=1)[:,None]
            self.windows.append(bins)
            self.energy.append(bins@abs(np.fft.rfft(x.astype(float),norm="ortho"))**2)

    def draw(self,step):
        ids=np.concatenate([idx[step-1] for idx in self.order])
        x=np.ascontiguousarray(self.d["x"][ids],dtype=np.float32)
        rms=np.sqrt(np.mean(x.astype(float)**2,axis=1))
        lo=np.maximum(CFG["snr_dB"][0],20*np.log10(rms/CFG["noise_support"][1]))
        hi=np.minimum(CFG["snr_dB"][1],20*np.log10(rms/CFG["noise_support"][0]))
        require(np.all(hi>=lo),"No in-support SNR intersection")
        rng=np.random.default_rng(np.random.SeedSequence([CFG["data_seed"],step,1]))
        snr=rng.uniform(lo,hi)
        sd=(rms/10**(snr/20)).astype(np.float32)
        eps=rng.standard_normal(x.shape,dtype=np.float32)
        u=x+sd[:,None]*eps
        require(valid_noise(sd).all(),"Noise support")
        weights=np.stack([(self.windows[i]/(self.energy[i]+float(s)**2)[:,None]).mean(0)
                          for i,s in zip(ids,sd,strict=True)]).astype(np.float32)
        require(np.isfinite(weights).all() and weights.max()>0,"Invalid spectral weights")
        fingerprint=hash_inputs(ids,x,sd,eps,u)
        info=dict(batch_sha256=fingerprint,parents="|".join(map(str,self.d["parent"][ids])),
                  sigma_min=float(sd.min()),sigma_max=float(sd.max()),
                  snr_min=float(snr.min()),snr_max=float(snr.max()))
        return [torch.from_numpy(arr).cuda() for arr in (x,sd,eps,u,weights)],info


def train(arm, source, stream, lock):
    training_seed(CFG["torch_seed"])
    net=build(source,trainable=True)
    avg=copy.deepcopy(net).eval().requires_grad_(False)
    opt=new_optimizer(net,{"train":CFG})
    require(lineage_digest(net.state_dict())==SOURCE_EMA,"Starting weights changed")
    p=MODELS/arm/"last.pt"
    history=[]
    if p.exists():
        c=torch.load(p,map_location="cpu",weights_only=False)
        require(c["arm"]==arm and c["lock"]==lock and c["step"]==len(c["history"]), "Recovery mismatch")
        net.load_state_dict(c["model"])
        avg.load_state_dict(c["ema"])
        opt.load_state_dict(c["optimizer"])
        optimizer_step(c["optimizer"],c["step"],net)
        require(lineage_digest(c["ema"])==c["ema_sha256"] and lineage_digest(c["model"])==c["raw_sha256"],"Resume identity")
        restore_rng(c["rng"])
        history=c["history"]
        del c
    for step in range(len(history)+1,CFG["steps"]+1):
        (x,sd,eps,u,weights),info=stream.draw(step)
        opt.zero_grad(set_to_none=True)
        dsm=aux=0.
        for start in range(0,len(x),CFG["microbatch"]):
            sl=slice(start,start+CFG["microbatch"])
            q=net(u[sl,None],sd[sl])[:,0]
            ordinary=(q+eps[sl]).square().mean()
            delta=u[sl]+sd[sl,None]*q-x[sl]
            # For the control, log this diagnostic without extending its backward graph.
            spectrum=torch.fft.rfft(delta if arm=="candidate" else delta.detach(),norm="ortho")
            local=((spectrum.real.square()+spectrum.imag.square())*weights[sl]).sum(1).mean()
            loss=ordinary+CFG["auxiliary_weight"]*local if arm=="candidate" else ordinary
            part=q.shape[0]/len(x)
            (loss*part).backward()
            dsm+=float(ordinary.detach())*part
            aux+=float(local.detach())*part
        norm=float(torch.nn.utils.clip_grad_norm_(net.parameters(),CFG["clip"],error_if_nonfinite=True))
        lr=lr_at(step,{"train":CFG})
        opt.param_groups[0]["lr"]=lr
        opt.step()
        with torch.no_grad():
            for a,b in zip(avg.parameters(),net.parameters(),strict=True):
                a.lerp_(b,1-CFG["ema_decay"])
            for a,b in zip(avg.buffers(),net.buffers(),strict=True):
                a.copy_(b)
        history.append(dict(step=step,**info,dsm=dsm,local_complex=aux,lr=lr,
                            objective=dsm+(CFG["auxiliary_weight"]*aux if arm=="candidate" else 0.),preclip=norm))
        if step%100==0:
            state=dict(arm=arm,step=step,seen=step*CFG["total_batch"],lock=lock,source_ema=SOURCE_EMA,
                       model=cpu_state(net),ema=cpu_state(avg),optimizer=opt.state_dict(),rng=rng_snapshot(),
                       next_batch_step=step+1,history=history)
            state["raw_sha256"]=lineage_digest(state["model"])
            state["ema_sha256"]=lineage_digest(state["ema"])
            require(finite_state((state["model"],state["ema"],state["optimizer"],history)), "Nonfinite state")
            atomic(p,lambda t:torch.save(state,t))
            check=torch.load(p,map_location="cpu",weights_only=False)
            optimizer_step(check["optimizer"],step,net)
            for k in ("ema","model","optimizer"):
                require(same_state(check[k],state[k]),"Cannot reproduce "+k)
            require(check["history"]==history and check["lock"]==lock and
                    torch.equal(check["rng"]["torch_cpu"],state["rng"]["torch_cpu"]), "Save/restore metadata")
            write_csv(p.parent/"trajectory.csv",history)
            print(arm,step,flush=True)
            del check,state
    return history


def predict(split, seal):
    require(split in ("dev","confirm"),"Prediction split")
    p=PRED/(split+".npz")
    source=frozen_source()
    meta=PRED/(split+".json")
    if meta.exists():
        saved=read(meta)
        require(saved["output_sha256"]==sha(p) and saved["input_sha256"]==sha(DATA/(split+".npz"))
                and saved["endpoints_sha256"]==sha(MODELS/"ENDPOINT_LOCK.json"),"Prediction lock mismatch")
        return
    d=arrays(DATA/(split+".npz"))
    waves={"raw":d["noisy"].astype(np.float32)}
    for arm in ("frozen","control","candidate"):
        if arm=="frozen":
            expected=SOURCE_EMA
            state=source
        else:
            ck=MODELS/arm/"last.pt"
            require(sha(ck)==seal[arm]["ckpt_sha256"],"Endpoint changed")
            state=torch.load(ck,map_location="cpu",weights_only=False)["ema"]
            expected=seal[arm]["ema_sha256"]
        require(lineage_digest(state)==expected,"Inference load identity")
        model=build(state)
        waves[arm]=infer_net(model,waves["raw"],d["sigma"])[1]
        require(lineage_digest(model.state_dict())==expected,"Forward changed buffers or weights")
        del model
    write_npz(p,parent=d["parent"],**waves)
    check=arrays(p)
    require(all(np.array_equal(check[k],a) for k,a in waves.items()) and np.array_equal(check["parent"],d["parent"]),
            "Prediction readback failed")
    write_json(meta,dict(split=split, arms=list(waves),rows=len(d["parent"]), input_sha256=sha(DATA/(split+".npz")),
                         output_sha256=sha(p),endpoints_sha256=sha(MODELS/"ENDPOINT_LOCK.json"),
                         inference_input="normalized noisy acceleration and sigma only",time_domain_forward=True))
    print("Finished",split,len(d["parent"]),flush=True)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--stage",choices=["train","confirm"],default="train")
    stage=parser.parse_args().stage
    backend=configure()
    MODELS.mkdir(parents=True,exist_ok=True)
    with exclusive(MODELS), sdpa_kernel(SDPBackend.MATH):
        lock=lock_config()
        seal=MODELS/"ENDPOINT_LOCK.json"
        if stage=="confirm":
            require(seal.exists() and (PRED/"dev.json").exists(),"Endpoints and dev run required")
            require(read(seal)["training_lock"]==lock,"Endpoint lock mismatch")
            predict("confirm",read(seal))
            return
        if not seal.exists():
            stream=Batches(arrays(DATA/"train.npz"))
            source=frozen_source()
            history={}
            endpoints={}
            for arm in ("control","candidate"):
                start=time.monotonic()
                history[arm]=train(arm,source,stream,lock)
                p=MODELS/arm/"last.pt"
                ck=torch.load(p,map_location="cpu",weights_only=False)
                require(ck["step"]==400 and ck["seen"]==2400,"Incomplete endpoint")
                endpoints[arm]=dict(updates=ck["step"],seen=ck["seen"],ckpt_sha256=sha(p),
                                    ema_sha256=ck["ema_sha256"],raw_sha256=ck["raw_sha256"],
                                    trajectory_sha256=sha(p.parent/"trajectory.csv"),
                                    clipped=sum(r["preclip"]>CFG["clip"] for r in history[arm]),
                                    wall_seconds_this_invocation=time.monotonic()-start)
                del ck
            require([r["batch_sha256"] for r in history["control"]]==[r["batch_sha256"] for r in history["candidate"]],
                    "Paired streams differed")
            write_json(seal,dict(training_lock=lock,source_ema=SOURCE_EMA,backend=backend,
                                 paired_input_hashes_checked=len(history["control"]),**endpoints))
        require(read(seal)["training_lock"]==lock,"Endpoint lock mismatch")
        predict("dev",read(seal))


if __name__=="__main__":
    main()

