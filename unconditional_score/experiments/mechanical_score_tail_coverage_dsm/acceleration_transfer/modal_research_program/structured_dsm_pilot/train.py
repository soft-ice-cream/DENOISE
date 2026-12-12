"""Paired ordinary and structure-supervised continuations of the frozen C EMA."""
import argparse
import copy
import hashlib
import math
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
ACC=HERE.parents[1]
sys.path.insert(0,str(ACC))
from experiment import N,BAND,arrays,atomic,np,read,require,sha,write_csv,write_json,write_npz
from network import build,configure,infer_net
from run_paired import (cpu_state,exclusive,finite_state,lineage_digest,lr_at,new_optimizer,
                        optimizer_step,restore_rng,rng_snapshot,same_state,training_seed)
sys.path.insert(0,str(ACC/"direct_frf_modal"))
from solver import acquisition
import torch
from torch.nn.attention import SDPBackend,sdpa_kernel

CFG=dict(steps=400,lr=3e-5,warmup=40,betas=[.9,.99],weight_decay=0.,clip=1.,
         ema_decay=.99,auxiliary_weight=.25,data_seed=120264382,network_seed=120264383)
OLD=ACC/"dense_modal_pilot"
SOURCE=OLD/"models/control/last.pt"
C_SHA="7c6da332386eb1d807f6c82bf6e216f85d9c0df040189d613e9976d0e9205961"
C_EMA="7631a7596da732c8ce922ac7d511f7d310b98b533a074a7cc95ee971586ad511"
MODELS=HERE/"models"
ARMS=("ordinary","structured")


def embed(x):
    z=np.fft.rfft(x,axis=-1,norm="ortho")[...,BAND]
    return np.concatenate((z.real,z.imag),axis=-1)*np.sqrt(2.)


def lift(v):
    re,im=np.split(v,2,axis=-1)
    sp=np.zeros((*v.shape[:-1],N//2+1),dtype=np.complex128)
    sp[...,BAND]=(re+1j*im)/np.sqrt(2.)
    return np.fft.irfft(sp,n=N,norm="ortho")


def tensor_embed(x):
    z=torch.fft.rfft(x,norm="ortho")[...,40:881]
    return torch.cat((z.real,z.imag),dim=-1)*math.sqrt(2.)


def source():
    require(sha(SOURCE)==C_SHA,"C source digest")
    c=torch.load(SOURCE,map_location="cpu",weights_only=False)
    require(c["step"]==400 and c["arm"]=="control" and
            lineage_digest(c["ema"])==c["ema_sha256"]==C_EMA,"C EMA identity")
    return c["ema"]


class Stream:
    def __init__(self,kind):
        self.kind=kind
        self.data=d=arrays(OLD/"data/train.npz")
        self.order=[]
        assert np.array_equal(np.flatnonzero(BAND),np.arange(40,881))
        for j,g in enumerate(("dense5","dense8","guard")):
            sel=np.flatnonzero(d["group"]==g)
            rng=np.random.default_rng(np.random.SeedSequence([CFG["data_seed"],0,j]))
            self.order.append(np.concatenate([rng.permutation(sel) for _ in range(math.ceil(CFG["steps"]/len(sel)))]))
        self.bases=[]
        err=0.
        for i,n in enumerate(d["n_modes"]):
            cols=acquisition.designs(tuple(d["fd"][i,:n]),tuple(d["alpha"][i,:n]))[0].T
            matrix=embed(cols).T
            u,s,_=np.linalg.svd(matrix/np.linalg.norm(matrix,axis=0),full_matrices=False)
            q=np.ascontiguousarray(u[:,s>1e-10*s[0]])
            cx=embed(d["x"][i].astype(float))
            err=max(err,np.linalg.norm(cx-q@(q.T@cx))/np.linalg.norm(cx))
            self.bases.append(q)
        require(err<1e-6,"Clean simulation lies outside training mechanical space")
        self.clean_relative_residual=err

    def draw(self,step):
        rng=np.random.default_rng(np.random.SeedSequence([CFG["data_seed"],1,step]))
        rows=[];h=hashlib.sha256();overlap=0.
        for ids in self.order:
            i=ids[step-1];x=self.data["x"][i];basis=self.bases[i]
            rms=np.linalg.norm(x.astype(float))/np.sqrt(N)
            sd=np.float32(rms/10**(rng.uniform(max(7.,20*np.log10(rms)),min(15.,20*np.log10(rms/.003)))/20))
            e1,e2=rng.standard_normal((2,N))
            if self.kind=="variability":
                v=embed(e2-e1);outside=v-basis@(basis.T@v)
                delta=lift(outside)
                overlap=max(overlap,np.linalg.norm(basis.T@embed(delta))/np.linalg.norm(delta),
                            np.linalg.norm(embed(delta)-outside)/np.linalg.norm(delta))
                e2=e1+delta
            eps=np.stack((e1,e2)).astype(np.float32)
            obs=x+sd*eps
            for v in (i,sd,eps,obs):
                h.update(np.ascontiguousarray(v).tobytes())
            t=lambda a:torch.as_tensor(a,dtype=torch.float32,device="cuda")
            rows.append((t(obs),t([sd,sd]),t(eps),t(x),t(basis)))
        require(overlap<1e-11,"Subspace perturbation leakage")
        return rows,h.hexdigest(),overlap


def train(arm,start,stream,lock):
    training_seed(CFG["network_seed"])
    net=build(start,trainable=True)
    avg=copy.deepcopy(net).eval().requires_grad_(False)
    opt=new_optimizer(net,{"train":CFG})
    path=MODELS/arm/"last.pt";history=[]
    if path.exists():
        ck=torch.load(path,map_location="cpu",weights_only=False)
        require(ck["lock"]==lock and ck["arm"]==arm and ck["next_batch_step"]==len(ck["history"])+1,"Resume contract")
        for key in ("model","ema"):
            require(lineage_digest(ck[key])==ck[key+"_sha256"],"Resume state hash")
        net.load_state_dict(ck["model"]);avg.load_state_dict(ck["ema"]);opt.load_state_dict(ck["optimizer"])
        optimizer_step(ck["optimizer"],ck["step"],net);restore_rng(ck["rng"])
        history=ck["history"];del ck
    for step in range(len(history)+1,CFG["steps"]+1):
        rows,digest,leak=stream.draw(step);opt.zero_grad(set_to_none=True)
        dsm=aux=0.
        for obs,sd,eps,x,basis in rows:
            q=net(obs[:,None],sd)[:,0]
            loss=(q+eps).square().mean()
            # D error divided by sigma is exactly q+eps in this paired simulation.
            err=q+eps
            if arm=="ordinary":err=err.detach()
            v=tensor_embed((err[0]-err[1])/math.sqrt(2.) if stream.kind=="variability" else err.mean(0))
            perp=v-basis@(basis.T@v)
            cost=perp.square().sum()/(basis.shape[0]-basis.shape[1])
            ((loss+(CFG["auxiliary_weight"]*cost if arm=="structured" else 0))/len(rows)).backward()
            dsm+=float(loss.detach())/len(rows);aux+=float(cost.detach())/len(rows)
        norm=float(torch.nn.utils.clip_grad_norm_(net.parameters(),CFG["clip"],error_if_nonfinite=True))
        lr=lr_at(step,{"train":CFG});opt.param_groups[0]["lr"]=lr;opt.step()
        with torch.no_grad():
            for a,b in zip(avg.parameters(),net.parameters(),strict=True):a.lerp_(b,1-CFG["ema_decay"])
            for a,b in zip(avg.buffers(),net.buffers(),strict=True):a.copy_(b)
        history.append(dict(step=step,batch_sha=digest,dsm=dsm,auxiliary=aux,preclip=norm,lr=lr,perturbation_leak=leak))
        if step%50==0:
            state=dict(step=step,seen=step*6,next_batch_step=step+1,arm=arm,lock=lock,
                       model=cpu_state(net),ema=cpu_state(avg),optimizer=opt.state_dict(),rng=rng_snapshot(),history=history)
            for k in ("model","ema"):state[k+"_sha256"]=lineage_digest(state[k])
            require(finite_state((state["model"],state["ema"],state["optimizer"],history)),"Nonfinite checkpoint")
            atomic(path,lambda dst:torch.save(state,dst))
            ck=torch.load(path,map_location="cpu",weights_only=False);optimizer_step(ck["optimizer"],step,net)
            require(all(same_state(state[k],ck[k]) for k in ("model","ema","optimizer")) and
                    ck["history"]==history and ck["next_batch_step"]==step+1,"Checkpoint round-trip")
            write_csv(path.parent/"trajectory.csv",history);del state,ck
            print(arm,step,flush=True)
    return history


def predict(split):
    dst=HERE/"predictions"; meta=dst/(split+".json");out=dst/(split+".npz")
    seal=read(MODELS/"ENDPOINTS.json")
    p=(OLD if split=="dev" else HERE)/"data"/(split+".npz")
    if split=="confirm":
        require((dst/"dev.json").exists(),"Missing development prediction")
        require(sha(p)==seal["confirmation_input_sha256"],"Confirmation input changed")
    if meta.exists():
        saved=read(meta)
        require(sha(out)==saved["output_sha256"] and sha(p)==saved["input_sha256"] and
                saved["endpoints_sha256"]==sha(MODELS/"ENDPOINTS.json"),"Forecast changed")
        return
    d=arrays(p);waves=dict(parent=d["parent"],raw=d["noisy"])
    for arm in ("C",*ARMS):
        if arm=="C":state=source();expected=C_EMA
        else:
            ck=MODELS/arm/"last.pt"
            require(sha(ck)==seal[arm]["checkpoint_sha256"],"Endpoint checkpoint changed")
            state=torch.load(ck,map_location="cpu",weights_only=False)["ema"];expected=seal[arm]["ema_sha256"]
        net=build(state);waves[arm]=infer_net(net,waves["raw"],d["sigma"])[1]
        require(lineage_digest(net.state_dict())==expected,"Forecast weight identity")
        del state,net
    write_npz(out,**waves)
    checked=arrays(out);require(all(np.array_equal(checked[k],v) for k,v in waves.items()),"Forecast archive")
    write_json(meta,dict(input_sha256=sha(p),output_sha256=sha(out),endpoints_sha256=sha(MODELS/"ENDPOINTS.json"),parents=len(d["parent"])))


def main():
    ap=argparse.ArgumentParser();ap.add_argument("stage",choices=("train","dev","confirm"));args=ap.parse_args()
    backend=configure();MODELS.mkdir(exist_ok=True)
    with exclusive(MODELS),sdpa_kernel(SDPBackend.MATH):
        if args.stage!="train":predict(args.stage);return
        choice=read(HERE/"MECHANISM_LOCK.json")
        require(choice["kind"]==("variability" if choice["outside_variability_fraction"]>.5 else "mean"),"Decision")
        cfg=dict(config=CFG,mechanism=choice,code=sha(Path(__file__)),train=sha(OLD/"data/train.npz"),
                 protocol=sha(HERE/"TRAINING_PROTOCOL.md"),source_sha=C_SHA,source_ema=C_EMA)
        cp=MODELS/"CONFIG.json"
        if cp.exists():require(read(cp)==cfg,"Changed training protocol")
        else:write_json(cp,cfg)
        ep=MODELS/"ENDPOINTS.json"
        if ep.exists():
            require(read(ep)["config_sha256"]==sha(cp),"Changed endpoints");return
        stream=Stream(choice["kind"]);start=source();digests=[];results={}
        for arm in ARMS:
            hist=train(arm,start,stream,sha(cp))
            digests.append([r["batch_sha"] for r in hist]);ck=MODELS/arm/"last.pt"
            st=torch.load(ck,map_location="cpu",weights_only=False)
            require(st["step"]==400 and st["seen"]==2400 and st["lock"]==sha(cp),"Incomplete endpoint")
            results[arm]=dict(checkpoint_sha256=sha(ck),ema_sha256=st["ema_sha256"],steps=st["step"],seen=st["seen"],
                              clipped=sum(r["preclip"]>1 for r in hist),trajectory_sha256=sha(ck.parent/"trajectory.csv"))
            del st
        require(digests[0]==digests[1] and len(digests[0])==400,"Unpaired training streams")
        write_json(ep,dict(config_sha256=sha(cp),C_ema=C_EMA,backend=backend,paired_updates=400,
                   clean_projection_check=stream.clean_relative_residual,confirmation_input_sha256=sha(HERE/"data/confirm.npz"),**results))


if __name__=="__main__":
    main()
