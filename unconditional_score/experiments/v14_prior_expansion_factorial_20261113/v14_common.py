"""V14 frozen-source bridge and counter-based paired clean transformations."""
from __future__ import annotations
import csv, hashlib, json, math, os, sys, time, uuid
from pathlib import Path
import numpy as np
import torch

H = Path(__file__).resolve().parent
ROOT = H.parents[1]
V13 = ROOT / "experiments/v13_time_context_residual_score"
sys.path.insert(0, str(V13))
from source_bridge import CK, EXPECTED, P, V8, sha, load_verified_base_q, sample_original_clean

ARMS = ("FT_BASE", "FT_GAIN", "FT_SUM", "FT_BOTH")
SEEDS = (7311, 9473)
STEPS = (0, 500, 1000, 2000, 3000, 4000)
FAMS = ("ID", "mdof_light_calibrated", "mdof_strong_calibrated", "near_degenerate", "weak_mode", "freq_low")
CORE = FAMS[:3]
TAUS = (.01, .05, .1)
N = 2048
BATCH = 8
UPDATES = 4000
TOTAL = len(ARMS) * len(SEEDS) * UPDATES
CONFIG = {
    "source_sha": EXPECTED, "arms": ARMS, "seeds": SEEDS, "updates_per_arm_seed": UPDATES,
    "effective_batch": BATCH, "microbatch": 2, "lr": 1e-4, "warmup": 100,
    "betas": (.9, .99), "weight_decay": 0., "clip_grad": 1., "ema_decay": .995,
    "sigma": (.003, 1.), "loss": "mean((q+epsilon)**2)", "precision": "FP32 no AMP/TF32; MATH SDPA",
    "gain": (.125, 8.), "mix_probability": .5, "lambda": (.2, .8),
    "dev": {"roots_per_family": 32, "eps_per_tau": 8},
    "confirm": {"roots_per_family": 64, "eps_per_tau": 8},
    "stress": {"roots_per_family": 16, "eps_per_tau": 8},
    "actual_step_call_cap": 36000, "checkpoint_steps": STEPS,
}

def digest_array(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()

def atomic_json(path, obj):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + "." + uuid.uuid4().hex + ".tmp")
    temp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf8")
    replace(temp, path)

def atomic_pt(path, obj):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + "." + uuid.uuid4().hex + ".tmp")
    torch.save(obj, temp)
    replace(temp, path)

def replace(temp, path):
    for i in range(6):
        try:
            os.replace(temp, path)
            return
        except OSError as e:
            if getattr(e, "winerror", None) not in (5, 32, 33) and e.errno not in (13, 16):
                raise
            if i == 5:
                raise RuntimeError(f"atomic replacement failed: temp={temp}; target={path}; original={e!r}") from e
            time.sleep(.05 * (i + 1))

def append_jsonl(path, obj):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf8") as f:
        f.write(json.dumps(obj, allow_nan=False, ensure_ascii=False) + "\n")
        f.flush(); os.fsync(f.fileno())

def rng(seed, step, slot, namespace):
    return np.random.default_rng(np.random.SeedSequence([seed, step, slot, namespace]))

def record(seed, step, slot):
    # Source Law.theta/Law.h draws one local and one global trace. x1 retains
    # exactly four local and four global per effective batch, as BASE20 did.
    s1 = int(rng(seed,step,slot,0).integers(1, 2**31))
    j1 = int(rng(seed,step,slot,10).integers(1, 2**31))
    s2 = int(rng(seed,step,slot,1).integers(1, 2**31))
    j2 = int(rng(seed,step,slot,11).integers(1, 2**31))
    pair1, branch1, _ = sample_original_clean(s1, 2, j1)
    pair2, branch2, _ = sample_original_clean(s2, 2, j2)
    ix1 = int(slot % BATCH >= BATCH // 2)
    ix2 = int(rng(seed,step,slot,12).integers(0,2))
    x1 = pair1[ix1].copy()
    x2 = pair2[ix2].copy()
    eps_seed = int(rng(seed,step,slot,2).integers(1, 2**31))
    eps = np.random.default_rng(eps_seed).standard_normal(N, dtype=np.float32)
    sigma = np.float32(np.exp(rng(seed,step,slot,3).uniform(math.log(.003), 0.)))
    gain = float(np.exp(rng(seed,step,slot,4).uniform(math.log(.125), math.log(8.))))
    mixflag = bool(rng(seed,step,slot,5).random() < .5)
    lam = float(rng(seed,step,slot,6).uniform(.2,.8))
    meta = dict(seed=seed,step=step,slot=slot,x1_id=f"{s1}:{j1}:{ix1}",x2_id=f"{s2}:{j2}:{ix2}",
                x1_hash=digest_array(x1),x2_hash=digest_array(x2),branch1=str(branch1[ix1]),
                branch2=str(branch2[ix2]),epsilon_seed=eps_seed,sigma=float(sigma),
                a_drawn=gain,mixflag=mixflag,lambda_=lam)
    return x1,x2,eps,sigma,meta

def transform(x1,x2,meta,arm):
    r1 = float(np.sqrt(np.mean(x1.astype(np.float64)**2)))
    base=x1
    rm=r1;reject=False
    if "SUM" in arm or arm=="FT_BOTH":
        if meta["mixflag"]:
            raw = ((1.-meta["lambda_"])*x1.astype(np.float64)+meta["lambda_"]*x2.astype(np.float64))
            rm = float(np.sqrt(np.mean(raw**2)))
            ratio = r1/rm if rm >= 1e-8 else float("inf")
            if rm < 1e-8 or ratio > 8.:
                reject=True
            else:
                base = (ratio*raw).astype(np.float32)
    effective_gain = meta["a_drawn"] if arm in ("FT_GAIN","FT_BOTH") else 1.
    clean = (np.float32(effective_gain)*base).astype(np.float32)
    if not np.isfinite(clean).all():
        raise FloatingPointError("nonfinite augmented clean")
    m=dict(meta,r1=r1,rm=rm,mix_reject=reject,clean_rms_before=r1,
           clean_rms_after=float(np.sqrt(np.mean(clean.astype(np.float64)**2))),
           a_effective=effective_gain,arm=arm)
    return clean,m

def paired_batch(seed,step,arm):
    xs=[];es=[];ss=[];rows=[]
    for slot in range(BATCH):
        x1,x2,eps,sigma,meta=record(seed,step,slot)
        clean,m=transform(x1,x2,meta,arm)
        u=(clean+sigma*eps).astype(np.float32)
        if not np.isfinite(u).all(): raise FloatingPointError("nonfinite input")
        m.update(input_hash=digest_array(u),clean_hash=digest_array(clean),loss_mask="all_2048")
        xs.append(u);es.append(eps);ss.append(sigma);rows.append(m)
    u=np.stack(xs);e=np.stack(es);s=np.asarray(ss,np.float32)
    common_hash=hashlib.sha256("".join(f"{r['x1_hash']}:{r['x2_hash']}:{r['epsilon_seed']}:{r['sigma']}:{r['a_drawn']}:{r['mixflag']}:{r['lambda_']}" for r in rows).encode()).hexdigest()
    return u,e,s,rows,common_hash

def backend():
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    if not torch.cuda.is_available(): raise RuntimeError("CUDA required for formal training")
    return {"gpu":torch.cuda.get_device_name(0),"memory":torch.cuda.get_device_properties(0).total_memory,
            "torch":torch.__version__,"device":"cuda","precision":CONFIG["precision"]}

def model(trainable=True):
    return load_verified_base_q(trainable=trainable).cuda()

def source_check():
    if sha(CK)!=EXPECTED: raise RuntimeError("BLOCKED_SOURCE_IDENTITY")
    if P.N!=N or P.FS!=512: raise RuntimeError("source dimensions differ")
    return True
