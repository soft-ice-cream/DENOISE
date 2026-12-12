"""Protected modal reader with one conditional reinstatement of a dropped R1 pole."""
from functools import lru_cache
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
TRACE = HERE.parent / "dense_pole_trace"
sys.path.insert(0, str(TRACE / "intervention"))
sys.path.insert(0, str(TRACE / "protected_confirm"))
import compare
import identify as previous
from reinstate import propose as score_dropped
from rescue import propose
from evaluate import GRID, read, sha
from solver import residue_fit
import numpy as np


def blind_record(args):
    raw, denoised, sigma, impulse = args
    rules, old_gate = previous.thresholds()
    raw = np.asarray(raw, dtype=float)
    denoised = np.asarray(denoised, dtype=float)
    if raw.shape!=(2048,) or denoised.shape!=raw.shape or not np.isfinite(np.r_[raw,denoised]).all():
        raise ValueError("Expected a pair of full, normalized 2048-point records")
    if not np.isfinite(impulse) or not impulse or not .003-1e-9 <= sigma <= 1.:
        raise ValueError("Unsupported noise level or effective hammer impulse")
    h = compare.to_frf(denoised, impulse)
    if np.any(h):
        f,a,c,roots = compare.extract(h)
    else:
        f,a,c,roots = np.empty(0),np.empty(0),np.empty(0),[]
    ref = c>=rules["reference"]
    anchor = c>=rules["anchors"]
    prior = propose(GRID,h,raw,sigma,f[anchor],a[anchor],roots=roots)
    trigger = prior is not None and old_gate is not None and prior["score"]>=max(old_gate,rules["rescue"])
    if trigger:
        f0,a0 = np.r_[f[anchor],prior["fd"]],np.r_[a[anchor],prior["alpha"]]
        band=ref & ~anchor
        df,da=f[band],a[band]
        eligible=np.all(abs(df[:,None]-f0[None,:])>1.,axis=1)
        df,da=df[eligible],da[eligible]
        best=score_dropped(raw,float(sigma),f0,a0,df,da,triggered=True)
    else:
        f0,a0=f[ref],a[ref]
        df,da=np.empty(0),np.empty(0)
        best=None
    return dict(ref_f=f[ref],ref_a=a[ref],base_f=f0,base_a=a0,dropped_f=df,dropped_a=da,
                triggered=trigger,best=best)


def parameters(result,method,threshold):
    if method=="reference":
        return result["ref_f"],result["ref_a"]
    if method=="protected":
        return result["base_f"],result["base_a"]
    if method=="all_eligible":
        return np.r_[result["base_f"],result["dropped_f"]],np.r_[result["base_a"],result["dropped_a"]]
    if method!="retention":raise ValueError(method)
    best=result["best"]
    if best is None or best["score"]<threshold:
        return result["base_f"],result["base_a"]
    return np.r_[result["base_f"],best["fd"]],np.r_[result["base_a"],best["alpha"]]


def signature():
    paths=[HERE/x for x in ("PROTOCOL.md","reinstate.py","retention_reader.py","run_study.py","assemble_panels.py")]
    paths += [TRACE/"protected_confirm/LOCK.json",TRACE/"protected_confirm/identify.py"]
    return dict(files={str(p.relative_to(HERE.parents[3])):sha(p) for p in paths}, inherited=compare.signature())


@lru_cache(maxsize=1)
def frozen_threshold():
    lock=read(HERE/"LOCK.json")
    if lock["signature"]!=signature():raise ValueError("Source differs from frozen retention protocol")
    return lock["threshold"]


def identify(raw_normalized,denoised_C_normalized,noise_sd_normalized,effective_hammer_impulse):
    """Same four measured inputs as the previous reader. Uses the calibrated fixed force pulse."""
    threshold=frozen_threshold()
    r=blind_record((raw_normalized,denoised_C_normalized,noise_sd_normalized,effective_hammer_impulse))
    f,a=parameters(r,"retention",threshold)
    h=compare.to_frf(denoised_C_normalized,effective_hammer_impulse)
    residue,reconstructed,_=residue_fit(h,f,a)
    return dict(fd_hz=f,alpha_per_second=a,signed_residue=residue,fit_frf=reconstructed,
                short_chain_added=r["triggered"],old_pole_reinstated=len(f)>len(r["base_f"]),
                reinstatement_score=r["best"]["score"] if r["best"] is not None else None)
