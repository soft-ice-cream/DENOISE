"""Apply the validated reader to one raw and one C-denoised record from the calibrated apparatus."""
from functools import lru_cache
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/"intervention"))
import compare
from evaluate import GRID, read, sha
from rescue import propose
from solver import residue_fit


@lru_cache(maxsize=1)
def thresholds():
    lock = read(HERE/"LOCK.json")
    source = HERE.parent/"intervention/LOCK.json"
    if sha(source) != lock["inputs"]["first_lock"] or compare.signature() != lock["inputs"]["inherited"]:
        raise RuntimeError("Calibrated reader inputs or thresholds changed")
    return read(source)["rules"], lock["selected"]["threshold"]


def identify(raw_normalized, denoised_C_normalized, noise_sd_normalized, effective_hammer_impulse):
    """Return modal fd in Hz, decay in s^-1, signed residue and complex fitted accelerance.

    Inputs are paired full 2048-point records at 512 Hz, using the frozen global scale.
    The signed scalar impulse multiplies the original calibrated force pulse. Other
    sensor chains, force pulse shapes or colored measurement noise need new validation.
    """
    raw = np.asarray(raw_normalized, dtype=float)
    den = np.asarray(denoised_C_normalized, dtype=float)
    if raw.shape != (2048,) or den.shape != raw.shape or not np.isfinite(np.r_[raw,den]).all():
        raise ValueError("Expected paired finite 2048-sample records")
    if not np.isfinite(effective_hammer_impulse) or effective_hammer_impulse==0:
        raise ValueError("Expected finite nonzero calibrated hammer impulse")
    if not np.isfinite(noise_sd_normalized) or not .003-1e-9<=noise_sd_normalized<=1.:
        raise ValueError("Noise scale outside frozen C support")
    rules,cut = thresholds()
    h = compare.to_frf(den,effective_hammer_impulse)
    if not np.any(h):
        return dict(fd_hz=np.empty(0),alpha_per_second=np.empty(0),signed_residue=np.empty(0),
                    fit_frf=np.zeros_like(h),added=False,score=None)
    f,a,c,roots=compare.extract(h)
    anchor=c>=rules["anchors"]
    p=propose(GRID,h,raw,noise_sd_normalized,f[anchor],a[anchor],roots=roots)
    add=bool(p and cut is not None and p["score"]>=max(cut,rules["rescue"]))
    if add:
        fd,alpha=np.r_[f[anchor],p["fd"]],np.r_[a[anchor],p["alpha"]]
    else:
        use=c>=rules["reference"]
        fd,alpha=f[use],a[use]
    res,recon,_=residue_fit(h,fd,alpha)
    return dict(fd_hz=fd,alpha_per_second=alpha,signed_residue=res,fit_frf=recon,
                added=add,score=p["score"] if p else None)
