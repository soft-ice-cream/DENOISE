"""Rank discarded, previously reportable R1 poles at their archived physical parameters."""
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent.parent/"dense_pole_trace/intervention"))
from rescue import N, MIN_PROJECTED_NORM_FRACTION, embed, nuisance_basis, unit_wave
import numpy as np


def _conditional_projection(target, templates, basis, sigma):
    """Profile nuisance amplitudes and linearized frequency/log-decay changes."""
    residual = target - basis @ (basis.T @ target)
    projected = templates - (templates @ basis) @ basis.T
    lengths = np.linalg.norm(projected,axis=1)
    original_lengths = np.linalg.norm(templates,axis=1)
    fractions = np.divide(lengths,original_lengths,out=np.zeros_like(lengths),where=original_lengths>0)
    valid = fractions > MIN_PROJECTED_NORM_FRACTION
    return (np.flatnonzero(valid), fractions[valid], lengths[valid],
            (projected[valid] @ residual) / (sigma * lengths[valid]))


def propose(raw, sigma, protected_fd, protected_alpha, dropped_fd, dropped_alpha, *, triggered):
    """Return at most one proposal, with index into the input dropped arrays.

    Each candidate must be a stable pole the reference would have reported. The
    caller supplies those poles and the actual retained list. A threshold on the
    resulting maximum score is calibrated separately from its calculation.
    """
    if not isinstance(triggered,(bool,np.bool_)):
        raise ValueError("Expected protected proposal switch")
    if not triggered:
        return None
    observation = np.asarray(raw,dtype=float)
    if observation.shape!=(N,) or not np.isfinite(observation).all() or not np.isfinite(sigma) or sigma<=0:
        raise ValueError("Expected one finite waveform and positive normalized noise SD")
    kept, kept_decay, fd, decay = (np.asarray(a,dtype=float) for a in
                                   (protected_fd,protected_alpha,dropped_fd,dropped_alpha))
    for f,a in ((kept,kept_decay),(fd,decay)):
        if f.ndim!=1 or f.shape!=a.shape or not np.isfinite(np.r_[f,a]).all() or np.any(f<=0) or np.any(a<=0):
            raise ValueError("Malformed modal pole list")
    # At exactly one Hz, treat the discarded pole as a potential duplicate.
    isolated = ~np.any(abs(fd[:,None]-kept[None,:])<=1.,axis=1)
    indices = np.flatnonzero(isolated)
    if not len(indices):
        return None
    templates = embed(unit_wave(fd[indices],decay[indices]))
    basis = nuisance_basis(kept,kept_decay)
    good, fractions, lengths, z = _conditional_projection(embed(observation),templates,basis,float(sigma))
    if not len(good):
        return None
    best = int(np.argmax(abs(z)))
    i = int(indices[good[best]])
    return dict(fd=float(fd[i]),alpha=float(decay[i]),index=i,score=float(abs(z[best])),
                signed_z=float(z[best]),signed_coefficient=float(z[best]*sigma/lengths[best]),
                projected_fraction=float(fractions[best]),eligible_count=len(good),
                nuisance_rank=int(basis.shape[1]))
