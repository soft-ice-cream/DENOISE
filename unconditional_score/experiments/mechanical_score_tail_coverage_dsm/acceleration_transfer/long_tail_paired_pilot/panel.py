"""Native mechanical draws with frozen time-domain accelerance, normalization and disjoint purposes."""

import argparse
from collections import Counter
import json
from pathlib import Path
import sys
import time

sys.dont_write_bytecode = True
OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(OUT.parent))
from experiment import (BASE_LIBRARY, FS, HISTORICAL, N, PROJECT, TAIL, digest, np, read, require,
                        sha, verified, write_json, write_npz)
from signals import PhysicalResponse
from study_common import identity, load_generator

DATA = OUT / "run01/data"
SOURCE = OUT.parent / "run01"
ROOT_SEED = 2026120207
SCALE = 69332.40595134764
BRANCHES = ("local", "global")
GROUPS = ("natural", "target2", "target_high", "singleton")
QUOTAS = {"train": (512, 256, 256, 0), "tune": (32, 16, 16, 0),
          "calibration": (0, 0, 0, 160), "confirm": (96, 96, 96, 96)}
CONFIG = dict(seed=ROOT_SEED, split_order=list(QUOTAS), group_order=GROUPS, quotas=QUOTAS,
              branch_order=BRANCHES, rng_roles=("structural_parameters", "orientation", "impulse", "gain", "target"),
              sigma_support=[.003, 1.], rms_snr_db=10,
              support="all controlled, calibration and confirmation rows",
              target_order={"target2":[2], "target_high":[5,6]}, alpha_max=1.,
              isolated_accelerance_peak_ratio=[.05, .40], target_fd_hz=[10.,220.],
              choose="uniform among eligible individual modes of one native draw",
              ordinary_train_branch="exactly half local and half global", proposal_block=256,
              max_proposals_per_group=2000000, normalization=SCALE)


def physical_history():
    """Collect canonical f/zeta/Haar hashes; include T0 finite library and B0 auxiliary batches."""
    sources = {}
    hashes = set()

    def add(path, values):
        values = list(values)
        sources[str(path.relative_to(PROJECT))] = dict(sha256=sha(path), rows=len(values))
        hashes.update(values)

    with np.load(HISTORICAL, allow_pickle=False) as bank:
        add(HISTORICAL, bank["geometry_sha256"].tolist())
    for path in sorted(BASE_LIBRARY.glob("*.jsonl")):
        rows = (json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line)
        add(path, (identity(*(np.asarray(p[k]) for k in ("f_hz", "zeta", "Q"))) for p in rows))
    for path in sorted(SOURCE.rglob("parents.json")):
        add(path, (p["parent_hash"] for p in read(path)))
    for path in sorted((TAIL/"modal_parameter_supervision_pilot/run01").glob("*/IDENTITIES.json")):
        add(path, read(path)["geometry"])
    for path in sorted(OUT.parent.glob("frf*/CASE_PARAMETERS.json")):
        rows = read(path).values()
        add(path, (identity(*(np.asarray(p[k]) for k in ("f_hz", "zeta", "Q"))) for p in rows))
    return hashes, sources


class Stream:
    def __init__(self, law, split, group, branch):
        stem = [ROOT_SEED, list(QUOTAS).index(split), GROUPS.index(group), BRANCHES.index(branch)]
        self.shape, self.basis, self.impulse, self.gain, self.choice = [
            np.random.default_rng(np.random.SeedSequence(stem+[i])) for i in range(5)]
        self.law = law.local if branch == "local" else law.global_law
        self.batch, self.offset = None, CONFIG["proposal_block"]

    def next(self):
        if self.offset == CONFIG["proposal_block"]:
            self.batch = self.law.theta(self.shape, CONFIG["proposal_block"])
            self.offset = 0
        j = self.offset
        self.offset += 1
        m = int(self.batch["mode_count"][j])
        return self.batch["f"][j,:m], self.batch["zeta"][j,:m], j


def generate_group(split, group, quota, gen, law, acq, reserved):
    streams = {b:Stream(law,split,group,b) for b in BRANCHES}
    counts = {b:Counter() for b in BRANCHES}
    ready, targets, meta = [], [], []
    for ordinal in range(CONFIG["max_proposals_per_group"]):
        if len(meta) == quota:
            break
        branch = BRANCHES[(len(meta) if group=="natural" else ordinal)%2]
        stream, log = streams[branch], counts[branch]
        f, z, cursor = stream.next()
        m = len(f)
        fd = f*np.sqrt(1.-z*z)
        alpha = 2*np.pi*f*z
        log["proposed"] += 1
        targeted = group in ("target2","target_high")
        if group=="singleton" and m!=1 or targeted and m not in CONFIG["target_order"][group]:
            log["order_rejected"] += 1
            continue
        valid = (alpha <= 1.) & (fd>=10.) & (fd<=220.)
        if targeted and not np.any(valid):
            log["native_persistence_rejected"] += 1
            continue
        q, r = np.linalg.qr(stream.basis.standard_normal((m, m)))
        q *= np.where(np.diag(r) < 0., -1., 1.)
        J = float(gen.drawJ(stream.impulse,1)[0])
        gain = float(np.exp(stream.gain.uniform(np.log(.125),np.log(8.)))) if stream.gain.random()<.25 else 1.
        residue = q[0]*q[-1]/np.sqrt(1.+.2*(m-1))
        physical = acq.ideal_responses(f,z,gen.G*residue,J*gain)[1]
        clean = physical.sum(axis=0).astype(np.float32)
        sigma = float(np.sqrt(np.mean(clean.astype(float)**2))/SCALE/np.sqrt(10.))
        if (targeted or split in ("confirm","calibration")) and not .003<=sigma<=1.:
            log["sigma_rejected"] += 1
            continue
        h = np.fft.rfft(physical,axis=-1)[:,acq.force_mask]/(FS*J*gain*acq.force_spectrum[acq.force_mask])
        peaks = np.max(np.abs(h),axis=-1)
        strong = int(np.argmax(peaks))
        ratio = peaks/peaks[strong]
        ti = -1
        if targeted:
            candidates = np.flatnonzero(valid & (ratio>=.05) & (ratio<=.40))
            if not len(candidates):
                log["isolated_peak_ratio_rejected"] += 1
                continue
            ti = int(stream.choice.choice(candidates))
        geometry = identity(f,z,q)
        require(geometry not in reserved, "Repeated structure in historical or current parents")
        reserved.add(geometry)
        sid = f"LT-{split}-{group}-{len(meta):04d}"
        x = (clean.astype(float)/SCALE).astype(np.float32)
        s = ((physical[ti].astype(np.float32).astype(float)/SCALE).astype(np.float32)
             if ti>=0 else np.zeros_like(x))
        require(np.isfinite(x).all() and np.isfinite(s).all(), "Invalid physical readout")
        ready.append(x)
        targets.append(s)
        meta.append(dict(id=sid, group=group, branch=branch, parent_hash=geometry, modes=m,
                         f_hz=f.tolist(), zeta=z.tolist(), fd=fd.tolist(), alpha=alpha.tolist(),
                         Q=q.tolist(), J=J, global_gain=gain, effective_impulse=J*gain, strong_index=strong,
                         target_index=ti, true_ratio=float(ratio[ti]) if ti>=0 else 0., mode_peaks=peaks.tolist(),
                         nominal_sigma_10db=sigma, proposal_ordinal=ordinal,
                         latent={k:np.asarray(v[cursor]).tolist() for k,v in stream.batch.items()},
                         physical_clean_sha256=digest(clean)))
        log["accepted"] += 1
    require(len(meta)==quota, f"Support cap reached in {split}/{group}: {counts}")
    print(split,group,quota,"proposals",sum(c["proposed"] for c in counts.values()),flush=True)
    return ready, targets, meta, counts


def emit(split, gen, law, acq, reserved):
    corpus, targets, rows, audit = [],[],[],{}
    for group, n in zip(GROUPS,QUOTAS[split],strict=True):
        if n:
            x, s, m, c = generate_group(split, group, n, gen, law, acq, reserved)
            corpus.extend(x)
            targets.extend(s)
            rows.extend(m)
            audit[group] = c
    def column(name):
        return np.asarray([r[name] for r in rows])
    def padded(name):
        return np.stack([np.pad(np.array(r[name]), (0,6-r["modes"])) for r in rows])
    fields = {k:column(k) for k in ("id","group","branch","parent_hash","modes","target_index","strong_index",
                                    "effective_impulse","true_ratio","nominal_sigma_10db")}
    fields.update({k:padded(k) for k in ("fd","alpha","mode_peaks")})
    fields.update(x=np.stack(corpus), target=np.stack(targets))
    dst = DATA/f"{split}.npz"
    metadata = DATA/f"{split}.json"
    write_json(metadata, rows)
    write_npz(dst, **fields)
    info = dict(rows=len(rows), shapes={k:list(a.shape) for k,a in fields.items()},
                npz_sha256=sha(dst), json_sha256=sha(metadata), group_coverage={g:{
                "order":dict(Counter(int(r["modes"]) for r in rows if r["group"]==g)),
                "branch":dict(Counter(r["branch"] for r in rows if r["group"]==g))}
                for g in sorted(set(fields["group"]))}, proposal_counts=audit)
    for g, coverage in info["group_coverage"].items():
        selected=[r for r in rows if r["group"]==g and r["target_index"]>=0]
        for field, name in (("fd","target_frequency_range_hz"),("alpha","target_decay_range_per_s")):
            values=[r[field][r["target_index"]] for r in selected]
            coverage[name]=[min(values),max(values)] if values else []
        ratios=[r["true_ratio"] for r in selected]
        coverage["target_peak_ratio_range"]=[min(ratios),max(ratios)] if ratios else []
    write_json(DATA/f"{split}_seal.json", info)
    return info


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--splits", nargs="+", choices=QUOTAS, default=list(QUOTAS))
    args=parser.parse_args()
    started=time.monotonic()
    gen=load_generator()
    law, acq = gen.Law(), PhysicalResponse()
    require(read(SOURCE/"scale/SCALE.json")["a"]==SCALE, "Acceleration scale differs")
    occupied, sources = physical_history()
    declaration=dict(settings=CONFIG,historical_inputs=sources, historical_unique=len(occupied),
                     physical_source_sha256=sha(OUT.parent/"signals.py"),
                     generator_source_sha256=sha(Path(gen.__file__)), panel_code_sha256=sha(Path(__file__)))
    lock=DATA/"generation_protocol.json"
    if lock.exists():
        require(json.dumps(read(lock),sort_keys=True)==json.dumps(declaration,sort_keys=True), "Panel generation lock changed")
    else:
        write_json(lock,declaration)
    manifests={}
    for split in QUOTAS:
        done=DATA/f"{split}_seal.json"
        if done.exists():
            info=read(done)
            verified(DATA/f"{split}.npz",info["npz_sha256"])
            verified(DATA/f"{split}.json",info["json_sha256"])
            with np.load(DATA/f"{split}.npz",allow_pickle=False) as bank:
                ids=set(bank["parent_hash"].tolist())
                require(len(ids)==info["rows"] and occupied.isdisjoint(ids),"Sealed panel collision")
                occupied.update(ids)
            manifests[split]=info
        elif split in args.splits:
            manifests[split]=emit(split,gen,law,acq,occupied)
    write_json(DATA/"PANEL_MANIFEST.json",dict(protocol_sha256=sha(lock),
               splits={k:dict(count=v["rows"],sha256=v["npz_sha256"],seal_sha256=sha(DATA/f"{k}_seal.json"))
                       for k,v in manifests.items()}, seconds_this_process=time.monotonic()-started))


if __name__=="__main__":
    main()
