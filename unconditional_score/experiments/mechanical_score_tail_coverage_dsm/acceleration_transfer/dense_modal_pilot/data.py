"""Generate independently seeded parent panels for controlled dense modal continuation."""
import argparse
from collections import Counter
from pathlib import Path
import sys
sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
ACC = HERE.parent
sys.path.insert(0, str(ACC))
from experiment import (BASE_LIBRARY, FS, N, PROJECT, digest, np, require, read, sha, write_json,
                        write_npz)
from signals import PhysicalResponse
sys.path.insert(0, str(ACC/"long_tail_paired_pilot"))
from panel import physical_history
from study_common import load_generator, identity

SCALE = 69332.40595134764
GROUPS = ("dense5", "dense8", "guard")
SPLITS = {"train": (192,192,96), "dev": (32,32,24), "confirm": (80,80,48)}
SEEDS = {"train": 120263101, "dev": 120263102, "confirm": 120263103}
ROLES = ("structure", "orientation", "impact", "gain", "measurement_noise")


def structures(rng, branch, law, make_theta):
    while True:
        if branch == "highcount":
            for row in make_theta(rng, 32, "highcount", law):
                yield row["f"], row["zeta"]
        else:
            engine = law.global_law if branch == "global" else law.local
            data = engine.theta(rng, 64)
            for j, n in enumerate(data["mode_count"]):
                yield data["f"][j,:n].copy(), data["zeta"][j,:n].copy()


def history():
    used, files = physical_history()
    for folder in [ACC/"long_tail_paired_pilot/run01/data",
                   ACC/"long_tail_paired_pilot/pole_support_validation/forward_time/run/new/data"]:
        for zpath in sorted(folder.glob("*.npz")):
            with np.load(zpath, allow_pickle=False) as z:
                if "parent_hash" in z:
                    rows = z["parent_hash"].tolist()
                    used.update(rows)
                    files[zpath.relative_to(PROJECT).as_posix()] = dict(sha256=sha(zpath),rows=len(rows))
    return used,files


def generate(out):
    require(not any(out.glob("*")), f"Data output exists: {out}")
    gen = load_generator()
    import build_data
    require(Path(build_data.__file__).resolve() == PROJECT/"experiments/mix26_training_repair/build_data.py", "Wrong highcount generator")
    law, apparatus = gen.Law(), PhysicalResponse()
    with np.load(ACC/"run01/Q1/observations/inputs.npz",allow_pickle=False) as first:
        original_force = first["unit_force_spectrum"]
    require(np.allclose(apparatus.force_spectrum, original_force, rtol=1e-13,atol=1e-14), "Force acquisition mismatch")
    require(read(ACC/"run01/scale/SCALE.json")["a"]==SCALE,"Acceleration scale mismatch")
    used,hist = history()
    historic_count = len(used)
    sources = [Path(gen.__file__), Path(build_data.__file__), ACC/"signals.py",ACC/"experiment.py",ACC/"protocol.json",
               ACC/"run01/scale/SCALE.json",ACC/"run01/ACQUISITION.npz",
               PROJECT/"experiments/continuous_modal_broad_v1_controlled/data_law.py",
               PROJECT/"experiments/continuous_modal_local_v1/data_continuous.py",
               PROJECT/"diagnostics/posterior_path_weighting_control_v1/config.json",
               PROJECT/"diagnostics/simulation_path_replication_v1/PV1_GENERATION_SPEC.json"]
    config = dict(version=1, quotas=SPLITS, groups=GROUPS, split_seeds=SEEDS,
                  seed_sequence="[split_seed, group_index, branch_index (global=0/local=1/highcount=2), role_index]",
                  roles=ROLES, windows=dict(n=N,fs=FS,sensor=apparatus.support_records()),
                  pair_hz=4, band_hz=[10,220], sigma_range=[.003,1], nominal_snr_db=10,
                  selection="dense5 native global m5/6; dense8 MIX26 highcount conditioned on m8/9/10; for each, closest damped frequency spacing <=4Hz. guard m1-3, spacing >4Hz, alternating equal local and global parents. All fd in [10,220].",
                  effective_impulse="J times gain; highcount gain=1 per archive; global/local .75 atom at 1 plus .25 log-uniform [.125,8].",
                  history_geometry_count=historic_count,historical_sources=hist,
                  generator_sources={p.relative_to(PROJECT).as_posix():sha(p) for p in sources},
                  script_sha256=sha(HERE/"data.py"))
    out.mkdir(parents=True,exist_ok=True)
    write_json(out/"generation_protocol.json", config)
    clean_used = set()
    manifests={}
    force=FS*original_force[apparatus.force_mask]
    for split,quota in SPLITS.items():
        bundle, metadata = [], []
        summaries={}
        for gi,(group,q) in enumerate(zip(GROUPS,quota,strict=True)):
            branches = ("global","local") if group=="guard" else (("global",) if group=="dense5" else ("highcount",))
            streams={}
            count = Counter()
            for branch in branches:
                bidx=("global","local","highcount").index(branch)
                rs=[np.random.default_rng(np.random.SeedSequence([SEEDS[split],gi,bidx,k])) for k in range(len(ROLES))]
                streams[branch]=(structures(rs[0],branch,law,build_data.make_theta), *rs[1:])
            got=0
            for _ in range(2000000):
                if got==q: break
                branch = branches[got%len(branches)]
                draws, orient, hammer, gain_rng, noise_rng = streams[branch]
                f,z = next(draws)
                n=len(f)
                count["proposals"]+=1
                if (group=="guard" and n>3) or (group=="dense5" and n not in (5,6)) or (group=="dense8" and n not in (8,9,10)):
                    continue
                fd=f*np.sqrt(1-z*z)
                alpha=2*np.pi*f*z
                gap=float(min(np.diff(np.sort(fd)))) if n>1 else None
                if np.min(fd)<10 or np.max(fd)>220 or (gap is not None and (gap<=4.)!=(group!="guard")):
                    continue
                Q,R=np.linalg.qr(orient.standard_normal((n,n)))
                Q*=np.where(np.diag(R)<0,-1.,1.)
                J=float(gen.drawJ(hammer,1)[0])
                gain=(float(np.exp(gain_rng.uniform(np.log(.125),np.log(8.)))) if branch!="highcount" and gain_rng.random()<.25 else 1.)
                imp=J*gain
                r=gen.G*Q[0]*Q[-1]/np.sqrt(1+.2*(n-1))
                components=apparatus.ideal_responses(f,z,r,imp)[1]
                x=(components.sum(axis=0)/SCALE).astype(np.float32)
                sd=np.float32(np.linalg.norm(x.astype(float))/np.sqrt(N*10.))
                if not .003<=sd<=1.:
                    count["sigma_rejected"]+=1
                    continue
                parent=f"DM-{split}-{group}-{got:04d}"
                geometry=identity(f,z,Q)
                clean_sha=digest(x)
                require(geometry not in used and clean_sha not in clean_used, "Parent or clean duplicate")
                used.add(geometry); clean_used.add(clean_sha)
                noise=noise_rng.standard_normal(N,dtype=np.float32)
                noisy=x+sd*noise
                H=np.fft.rfft(x.astype(float)*SCALE)[apparatus.force_mask]/(force*imp)
                modes=np.fft.rfft(components,axis=-1)[:,apparatus.force_mask]/(force[None,:]*imp)
                closure=np.linalg.norm(H-modes.sum(axis=0))/np.linalg.norm(H)
                require(closure<1e-6 and np.isfinite(noisy).all(),"FRF closure")
                metadata.append(dict(parent=parent,branch=branch,group=group,geometry_sha256=geometry,
                       clean_sha256=clean_sha,noise_sha256=digest(noise),f_n=f.tolist(),zeta=z.tolist(),Q=Q.tolist(),
                       J=J,gain=gain,gap_hz=gap,proposal_index=count["proposals"]-1,realized_snr_db=float(20*np.log10(np.linalg.norm(x.astype(float))/np.linalg.norm((noisy-x).astype(float)))),
                       clean_frf_closure=float(closure)))
                def pad(values):
                    return np.pad(values,(0,10-n))
                bundle.append(dict(x=x,noisy=noisy,sigma=sd,fd=pad(fd),alpha=pad(alpha),residues=pad(r),impulse=imp,n_modes=n,
                                   group=group,parent=parent,branch=branch,geometry_sha256=geometry,
                                   mode_peak=pad(abs(modes).max(axis=1))))
                got+=1
                count["accepted_"+branch]+=1
            require(got==q,f"Proposal budget exhausted {split}/{group}")
            summaries[group]=dict(count)
        archive=out/(split+".npz")
        write_npz(archive,**{k:np.asarray([r[k] for r in bundle]) for k in bundle[0]})
        write_json(out/(split+"_parents.json"),metadata)
        counts=Counter((r["group"],r["n_modes"]) for r in bundle)
        manifests[split]=dict(npz_sha256=sha(archive),json_sha256=sha(out/(split+"_parents.json")),rows=len(bundle),
                              generation=summaries,group_order_counts={f"{g}/{n}":v for (g,n),v in sorted(counts.items())},
                              max_frf_closure=max(row["clean_frf_closure"] for row in metadata),
                              realized_snr_range=[min(row["realized_snr_db"] for row in metadata),max(row["realized_snr_db"] for row in metadata)])
        print(split,len(bundle),summaries,flush=True)
    require(len(clean_used)==len(used)-historic_count==sum(sum(q) for q in SPLITS.values()),"Parent identity inconsistency")
    write_json(out/"manifest.json",dict(splits=manifests,unique_new_parents=len(clean_used),
               geometry_overlap_with_checked_history=0,max_clean_frf_residual=max(v["max_frf_closure"] for v in manifests.values())))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,default=HERE/"data")
    generate(parser.parse_args().out)

