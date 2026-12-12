"""Seal independent, disjoint cohorts from explicitly conditional generator draws."""

from collections import Counter

import numpy as np

from study_common import (
    GAIN_NAMES, N, OLD, ROOT, SCALE, archive, digest, gain_group, identity, load_generator,
    read, require, save, sha, structure_group, table, truth,
)

REJECTION_CAP = 32768


def accept_parent_rows(law, branch, count, predicate, rng):
    accepted = []
    tried = 0
    source = law.local if branch == "local" else law.global_law
    while len(accepted) < count and tried < REJECTION_CAP:
        size = min(256, max(count-len(accepted),32), REJECTION_CAP-tried)
        sample = source.theta(rng,size)
        for k,m in enumerate(sample["mode_count"]):
            f = sample["f"][k,:m]
            z = sample["zeta"][k,:m]
            tried += 1
            if predicate(f,z):
                accepted.append(dict(source=branch,m=int(m),f=f,zeta=z,
                    latent={key:np.asarray(v[k]).tolist() for key,v in sample.items()}))
                if len(accepted)==count:
                    break
    require(len(accepted)==count, f"Rejection cap with {len(accepted)}/{count} eligible {branch} parents")
    return accepted,tried


def draw_gain(rng, n, stratum):
    if stratum == "unconditional":
        test = rng.random(n)<.25
        lo,hi = .125,8.
    elif stratum == "regular":
        # 1 is an atom of mass 0.75 in an interval of total mass 0.875.
        test = rng.random(n)<1/7
        lo,hi = .125,1.
    else:
        test = np.ones(n,dtype=bool)
        lo,hi = (1.,4.) if stratum=="raised" else (4.,8.)
    gain=np.where(test,np.exp(rng.uniform(np.log(lo),np.log(hi),n)),1.)
    if stratum in GAIN_NAMES:
        require(all(gain_group(g)==stratum for g in gain),"Conditional gain escaped its support")
    return gain,test


def strata_for(cohort, main, near):
    if cohort=="weighted_PG":
        return [dict(c,branch="local" if c["structure"]=="local" else "global",
                     condition=c["structure"]) for c in main["cells"]]
    n=(main["natural_sanity"]["parents"] if cohort=="natural_sanity" else near["parents"])//2
    condition="near" if cohort=="near_challenge" else "all"
    return [dict(id=f"{b}/{condition}",branch=b,condition=condition,parents=n,
                 probability=.5,gain="unconditional",weight_per_parent=.5/n,weight_per_query=.5/(n*4))
            for b in ("local","global")]


def seal_cohort(cohort, key, main, near, history):
    gen=load_generator()
    law=gen.Law()
    records, clean, logs, branches, waves, sample_ids = [], [], [], [], [], []
    parent_slot, query_weight, parent_sha256, cohort_ids = [], [], [], []
    head=near["seed"] if cohort=="near_challenge" else main["seed"]
    limit=main["regularity"]
    stratum_indices=[]
    for index, st in enumerate(strata_for(cohort,main,near)):
        def rng(purpose):
            return np.random.default_rng(np.random.SeedSequence([head,key,index,purpose]))

        def predicate(f,z):
            label=st["condition"]
            if label=="near":
                return len(f)>=2 and np.min(np.diff(f*np.sqrt(1-z**2)))<=4.
            return label=="all" or structure_group(st["branch"],f)==label

        structure_rng=rng(1)
        theta,attempts=accept_parent_rows(law,st["branch"],st["parents"],predicate,structure_rng)
        h,det=law.h(theta,structure_rng)
        J=gen.drawJ(rng(2),2*len(theta))
        scale_gain,boost=draw_gain(rng(3),2*len(theta),st["gain"])
        impulse=(J*scale_gain).reshape(-1,2)
        w=(h[:,None,:]*impulse[:,:,None]/SCALE).astype(np.float32)
        require(np.isfinite(w).all() and np.all(w[:,:,0]==0) and np.all(np.any(w!=0,axis=-1)),
                f"Unexpected waveform values in {cohort}/{st['id']}")
        start=len(parent_sha256)
        for j,(r,d) in enumerate(zip(theta,det,strict=True)):
            ph=identity(d["f"],d["zeta"],d["Q"])
            p=start+j
            parent_id=f"{cohort}:parent:{p:04d}"
            parent_sha256.append(ph)
            branches.append(st["branch"])
            stratum_indices.append(index)
            for k in range(2):
                sid=f"{cohort}:{p:04d}:{k}"
                q=w[j,k].astype(float)
                crc=digest(w[j,k])
                clean_rms=float(np.sqrt(np.mean(q*q)))
                l=2*j+k
                row=dict(cohort=cohort, stratum=st["id"], stratum_index=index, parent_id=parent_id,
                    parent_index=p,parent_sha256=ph, sample_id=sid,branch=st["branch"],
                    clean_sha256=crc, template_id=int(r["latent"]["anchor_template_id"]),
                    m=len(d["f"]),f_hz=d["f"].tolist(),zeta=d["zeta"].tolist(),Q=d["Q"].tolist(),
                    beta=d["beta"].tolist(),gamma=d["gamma"].tolist(),J=float(J[l]),
                    overall_gain=float(scale_gain[l]),boosted=bool(boost[l]),impulse_area=float(impulse[j,k]),
                    clean_rms=clean_rms, high_rms=clean_rms>=limit["tail_RMS_ge_PT_P99"],
                    beyond_pt_max=clean_rms>limit["beyond_PT_max"],
                    design_joint_mass=st["probability"], weight_per_parent=st["weight_per_parent"],
                    weight_per_query=st["weight_per_query"])
                exact=truth(row)
                require(np.linalg.norm(q-exact["wave"])/np.linalg.norm(q)<5e-8,"Frozen waveform origin mismatch")
                records.append(row)
                clean.append(w[j,k])
                waves.append(crc)
                sample_ids.append(sid)
                parent_slot.extend([p,p])
                query_weight.extend([st["weight_per_query"]]*2)
                cohort_ids.extend([f"{sid}:noise:{i}" for i in range(2)])
        logs.append(dict(cohort=cohort,stratum=st["id"],candidate_rows_consumed=attempts,
                         eligible_parents=len(theta),target_mass=st["probability"]))
    require(len(set(parent_sha256))==len(parent_sha256) and len(set(waves))==len(waves),
            f"Duplicate parent or clean inside {cohort}")
    for label,hp,hx in history:
        require(not set(parent_sha256)&hp and not set(waves)&hx, f"{cohort} overlaps {label}")
    history.append((cohort,set(parent_sha256),set(waves)))
    require(np.isclose(np.sum(query_weight),1,atol=1e-15,rtol=0),"Observation weights do not sum to one")
    epsilon=np.random.default_rng(np.random.SeedSequence([head,key,4])).standard_normal((len(cohort_ids),N))
    args=dict(clean=np.stack(clean),sample_id=np.array(sample_ids),clean_index=np.repeat(np.arange(len(clean)),2),
              epsilon=epsilon, query_id=np.array(cohort_ids), query_weight=np.array(query_weight),
              parent_index=np.array(parent_slot),parent_sha256=np.array(parent_sha256),
              branch=np.array(branches),parent_stratum=np.array(stratum_indices))
    data=ROOT/f"results/{cohort}_INPUTS.npz"
    meta=ROOT/f"audit/{cohort}_METADATA.json"
    archive(data,**args)
    save(meta,records)
    table(ROOT/f"audit/{cohort}_SELECTION.csv",logs)
    return dict(parent_count=len(parent_sha256), clean_count=len(clean),queries=len(cohort_ids),
        input_sha256=sha(data),metadata_sha256=sha(meta),candidate_rows=sum(r["candidate_rows_consumed"] for r in logs),
        high_rms_parents=len({r["parent_id"] for r in records if r["high_rms"]}),
        beyond_pt_max_parents=len({r["parent_id"] for r in records if r["beyond_pt_max"]}),
        stratum_counts=dict(Counter(r["stratum"] for r in records[::2])))


def seal_all(main,near,history):
    old=read(OLD/"audit/PANEL_METADATA.json")
    history.append(("old 64-parent paired panel",{r["parent_sha256"] for r in old},
                    {r["clean_sha256"] for r in old}))
    evidence={}
    for key,cohort in enumerate(("near_challenge","weighted_PG","natural_sanity")):
        evidence[cohort]=seal_cohort(cohort,key,main,near,history)
        print(f"Sealed {cohort}: {evidence[cohort]['parent_count']} parents",flush=True)
    save(ROOT/"audit/CONFIRMATION_INPUTS.json",evidence)
    return evidence
