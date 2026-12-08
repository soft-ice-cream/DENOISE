"""Force-referenced SISO accelerance panels built directly from sealed time histories."""
import hashlib
import json
from functools import lru_cache
from pathlib import Path
import sys

import numpy as np


HERE = Path(__file__).resolve().parent
ACC = HERE.parent
PROJECT = ACC.parents[2]
REVIEW = ACC / "all_mode_review"
RUN = ACC / "run01"
OBS = RUN / "Q1/observations"
PARENTS = RUN / "Q1/parents"
PILOT = ACC / "long_tail_paired_pilot"
NEW = PILOT / "pole_support_validation/forward_time/run/new"
SCALE = RUN / "scale/SCALE.json"
GAIN = PROJECT / "diagnostics/pure_v2_4s_pilot/SCALE_V2_CALIBRATION.json"
QMAN = REVIEW / "run/broad_sources.json"
LMAN = REVIEW / "run/latest_sources.json"
sys.path.insert(0, str(REVIEW))
import reconstruction as acq


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def sha(path):
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            value.update(chunk)
    return value.hexdigest()


def expect(condition, message):
    if not condition:
        raise ValueError(message)


@lru_cache(maxsize=1)
def verify_sources():
    """Read only inputs needed by this fit. Compare with sealed upstream digests."""
    log = {}
    def check(path, expected):
        key = path.relative_to(PROJECT).as_posix()
        if key not in log:
            log[key] = sha(path)
        expect(log[key] == expected, f"Changed source {key}")

    previous = read(ACC / "fixed_pole_comparison/run/SOURCE_MANIFEST.json")["files_sha256"]
    for f in [QMAN, LMAN, REVIEW / "reconstruction.py"]:
        check(f, previous[f.relative_to(PROJECT).as_posix()])
    qm, lm = read(QMAN), read(LMAN)
    source = {**{Path(k).as_posix():v for k,v in lm["files"].items()}, **qm["files_sha256"]}
    cfg = read(ACC / "protocol.json")
    for path in [ACC / "protocol.json", ACC / "signals.py", RUN / "ACQUISITION.npz",
                 SCALE, GAIN, OBS / "inputs.npz", OBS / "B0.npz", OBS / "responses.json",
                 PARENTS / "parents.json", PARENTS / "clean.npz",
                 PROJECT / cfg["checkpoint"]["B0"], PILOT / "run01/A/last.pt",
                 NEW / "data/confirm.npz", NEW / "data/confirm.json", NEW / "data/confirm_seal.json",
                 NEW / "data/PROVENANCE.json", NEW / "predictions/confirm.npz"]:
        check(path, source[path.relative_to(PROJECT).as_posix()])
    b0 = read(OBS / "B0.json")
    a = read(NEW / "predictions/confirm.json")
    for path in [OBS / "B0.json", NEW / "predictions/confirm.json"]:
        log[path.relative_to(PROJECT).as_posix()] = sha(path)
    scale = read(SCALE)["a"]
    expect(b0["input_sha256"] == source[(OBS / "inputs.npz").relative_to(PROJECT).as_posix()]
           and b0["prediction_sha256"] == source[(OBS / "B0.npz").relative_to(PROJECT).as_posix()]
           and b0["scales"]["a"] == scale, "Q1 inference identity")
    expect(a["data_sha256"] == source[(NEW / "data/confirm.npz").relative_to(PROJECT).as_posix()]
           and a["output_sha256"] == source[(NEW / "predictions/confirm.npz").relative_to(PROJECT).as_posix()]
           and a["checkpoint_sha256"] == source[(PILOT / "run01/A/last.pt").relative_to(PROJECT).as_posix()],
           "latest inference identity")
    expect(a["ema_sha256"] == lm["network_ema_sha256"] and b0["ema_sha256"] == qm["model_ema_sha256"],
           "EMA identity")
    expect(lm["scale"] == qm["scale"] == scale and read(GAIN)["gain"] == lm["gain"],
           "frozen scale/gain identity")
    return dict(files_sha256=log, scale=scale, gain=lm["gain"], model_ema_sha256={
        "q1_B0": b0["ema_sha256"], "latest_A": a["ema_sha256"]},
        bins=841, fs_hz=512, samples=2048, frequency_range_hz=[10,220],
        frf="rfft(physical acceleration)[mask] / (512 * signed effective impulse * force_spectrum_unit[mask])",
        residues="Signed acceleration transfer modal residues; fixture/generator gain included, hammer impulse excluded.")


@lru_cache(maxsize=1)
def grid():
    physical = acq.apparatus()
    with np.load(OBS / "inputs.npz", allow_pickle=False) as z:
        force = z["unit_force_spectrum"]
    with np.load(PARENTS / "clean.npz", allow_pickle=False) as z:
        expect(np.array_equal(force, z["unit_force_spectrum"]), "Archived hammer spectra differ")
    expect(np.allclose(force, physical.force_spectrum, rtol=1e-13, atol=1e-14),
           "Forward hammer spectrum disagrees with archived spectrum")
    bins = acq.FREQ[physical.force_mask]
    expect(np.array_equal(bins, np.arange(10, 220.25, .25)), "Frozen force mask/grid changed")
    return bins, physical.force_mask, 1 / (acq.FS * force[physical.force_mask])


def make_record(meta, clean, raw, model, clean_cache):
    bins, mask, unit = grid()
    imp = float(meta["impulse"])
    expect(np.isfinite(imp) and imp != 0, "Invalid impulse")
    key = meta["parent"], meta["state"]
    if key not in clean_cache:
        h_clean = np.fft.rfft(clean)[mask] * (unit / imp)
        template, _ = acq.designs(tuple(map(float, meta["fd"])), tuple(map(float, meta["alpha"])))
        expected = np.fft.rfft(template @ meta["residues"])[mask] * unit
        err = float(np.linalg.norm(expected-h_clean) / np.linalg.norm(h_clean))
        expect(np.isfinite(err) and err < 5e-5, f"Physical FRF reference failed for {key}: {err}")
        clean_cache[key] = h_clean, err
    h_clean, closure = clean_cache[key]
    expect(np.isfinite(raw).all() and np.isfinite(model).all(), "Nonfinite acceleration")
    return dict(**meta, freq=bins, frfs=dict(clean=h_clean, raw=np.fft.rfft(raw)[mask]*(unit/imp),
                                             model=np.fft.rfft(model)[mask]*(unit/imp)),
                clean_frf_relative_closure=closure)


def q1_records(manifest):
    meta = read(OBS / "responses.json")
    parents = {p["id"]:p for p in read(PARENTS / "parents.json")}
    with np.load(OBS / "inputs.npz", allow_pickle=False) as z:
        valid, queries, ids = z["valid"], z["query"], z["query_id"]
        clean, noisy, snrs = z["clean"], z["noisy"][:,1].copy(), z["realized_snr"][:,1]
    with np.load(OBS / "B0.npz", allow_pickle=False) as p:
        expect(np.array_equal(valid, p["valid"]) and np.array_equal(ids, p["query_id"]), "Q1 row identity")
        model = p["denoised"][:,1].copy()
    selected = {i for i,m in enumerate(meta) if m["use"] == "primary" and m["state"] == "positive"}
    expect(len(selected) == len(parents) == 640, "Q1 positive population")
    for i in selected:
        m = meta[i]
        parent = parents[m["id"]]
        expect(hashlib.sha256(clean[i].tobytes()).hexdigest() == m["response_sha256"] == parent["clean_sha256"],
               "Q1 clean identity")
        for k in ("parent_hash", "fd_hz", "decay", "effective_impulse", "beta", "gamma"):
            expect(m[k] == parent[k], f"Q1 mechanical metadata mismatch: {k}")
    cache = {}
    for j, (i, snr, rep) in enumerate(queries):
        if i not in selected or not valid[j,1]:
            continue
        m = meta[i]
        expect(str(ids[j]) == f"{m['id']}/positive/{snr}/{rep}", "Q1 record order")
        row = dict(id=str(ids[j]), panel="q1", parent=m["id"], rep=int(rep), snr=int(snr),
                   actual_snr_db=float(snrs[j]), group=m["family"], branch=m["branch"],
                   state="on", model="B0", fd=np.asarray(m["fd_hz"]), alpha=np.asarray(m["decay"]),
                   impulse=m["effective_impulse"], target=int(m["weak_index"][1]) if m["modes"]>1 else -1,
                   strong=int(np.argmax(m["mode_peaks"][1])),
                   residues=np.asarray(m["beta"])*m["gamma"]*m["engine_output_gain"])
        yield make_record(row, clean[i,1].astype(float), noisy[j].astype(float)*manifest["scale"],
                          model[j].astype(float)*manifest["scale"], cache)


def latest_records(manifest):
    rows = read(NEW / "data/confirm.json")
    with np.load(NEW / "data/confirm.npz", allow_pickle=False) as z:
        ids, x, target_wave = z["id"].astype(str), z["x"], z["target"]
    with np.load(NEW / "predictions/confirm.npz", allow_pickle=False) as z:
        expect(np.array_equal(z["id"], ids) and list(z["arms"]) == ["raw", "A"], "Latest prediction order")
        waves = z["waves"]
    expect(list(ids) == [m["id"] for m in rows] and len(rows) == 480, "Latest parent order")
    scale = manifest["scale"]
    cache = {}
    for i, m in enumerate(rows):
        modes = np.arange(m["modes"])
        q = np.asarray(m["Q"])
        beta = manifest["gain"] * q[0] * q[-1] / np.sqrt(1 + .2*(len(modes)-1))
        for off in (False, True):
            target = m["target_index"]
            if off and target < 0:
                continue
            active = modes[modes != target] if off else modes
            state = "off" if off else "on"
            clean = (x[i]-target_wave[i] if off else x[i]).astype(float) * scale
            for rep in (0,1):
                raw, model = waves[i,rep,int(off)].astype(float) * scale
                row = dict(id=f"{ids[i]}/{state}/10/{rep}", panel="latest", parent=str(ids[i]), rep=rep,
                           snr=10, actual_snr_db=float(20*np.log10(np.linalg.norm(clean)/np.linalg.norm(raw-clean))),
                           group=m["group"], branch=m["branch"], state=state, model="A",
                           fd=np.asarray(m["fd"])[active], alpha=np.asarray(m["alpha"])[active],
                           impulse=m["effective_impulse"], target=int(np.flatnonzero(active==target)[0]) if target in active else -1,
                           strong=int(np.flatnonzero(active==m["strong_index"])[0]) if m["strong_index"] in active else -1,
                           residues=beta[active])
                yield make_record(row, clean, raw, model, cache)


def iter_records(panel):
    """Truth and clean references are for scoring only. Blind fitting receives freq and one FRF."""
    reader = {"q1":q1_records, "latest":latest_records}[panel]
    yield from reader(verify_sources())

