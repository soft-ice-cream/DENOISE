"""Build frozen continuous parents and a paired multi-grid observation stream."""

from hashlib import sha256
import json
import sys

from v14_grid_common import (
    ACC, ANCHOR, RUN, SCALE, TRAIN_GRIDS, V13, check, np, read_json, read_npz, sha_file,
    source_hashes, support, verify_file, verify_sources, write_json,
)
from v14_acquisition import acquisition
from v12_confirm import historical_identity
from v13_common import V12
from v6_common import write_npz
from v6_panels import retrain_ancestry
from v5_panels import teacher_inventory
from v3_common import key_seed
from prepare import waveform_key
import v6_panels
from scipy.signal import resample_poly

DATA = RUN / "data"
DATA_ROOT = 202612081411
TRAIN_NOISE = 202612081412
DEVELOPMENT_NOISE = 202612081413
MIXTURE = {"P1": 2000, "P2": 2000, "P3": 1600, "P4": 2400}
BALANCED_MIXTURE = dict.fromkeys(MIXTURE, 2000)


def physics_history():
    known, offsets, signatures = historical_identity()
    for run in (V12, V13):
        marker = run / "data/confirm/seal.json"
        if not marker.exists():
            continue
        signatures[str(marker)] = sha_file(marker)
        for name, item in read_json(marker)["panels"].items():
            source = item["fingerprints"]
            verify_file(source["file"], source["sha256"])
            values = read_json(source["file"])
            known[name] = set(values["parent"]), set(values["wave"])
            offsets.update(draw["offset"] for draw in item["draws"])
            signatures[source["file"]] = source["sha256"]
    return known, offsets, signatures


def enroll_physics(name, counts, extra=None):
    """Reuse the established mechanical law and parent/waveform identity checks."""
    reserved, offsets, hashes = physics_history()
    if extra:
        reserved.update(extra)
    saved = sys.path.copy()
    previous_data, previous_roots = v6_panels.DATA, v6_panels.DATA_ROOTS
    try:
        sys.path.insert(0, str(ACC))
        from experiment import ACQUISITION, BASE_LIBRARY, HISTORICAL, HISTORY_SRC, PROJECT, READERS, TAIL
        sys.path[:0] = [str(directory) for directory in (READERS, ACQUISITION, HISTORY_SRC, TAIL, PROJECT)]
        from signals import Panels, PhysicalResponse, quotas
        from study_common import load_generator

        reference = next(row for row in read_json(BASE_LIBRARY/"manifest.json")["sets"] if row["name"] == "train")
        generator = Panels(PhysicalResponse(), load_generator(), reference)
        teachers, teacher_hashes = teacher_inventory(BASE_LIBRARY, HISTORICAL, generator)
        ancestors, ancestor_hashes = retrain_ancestry()
        reserved.update({**teachers, **ancestors})
        eligible = ACC / "run01/ELIGIBILITY.json"
        v6_panels.DATA = DATA
        v6_panels.DATA_ROOTS = {name: key_seed(DATA_ROOT, name)}
        parents, identities, draws = v6_panels.enroll(
            generator, name, name, quotas(read_json(eligible), counts), reserved, offsets)
    finally:
        sys.path[:] = saved
        v6_panels.DATA, v6_panels.DATA_ROOTS = previous_data, previous_roots
    return parents, identities, dict(draws=draws, sources={**hashes, **teacher_hashes, **ancestor_hashes,
                                                          str(eligible): sha_file(eligible)})


def generic_parents(group, count, name):
    rng = np.random.default_rng(key_seed(DATA_ROOT, name, group))
    parents = []
    for _ in range(count):
        if group == "P1":
            harmonics = int(rng.integers(1, 9))
            center = rng.uniform(13., 105.)
            narrow = rng.random() < .5
            freq = rng.uniform(max(7., center-5.), center+5., harmonics) if narrow else rng.uniform(7., 115., harmonics)
            alpha = np.zeros(harmonics)
            times = [0.]
            mod = [rng.uniform(.1, 2.7), rng.uniform(0., .35)]
        elif group == "P2":
            harmonics = int(rng.integers(1, 7))
            freq = rng.uniform(11., 160., harmonics)
            zeta = rng.uniform(.002, .08, harmonics)
            alpha = 2*np.pi*freq*zeta/np.sqrt(1.-zeta**2)
            times = [rng.uniform(0., .4)]
            mod = [0., 0.]
        else:
            harmonics = int(rng.integers(1, 4))
            freq = rng.uniform(22., 130., harmonics)
            alpha = rng.uniform(20., 75., harmonics)
            onset = rng.uniform(.04, .4)
            # Recurrent bursts and smooth amplitude modulation provide transient training examples.
            times = (onset + np.arange(rng.choice([1, 3, 4, 7]))*rng.uniform(.09, .29)).tolist()
            mod = [rng.uniform(.5, 5.), rng.uniform(0., .55)]
        record = dict(group=group, fd=freq.tolist(), alpha=alpha.tolist(), times=times, modulation=mod,
                      phase=rng.uniform(-np.pi, np.pi, harmonics).tolist(),
                      amplitude=np.exp(rng.uniform(-1.7, .2, harmonics)).tolist(),
                      rms=float(np.exp(rng.uniform(np.log(.08), np.log(1.15)))))
        record["parent"] = sha256(json.dumps(record, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
        parents.append(record)
    return parents


def generic_waves(row):
    high, guard = 4096, 256
    seconds = max(n/fs for fs, n in TRAIN_GRIDS)
    t = np.arange(-guard, round(seconds*high)+guard)/high
    freq, decay, phase, amp = (np.asarray(row[k]) for k in ("fd", "alpha", "phase", "amplitude"))
    wave = np.zeros(len(t))
    for onset in row["times"]:
        a = t if row["group"] == "P1" else np.maximum(t-onset, 0.)
        envelope = np.exp(-a[:, None]*decay)
        if row["group"] != "P1":
            envelope *= (a > 0.)[:, None]*(1.-np.exp(-a[:, None]*240.))
        wave += (envelope*np.cos(2*np.pi*a[:, None]*freq+phase))@amp
    m, depth = row["modulation"]
    wave *= (1.+depth*np.cos(2*np.pi*m*t))
    reference = wave[guard:guard+4*high]
    wave *= row["rms"]/(np.linalg.norm(reference)/np.sqrt(len(reference)))
    result = {}
    for fs in {fs for fs, _ in TRAIN_GRIDS}:
        stride = high//fs
        result[fs] = resample_poly(wave, 1, stride)[guard//stride:][:round(seconds*fs)].astype(np.float32)
    return result


def physical_parameters(parents, name):
    rng = np.random.default_rng(key_seed(DATA_ROOT, name, "P4-onset-strength"))
    acq = acquisition(*ANCHOR)
    result = []
    for i, row in enumerate(parents):
        size = row["n_modes"]
        fd, alpha, residues = (row[key][:size].astype(float) for key in ("fd", "alpha", "residues"))
        onset, ratio = 0., None
        recorded = waveform_key(row["clean"])
        raw_group = "P4_anchor" if i % 2 == 0 else "P4_variable"
        if name.startswith("mixture") and raw_group == "P4_variable":
            onset = float(rng.uniform(.05, .38))
            ratio = float(rng.uniform(.1, .3))
            templates = acq.modal_waveforms(fd, alpha)
            strength = np.max(np.abs(np.fft.rfft(residues[:, None]*templates, axis=1)
                                    [:, acq.usable_bins()]), axis=1)
            faint = int(np.argmin(strength))
            residues[faint] *= ratio * max(strength)/strength[faint]
        result.append(dict(parent=row["parent"], group=raw_group, family=row["group"], branch=row["branch"],
                           fd=fd.tolist(), alpha=alpha.tolist(), residues=residues.tolist(),
                           impulse=row["impulse"], onset=onset, ratio=ratio,
                           original_wave_key=recorded))
    return result


def physical_wave(row, fs, n):
    acq = acquisition(fs, n)
    atoms = acq.modal_waveforms(row["fd"], row["alpha"], onset=row["onset"])
    return (row["impulse"] * (np.asarray(row["residues"])@atoms) / SCALE).astype(np.float32)


def store_grid(folder, parents, fs, n, anchor_waves, generic):
    file = folder/f"clean_{fs}_{n}.npz"
    waves = []
    for row in parents:
        if row["parent"] in anchor_waves and (fs, n) == ANCHOR and row["onset"] == 0.:
            wave = anchor_waves[row["parent"]]
        elif row["group"].startswith("P4"):
            wave = physical_wave(row, fs, n)
        else:
            wave = generic[row["parent"]][fs][:n]
        check(wave.shape == (n,) and np.isfinite(wave).all() and np.any(wave), "Invalid continuous response")
        waves.append(wave)
    clean = np.stack(waves)
    write_npz(file, clean=clean, parent=np.asarray([row["parent"] for row in parents]))
    return dict(file=str(file), sha256=sha_file(file), records=len(clean))


def make_mixture(name, counts, extra=None):
    folder = DATA/name
    seal = folder/"seal.json"
    if seal.exists():
        saved = read_json(seal)
        check(saved["counts"] == counts, "Training family counts changed after sealing")
        verify_sources(saved["files"])
        return saved
    old, identities, genealogy = enroll_physics(name, {"near": counts["P4"]}, extra)
    parents = [item for group in ("P1", "P2", "P3") for item in generic_parents(group, counts[group], name)]
    parents.extend(physical_parameters(old, name))
    check(len({row["parent"] for row in parents}) == len(parents) == 8000, "Parent count or identity drift")
    anchor_waves = {row["parent"]: row["clean"] for row in old}
    manifest = folder/"parents.json"
    write_json(manifest, parents)
    print(f"Making continuous training waveforms for {name}", flush=True)
    generic = {row["parent"]: generic_waves(row) for row in parents if row["group"] != "P4_anchor"
               and row["group"] != "P4_variable"}
    grids = {}
    for fs, n in TRAIN_GRIDS:
        print(f"Materializing {name} at {fs} Hz / {n} points", flush=True)
        grids[f"{fs}/{n}"] = store_grid(folder, parents, fs, n, anchor_waves, generic)
    output = read_npz(grids["512/2048"]["file"])
    fingerprints = set(map(waveform_key, output["clean"]))
    known, _, _ = physics_history()
    archived = set().union(*(waves for _, waves in known.values()), *(waves for _, waves in (extra or {}).values()))
    check(len(fingerprints) == len(parents) and not fingerprints.intersection(archived),
          "Mixture waveform fingerprint overlap")
    keys = folder/"fingerprints.json"
    write_json(keys, dict(parent=sorted(row["parent"] for row in parents),
                          wave=sorted(fingerprints | identities[1])))
    sources = folder/"ancestry.json"
    write_json(sources, genealogy)
    receipt = dict(counts=counts, grids=grids,
                   files=source_hashes([manifest, keys, sources, *(item["file"] for item in grids.values())]))
    write_json(seal, receipt)
    return receipt


def mixture_identities(name):
    fingerprints = read_json(DATA/name/"fingerprints.json")
    return set(fingerprints["parent"]), set(fingerprints["wave"])


class MixtureStream:
    """Derive every paired batch from its step and seed, including on restart."""

    def __init__(self, name, seed, anchor_p4, profile, batch_size=32):
        self.seed = seed
        self.profile = profile
        self.batch_size = batch_size
        self.anchor_p4 = anchor_p4
        self.parents = read_json(DATA/name/"parents.json")
        self.arrays, self.groups = {}, {}
        for group in ("P1", "P2", "P3", "P4_anchor", "P4_variable"):
            self.groups[group] = np.flatnonzero([row["group"] == group for row in self.parents])
        seal = read_json(DATA/name/"seal.json")
        self.counts = seal["counts"]
        self.manifest = seal["grids"]
        self.block = None

    def schedule_block(self, index):
        rng = np.random.default_rng(key_seed(TRAIN_NOISE, self.seed, index, self.profile, self.anchor_p4))
        anchor_batches = 30 if self.anchor_p4 == .15 else 40
        others = [g for g in TRAIN_GRIDS if g != ANCHOR]
        tail = 100-anchor_batches
        grid_deck = [ANCHOR]*anchor_batches + [g for g in others for _ in range(tail//len(others))]
        rng.shuffle(grid_deck)
        total = len(grid_deck)*self.batch_size
        reserved = round(total*self.anchor_p4)
        quotas = {k: total*v//8000 for k, v in self.counts.items()}
        extras = (["P4_variable"]*(quotas["P4"]-reserved))
        normal = [group for group in ("P1", "P2", "P3") for _ in range(quotas[group])]
        rng.shuffle(normal)
        rng.shuffle(extras)
        anchors = [i for i, g in enumerate(grid_deck) if g == ANCHOR]
        reserved_counts = dict(zip(anchors, np.bincount(np.arange(reserved) % len(anchors),
                                                        minlength=len(anchors)), strict=True))
        reserved_normal = sum(self.batch_size-n for n in reserved_counts.values())
        anchor_normal, other_labels = normal[:reserved_normal], normal[reserved_normal:]+extras
        rng.shuffle(other_labels)
        labels = []
        for i, grid in enumerate(grid_deck):
            if grid == ANCHOR:
                count = reserved_counts[i]
                chosen = ["P4_anchor"]*count + [anchor_normal.pop() for _ in range(self.batch_size-count)]
            else:
                chosen = [other_labels.pop() for _ in range(self.batch_size)]
            rng.shuffle(chosen)
            labels.append(chosen)
        check(not anchor_normal and not other_labels and len(grid_deck) == len(labels) == 100,
              "Batch quota deck did not close")
        return grid_deck, labels

    def batch(self, step):
        block, index = divmod(step, 100)
        if self.block != block:
            self.deck, self.labels = self.schedule_block(block)
            self.block = block
        fs, n = self.deck[index]
        groups = self.labels[index]
        grid_name = f"{fs}/{n}"
        if grid_name not in self.arrays:
            entry = self.manifest[grid_name]
            verify_file(entry["file"], entry["sha256"])
            self.arrays[grid_name] = read_npz(entry["file"])["clean"]
        archive = self.arrays[grid_name]
        rng = np.random.default_rng(key_seed(TRAIN_NOISE, self.seed, self.profile, step, "observations"))
        result = []
        rejected = 0
        for group in groups:
            for trial in range(128):
                i = int(rng.choice(self.groups[group]))
                snr = float(rng.uniform(5., 15.) if rng.random() < .5 else rng.uniform(0., 30.))
                scale = np.float32(np.linalg.norm(archive[i].astype(float))/np.sqrt(n)*10**(-snr/20.))
                if support(np.array([scale]))[0]:
                    result.append((i, scale, snr))
                    break
                rejected += 1
            else:
                raise RuntimeError(f"Could not draw a supported record from {group} on {grid_name}")
        indices, scalars, snrs = zip(*result, strict=True)
        sigma = np.asarray(scalars, dtype=np.float32)
        clean = archive[list(indices)]
        raw = clean + sigma[:, None]*rng.standard_normal(clean.shape, dtype=np.float32)
        teacher = np.asarray([x == "P4_anchor" for x in groups])
        return dict(fs=fs, n=n, raw=raw, clean=clean, sigma=sigma, snr=np.asarray(snrs), indices=np.asarray(indices),
                    parents=[self.parents[i] for i in indices], teacher=teacher, rejected=rejected)
