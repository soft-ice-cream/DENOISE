"""Independent chirp, second contact, isolated impact, and step controls."""

from hashlib import sha256
import json

from v14b_common import ANCHOR, CONFIRM_SEED, DATA, check, frozen_json, np, read_json, source_hashes, verify_sources
from v2_support import key_seed, write_npz
from v14_acquisition import acquisition
from scipy.ndimage import uniform_filter1d
from scipy.signal import find_peaks, stft

FAMILIES = ("chirp", "double_contact", "impulse", "step")
GRIDS = (ANCHOR, (1024, 4096))
COUNT = 128
NOISE_CALIBRATION = 256


def parent_parameters(family):
    rng = np.random.default_rng(key_seed(CONFIRM_SEED, "ood", family))
    rows = []
    for _ in range(COUNT):
        onset = float(rng.uniform(.35, .75))
        item = dict(family=family, onset=onset, scale=float(rng.uniform(.13, .52)),
                    sign=float(rng.choice((-1, 1))))
        if family == "chirp":
            item.update(f0=float(rng.uniform(14, 29)), f1=float(rng.uniform(78, 102)),
                        duration=float(rng.uniform(1.7, 2.5)))
        elif family == "double_contact":
            item.update(delay=float(rng.uniform(.29, .57)), strength=float(rng.uniform(.65, 1.1)),
                        fd=sorted(rng.choice(np.arange(25., 85.), 2, replace=False).tolist()),
                        alpha=rng.uniform(7, 18, 2).tolist(), residues=[1., float(rng.uniform(.35,.75))])
        elif family == "impulse":
            item.update(width=float(rng.uniform(.0015, .004)))
        else:
            item.update(rise=float(rng.uniform(.003, .014)))
        item["parent"] = sha256(json.dumps(item, sort_keys=True).encode()).hexdigest()
        item["branch"] = "generated"
        rows.append(item)
    check(len({row["parent"] for row in rows}) == COUNT, f"Duplicate {family} parents")
    return rows


def clean_trace(parent, fs, n):
    t = np.arange(n)/fs-parent["onset"]
    family = parent["family"]
    if family == "chirp":
        length = parent["duration"]
        cross = (parent["f1"]-parent["f0"])/length
        taper = np.clip(np.minimum(t, length-t)/.08, 0., 1.)
        wave = np.sin(2*np.pi*(parent["f0"]*t+.5*cross*t*t))*taper
    elif family == "double_contact":
        acq = acquisition(fs, n)
        first, second = (np.asarray(parent["residues"])@acq.modal_waveforms(parent["fd"], parent["alpha"], onset)
                         for onset in (parent["onset"], parent["onset"]+parent["delay"]))
        wave = first+parent["strength"]*second
    elif family == "impulse":
        wave = np.exp(-.5*np.square(t/parent["width"]))
    else:
        wave = -np.expm1(-np.maximum(t, 0.)/parent["rise"])
    return (parent["sign"]*parent["scale"]*wave/np.sqrt(np.mean(wave*wave))).astype(np.float32)


def enroll_ood(freeze, forbidden):
    folder = DATA / "confirm" / "ood"
    file = folder / "seal.json"
    if file.exists():
        seal = read_json(file)
        check(seal["freeze_sha256"] == freeze, "OOD panel freeze changed")
        verify_sources(seal["files"])
        return seal
    from prepare import waveform_key

    files, panels = [], []
    for family in FAMILIES:
        parents = parent_parameters(family)
        keys = {row["parent"] for row in parents}
        waves = {waveform_key(clean_trace(row, *ANCHOR)) for row in parents}
        check(len(waves) == COUNT and not any(keys & a or waves & b for a, b in forbidden),
              f"OOD history overlap for {family}")
        parent_path = folder/f"{family}_parents.json"
        frozen_json(parent_path, parents)
        files.append(parent_path)
        for fs, n in GRIDS:
            clean = np.repeat(np.stack([clean_trace(p, fs, n) for p in parents]), 2, axis=0)
            sigma = (np.sqrt(np.mean(clean.astype(float)**2, axis=1))/np.sqrt(10)).astype(np.float32)
            rng = np.random.default_rng(key_seed(CONFIRM_SEED, "ood-observations", family, fs, n))
            raw = clean+sigma[:, None]*rng.standard_normal(clean.shape, dtype=np.float32)
            ids = np.asarray([f"v14b/ood/{p['parent']}/{fs}/{n}/{rep}" for p in parents for rep in (0, 1)])
            name = f"ood_{family}_{fs}_{n}"
            observed, target = (folder/f"{name}_{kind}.npz" for kind in ("observed", "truth"))
            write_npz(observed, id=ids, raw=raw, sigma=sigma)
            write_npz(target, id=ids, clean=clean, sigma=sigma)
            panels.append(dict(name=name, family=family, fs=fs, n=n, parent_file=str(parent_path),
                               observed=str(observed), truth=str(target)))
            files.extend((observed, target))
    seal = dict(freeze_sha256=freeze, method_count=COUNT, panels=panels, files=source_hashes(files))
    frozen_json(file, seal)
    return seal


def impulse_detect(trace, fs):
    energy = uniform_filter1d(trace.astype(float)**2, size=max(1, round(.008*fs)), mode="nearest")
    index = int(np.argmax(energy))
    return index/fs, float(np.sqrt(energy[index]))


def noise_only(grid, root):
    fs, n = grid
    rng = np.random.default_rng(key_seed(CONFIRM_SEED, "impulse-false-alarm", root, fs, n))
    sigma = rng.uniform(.04, .17, NOISE_CALIBRATION).astype(np.float32)
    wave = sigma[:, None]*rng.standard_normal((len(sigma), n), dtype=np.float32)
    return dict(raw=wave, sigma=sigma)


def feature_error(y, sigma, fs, parent, threshold):
    kind = parent["family"]
    if kind == "impulse":
        event, height = impulse_detect(y, fs)
        return float(height/sigma > threshold and abs(event-parent["onset"]) <= .025)
    if kind == "chirp":
        seg = round(.25*fs)
        f, t, spec = stft(y, fs=fs, nperseg=seg, noverlap=3*seg//4, nfft=4*seg,
                          boundary=None, padded=False)
        window = (t > parent["onset"]+.125) & (t < parent["onset"]+parent["duration"]-.125)
        band = (f >= 10.) & (f <= 110.)
        ridge = f[band][np.argmax(abs(spec[band][:, window]), axis=0)]
        real = parent["f0"]+(parent["f1"]-parent["f0"])*(t[window]-parent["onset"])/parent["duration"]
        return float(np.mean(abs(ridge-real)))
    if kind == "double_contact":
        energy = uniform_filter1d(y.astype(float)**2, size=max(1, round(.018*fs)), mode="nearest")
        rough = int(.08*fs)
        peaks, _ = find_peaks(energy, distance=rough)
        if len(peaks) < 2:
            return 1.
        top = sorted(peaks[np.argsort(energy[peaks])[-2:]])
        return float(abs((top[1]-top[0])/fs-parent["delay"]))
    cut = slice(round(parent["onset"]*fs), round((parent["onset"]+.25)*fs))
    plateau = parent["sign"]*parent["plateau"]
    return max(float((np.max(parent["sign"]*y[cut])-plateau)/plateau), 0.)


def score_ood(method, output, obs, clean, parents, grid, threshold):
    fs, n = grid
    rows = []
    for i, key in enumerate(obs["id"]):
        row = parents[i//2]
        if row["family"] == "step":
            row = dict(**row, plateau=float(clean[i,-1]))
        before = np.sum((obs["raw"][i].astype(float)-clean[i])**2)
        after = np.sum((output[i].astype(float)-clean[i])**2)
        gain = 10*(np.log10(max(before, 1e-300))-np.log10(max(after, 1e-300)))
        error = feature_error(output[i], obs["sigma"][i], fs, row, threshold)
        rows.append(dict(method=method, id=str(key), parent=row["parent"], fs=fs, n=n,
                         family=row["family"], branch=row["branch"], rep=i%2, gain_db=float(gain), feature=error))
    return rows
