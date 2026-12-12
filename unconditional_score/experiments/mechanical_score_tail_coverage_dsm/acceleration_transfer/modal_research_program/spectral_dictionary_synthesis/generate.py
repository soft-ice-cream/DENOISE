"""Build independent physical parents and the training-only noisy/C cache."""
import argparse
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "protected_dsm_pilot"))
import build_confirm as prior

source = prior.source
np = source.np
COUNTS = {"train": (640, 640, 256), "confirm": (192, 192, 96)}
SEEDS = {"train": 120264601, "confirm": 120264602}
NOISE_SEED = 120264603
TAGS = {k: "dictionary_synthesis_" + k for k in COUNTS}


def generate():
    target = HERE / "data"
    if target.exists():
        manifest = source.read(target / "manifest.json")
        assert manifest["builder_sha"] == source.sha(Path(__file__)) and manifest["seeds"] == SEEDS
        assert all(source.sha(target / (k + ".npz")) == metadata["npz_sha256"]
                   and source.sha(target / (k + "_parents.json")) == metadata["json_sha256"]
                   for k, metadata in manifest["splits"].items())
        return
    prior.HERE = HERE
    source.history = prior.extended_history
    source.SPLITS = {TAGS[k]: v for k, v in COUNTS.items()}
    source.SEEDS = {TAGS[k]: v for k, v in SEEDS.items()}
    with TemporaryDirectory(dir=HERE) as temp:
        data = Path(temp) / "data"
        source.generate(data)
        manifest = source.read(data / "manifest.json")
        protocol = source.read(data / "generation_protocol.json")
        history = protocol["historical_sources"]
        occupied = set()
        for key, metadata in history.items():
            path = source.PROJECT / key
            # Some deliberately constructed controls identify geometry by
            # fd/alpha/residue rather than by the generator's f_n/zeta/Q hash.
            if path.suffix == ".npz" and path.name == "stress.npz" and metadata.get("identity_field"):
                with np.load(path, allow_pickle=False) as z:
                    ns, fs, alphas = z["n_modes"], z["fd"], z["alpha"]
                    occupied.update(tuple(sorted(zip(f[:n], a[:n]))) for n,f,a in zip(ns,fs,alphas))
        geometry, ids = set(), set()
        for split, tag in TAGS.items():
            for suffix in (".npz", "_parents.json"):
                (data / (tag + suffix)).rename(data / (split + suffix))
            entry = manifest["splits"].pop(tag)
            entries = source.read(data / (split + "_parents.json"))
            assert len(entries) == entry["rows"] == sum(COUNTS[split])
            assert entry["npz_sha256"] == source.sha(data / (split + ".npz"))
            assert entry["json_sha256"] == source.sha(data / (split + "_parents.json"))
            with np.load(data / (split + ".npz"), allow_pickle=False) as z:
                assert np.array_equal(z["geometry_sha256"], [row["geometry_sha256"] for row in entries])
                fs, alphas, ns = z["fd"], z["alpha"], z["n_modes"]
                assert not any(tuple(sorted(zip(f[:n], a[:n]))) in occupied for n,f,a in zip(ns,fs,alphas))
            for row in entries:
                geometry.add(row["geometry_sha256"])
                ids.add(row["parent"])
            manifest["splits"][split] = entry
        assert len(ids) == len(geometry) == manifest["unique_new_parents"] == 2016
        assert manifest["geometry_overlap_with_checked_history"] == 0
        for folder, names in (("spectral_context_pilot", ("train","confirm")),
                              ("spectral_context_replication", ("train","confirm")),
                              ("spectral_matched_replication", ("train","confirm")),
                              ("spectral_matched_atoms", ("confirm",)),
                              ("spectral_crossgrid_guard", ("confirm","stress"))):
            for name in names:
                path = HERE.parent / folder / "data" / (name + ".npz")
                assert history[path.relative_to(source.PROJECT).as_posix()]["sha256"] == source.sha(path)
        manifest.update(builder_sha=source.sha(Path(__file__)), source_sha=source.sha(Path(source.__file__)),
                        seeds=SEEDS, historical_archives=len(history),
                        historical_geometries=protocol["history_geometry_count"],
                        stress_pole_geometries_checked=len(occupied), train_noise_seed=NOISE_SEED)
        source.write_json(data / "manifest.json", manifest)
        data.rename(target)
        print("Verified", len(geometry), "new training/confirmation parents;", len(history), "historical archives",
              protocol["history_geometry_count"], "geometries", flush=True)


def make_cache():
    sys.path.insert(0, str(HERE.parent / "spectral_context_pilot"))
    import heads
    t = heads.t
    training_path = HERE / "data/train.npz"
    dest = HERE / "training_observations.npz"
    status = HERE / "CACHE.json"
    expected = source.read(HERE / "data/manifest.json")["splits"]["train"]["npz_sha256"]
    assert source.sha(training_path) == expected
    if status.exists():
        m = source.read(status)
        assert m["seed"] == NOISE_SEED and m["C_state"] == t.C_EMA and m["data"] == expected
        assert m["cache_implementation"] == source.sha(Path(__file__)) and m["npz"] == source.sha(dest)
        return
    with np.load(training_path, allow_pickle=False) as z:
        clean = z["x"]
    assert clean.shape == (1536, 2048) and clean.dtype == np.float32
    ids = np.repeat(np.arange(len(clean)), 4)
    y = np.empty((len(ids), 2048), dtype=np.float32)
    sd = np.empty(len(ids), dtype=np.float32)
    for i, x in enumerate(clean):
        part = slice(4*i, 4*i+4)
        rms = np.linalg.norm(x.astype(float))/np.sqrt(2048)
        rng = np.random.default_rng(np.random.SeedSequence([NOISE_SEED, i]))
        db = rng.uniform(max(7.,20*np.log10(rms)), min(15.,20*np.log10(rms/.003)), size=4)
        sd[part] = (rms / 10**(db/20)).astype(np.float32)
        y[part] = x + sd[part,None] * rng.standard_normal((4,2048), dtype=np.float32)
    assert sd.min() >= np.float32(.003) and sd.max() <= np.float32(1.)
    t.configure()
    t.torch.backends.cudnn.deterministic = True
    t.torch.backends.cudnn.benchmark = False
    with t.sdpa_kernel(t.SDPBackend.MATH):
        model = t.build(t.source())
        q, c = t.infer_net(model,y,sd)
    assert t.lineage_digest(model.state_dict()) == t.C_EMA and np.array_equal(y + sd[:,None]*q,c)
    t.write_npz(dest, idx=ids, sd=sd, noisy=y, C=c)
    with np.load(dest, allow_pickle=False) as z:
        assert set(z.files) == {"idx","sd","noisy","C"}
        assert all(np.array_equal(z[k], v) for k,v in (("idx",ids),("sd",sd),("noisy",y),("C",c)))
    t.write_json(status, dict(npz=t.sha(dest), data=expected, parents=len(clean), noise_realizations=len(y),
                 seed=NOISE_SEED, C_state=t.C_EMA, cache_implementation=t.sha(Path(__file__)),
                 checkpoint=t.C_SHA, sigma_min=float(sd.min()), sigma_max=float(sd.max())))
    print("Verified", len(y), "training-only frozen C predictions", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("data", "cache"))
    if parser.parse_args().stage == "data":
        generate()
    else:
        make_cache()
