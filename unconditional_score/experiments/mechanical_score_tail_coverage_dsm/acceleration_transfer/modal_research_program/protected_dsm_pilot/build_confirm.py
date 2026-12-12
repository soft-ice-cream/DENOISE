"""One fresh confirmation panel from the archived dense-modal generation law."""
from pathlib import Path
import sys
import tempfile

HERE = Path(__file__).resolve().parent
ACC = HERE.parents[1]
sys.path.insert(0, str(ACC / "dense_modal_pilot"))
import data as source

SEED = 120264401
TAG = "protected_confirm"
COUNTS = (192, 192, 96)
previous_history = source.history


def extended_history():
    geometry, files = previous_history()
    for archive in sorted(ACC.rglob("*.npz")):
        if archive.parent.name != "data" or HERE in archive.parents:
            continue
        with source.np.load(archive, allow_pickle=False) as data:
            key = next((k for k in ("geometry_sha256", "parent_hash") if k in data), None)
            if key is None:
                continue
            old = data[key].tolist()
        geometry.update(old)
        files[archive.relative_to(source.PROJECT).as_posix()] = dict(
            rows=len(old), sha256=source.sha(archive), identity_field=key)
    return geometry, files


def main():
    destination = HERE / "data"
    if destination.exists():
        raise FileExistsError(destination)
    source.SPLITS = {TAG: COUNTS}
    source.SEEDS = {TAG: SEED}
    source.history = extended_history
    with tempfile.TemporaryDirectory(dir=HERE) as tmp:
        staging = Path(tmp) / "data"
        source.generate(staging)
        for suffix in (".npz", "_parents.json"):
            (staging / (TAG + suffix)).rename(staging / ("confirm" + suffix))
        manifest = source.read(staging / "manifest.json")
        manifest["splits"]["confirm"] = manifest["splits"].pop(TAG)
        manifest.update(seed=SEED, parent_id_split=TAG, builder_sha256=source.sha(Path(__file__)),
                        source_sha256=source.sha(Path(source.__file__)))
        source.write_json(staging / "manifest.json", manifest)
        staging.rename(destination)


if __name__ == "__main__":
    main()
