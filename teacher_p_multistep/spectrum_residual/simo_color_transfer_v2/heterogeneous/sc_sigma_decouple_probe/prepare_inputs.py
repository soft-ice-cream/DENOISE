"""Prepare an external, hashed sigma-probe input package.

The source manifest is deliberately required. This prevents reconstruction from
summary files, poles, or vectors and keeps large inputs outside the repository.
"""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
import shutil


def digest(path):
    h = sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def copy_hashed(source_root, output_root, rel, label):
    source = (source_root / rel).resolve()
    if not source.is_file():
        raise FileNotFoundError(f"missing {label}: {source}")
    target = output_root / "files" / f"{label}_{source.name}"
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, target)
    return target.relative_to(output_root).as_posix(), digest(target)


def main():
    parser = ArgumentParser()
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, default=Path("D:/DENOISE_DATA/sc_sigma_decouple_input"))
    parser.add_argument("--stage1-only", action="store_true")
    args = parser.parse_args()
    source_root = args.source_root.resolve()
    output_root = args.output_root.resolve()
    source_manifest = source_root / "input_manifest.json"
    if not source_manifest.exists():
        raise SystemExit(f"source manifest is required: {source_manifest}")
    source = json.loads(source_manifest.read_text(encoding="utf-8"))
    records = source.get("records", source.get("entries", []))
    if args.stage1_only:
        records = [r for r in records if r.get("panel") == "T" and r.get("spectrum") in {"W", "Mx", "X"}]
    if not records:
        raise SystemExit("no records remain after the requested stage filter")
    output_root.mkdir(parents=True, exist_ok=True)
    out_records = []
    for index, record in enumerate(records):
        out = {k: record[k] for k in ("panel", "spectrum", "gate", "uid") if k in record}
        for key in ("y_path", "snn_path", "h1_path"):
            rel, digest_value = copy_hashed(source_root, output_root, record[key], f"{index}_{key[:-5]}")
            out[key] = rel
            out[key.replace("_path", "_sha256")] = digest_value
        out_records.append(out)
    ckpt = source.get("teacher_ckpt_path")
    if not ckpt:
        raise SystemExit("teacher_ckpt_path is required in the source manifest")
    ckpt_path = (source_root / ckpt).resolve()
    if not ckpt_path.is_file():
        raise SystemExit(f"missing Teacher P checkpoint: {ckpt_path}")
    manifest = {
        "teacher_ckpt_path": str(ckpt_path),
        "teacher_ckpt_sha256": digest(ckpt_path),
        "data_source_fingerprint": source.get("data_source_fingerprint"),
        "seed": source.get("seed"),
        "ortho_fft": True,
        "stage1_only": bool(args.stage1_only),
        "records": out_records,
    }
    (output_root / "input_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output_root": str(output_root), "records": len(out_records),
                      "manifest_sha256": digest(output_root / "input_manifest.json")}, indent=2))


if __name__ == "__main__":
    main()
