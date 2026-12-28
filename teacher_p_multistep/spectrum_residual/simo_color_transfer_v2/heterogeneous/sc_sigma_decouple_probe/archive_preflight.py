"""Archive a successful CPU diagnostic without changing the GPU release tree."""
import os
import re
import subprocess
import sys
from zipfile import ZipFile
from pathlib import Path
import verify
from runtime import BASELINE, MANIFEST, REPO, ROOT, read, save, sha


def main(mode):
    run = os.environ["SOURCE_RUN"]
    assert mode in ("publish", "verify") and re.fullmatch("[0-9]+", run)
    dest = ROOT/"preflights"/("cpu-"+run)
    bundle = Path(os.environ["RUNNER_TEMP"])/"probe.zip"
    artifact = read(bundle.with_suffix(".json"))
    digest = "sha256:"+sha(bundle)
    assert digest == artifact["digest"] and str(artifact["workflow_run"]["id"]) == run
    commit = artifact["workflow_run"]["head_sha"]
    assert re.fullmatch("[a-f0-9]{40}", commit)
    paths = [ROOT/n for n in ("PLAN.md", "runtime.py", "inspect_teacher.py", "run_probe.py",
                              "audit.py", "verify.py")]
    paths += [REPO/"teacher_p/model.py", MANIFEST, BASELINE,
              REPO/".github/workflows/audit-spectrum-simoc2-sigma.yml"]
    subprocess.run(["git", "diff", "--exit-code", commit, "HEAD", "--",
                    *(p.relative_to(REPO).as_posix() for p in paths)], check=True)
    allowed = {"results/"+n for n in verify.FILES} | {"RESULTS_REPORT.md", "DECISION.md"}
    if mode == "publish":
        dest.mkdir(parents=True, exist_ok=False)
        (dest/"results").mkdir()
    with ZipFile(bundle) as archive:
        entries = [p.filename for p in archive.infolist() if not p.is_dir()]
        assert sorted(entries) == sorted(allowed)
        for name in entries:
            payload = archive.read(name)
            if mode == "publish":
                (dest/name).write_bytes(payload)
            assert (dest/name).read_bytes() == payload
    verify.ROOT, verify.RESULTS = dest, dest/"results"
    status, inputs = verify.check()
    assert inputs["channel"] == "cpu_preflight" and inputs["commit"] == commit and inputs["run"] == run
    record = dict(channel="cpu_preflight", formal_release=False, source_run=run, commit=commit,
                  artifact_id=artifact["id"], digest=digest, status=status,
                  code={p.relative_to(REPO).as_posix(): sha(p) for p in paths},
                  files={n: sha(dest/n) for n in allowed})
    if mode == "publish":
        save(dest/"PREFLIGHT.json", record)
    assert read(dest/"PREFLIGHT.json") == record
    print("CPU preflight", mode, run, digest, flush=True)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions must be enabled")
    main(sys.argv[1])
