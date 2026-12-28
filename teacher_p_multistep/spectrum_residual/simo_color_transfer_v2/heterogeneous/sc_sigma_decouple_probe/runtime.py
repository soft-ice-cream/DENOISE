"""Shared paths, registered conditions and the frozen full-band C adapter."""
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile

import numpy as np

ROOT = Path(__file__).resolve().parent
H = ROOT.parent
REPO = ROOT.parents[4]
RESULTS = ROOT / "results"
BASELINE = H / "sc_5db_mainline/results/method_ledger.csv"
MANIFEST = REPO / "teacher_p/manifest.json"
VARIANTS = ["DC_Y_outZ", "DC_Y_outX", "DC_W_outZ", "DC_W_outX"]
PRIMARY = ["W", "Mx", "X"]
ROLES = ("C_ema", "physical_input_checkpoint", "physical_synthesis_checkpoint", "template_file")
TEST_SIGMAS = [0.05, 0.0315, 0.0198, 0.0125]
CHANNEL = os.environ.get("SIGMA_DATA_CHANNEL", "none")
WEIGHTS = Path(os.environ["TEACHER_WEIGHTS_DIR"]) if os.environ.get("TEACHER_WEIGHTS_DIR") else None
sys.path.insert(0, str(REPO))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def save(path, value):
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n",
                    encoding="utf-8", newline="\n")


def backend():
    # Reproduce audit-spectrum-simoc2-sc.yml import precedence on Windows and Linux.
    os.environ.setdefault("RUNNER_TEMP", tempfile.gettempdir())
    names = ("sc_joint_ema mc_pole_support mc_chain_audit mc_root_trace mc_guard mc_quiet "
             "mc_fidelity cc_readout headchoice windowhead windowhead/controls crosshammer "
             "residue timing spatial").split()
    residual = H.parent.parent
    paths = [H / name for name in names] + [H, H.parent, REPO, residual]
    paths.extend(residual / n for n in ("simo_color_transfer_v1", "p1_simo_validation_v1",
                                        "p1_white_simo_v1", "frozen_audit_v1"))
    sys.path[:0] = [str(p) for p in paths + [REPO / "scripts"]]
    import bench
    import panel
    assert Path(bench.__file__).resolve() == H / "sc_joint_ema/bench.py"
    assert Path(panel.__file__).resolve() == H / "mc_pole_support/panel.py"
    assert bench.OLD == H / "mc_pole_support"
    return bench


def weights():
    specs = read(MANIFEST)["files"]
    assets = {}
    for role in ROLES:
        spec = specs[role]
        name = Path(spec["file"]).name
        digest = sha(WEIGHTS / name) if WEIGHTS and (WEIGHTS / name).is_file() else None
        assets[role] = dict(file=name, sha256=digest, ok=digest == spec["sha256"])
    return assets


def frozen():
    import torch
    from teacher_p.model import load_model
    assert all(v["ok"] for v in weights().values())
    torch.set_num_threads(1)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    net = load_model(device=device, weights_dir=WEIGHTS).eval().requires_grad_(False)
    assert not net.training and not any(p.requires_grad for p in net.parameters())
    return net


def odd_control(net, value, sigma_norm, counts):
    import torch
    from teacher_p.model import _inference_context
    value = np.asarray(value, dtype=np.float32)
    assert value.ndim == 2 and value.shape[1] == 2048 and np.isfinite(value).all()
    assert .003 <= sigma_norm <= 1.
    device = net.templates.device
    outputs = []
    with _inference_context(device):
        for start in range(0, len(value), 16):
            batch = torch.from_numpy(np.ascontiguousarray(value[start:start+16])).to(device)
            sigma = torch.full((len(batch),), float(sigma_norm), device=device, dtype=batch.dtype)
            plus = net._control(batch, sigma).cpu().numpy().astype(float)
            minus = net._control(-batch, sigma).cpu().numpy()
            counts["forward"] += 2 * len(batch)
            outputs.append(.5 * (plus - minus))
    result = np.concatenate(outputs)
    assert result.shape == value.shape and np.isfinite(result).all()
    return result
