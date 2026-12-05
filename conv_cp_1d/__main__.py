"""Command-line entry points for Conv-CP-1D."""

import argparse
from dataclasses import asdict, replace
from functools import partial
from hashlib import sha256
import json
from pathlib import Path
import pickle
import platform
import sys
from zipfile import BadZipFile

import numpy as np
import torch

from .baselines import fft_wiener, haar_sure, load_lse
from .benchmark import (
    MECHANICAL_PREFIX, frozen_estimator, identity, mechanical_truth, predict_records,
    score_predictions, summarize, write_csv,
)
from .data import id_fingerprint, load_observations, load_truth, make_fixture, write_json
from .fit import DTYPES, FitConfig, TrainConfig, denoise_sure, load_checkpoint, train_supervised
from .model import BOUNDARIES, POTENTIALS, ModelConfig


METHODS = ("raw", "conv_sure", "conv_frozen", "lse_sub_cyclic4", "haar_sure_v1", "fft_wiener_v1")
DEFAULT_METHODS = ("raw", "conv_sure", "haar_sure_v1", "fft_wiener_v1")
DEFAULT_ROUTE3 = Path(__file__).resolve().parents[1] / "route3_test_code"


def _shared_options(parser):
    parser.add_argument("--out", type=Path, required=True, help="new output directory")
    parser.add_argument("--config", type=Path, help="JSON with model, sure, train or threads settings")
    parser.add_argument("--boundary", choices=BOUNDARIES)
    parser.add_argument("--potential", choices=POTENTIALS)
    parser.add_argument("--device", help="cpu or an installed CUDA device")
    parser.add_argument("--dtype", choices=DTYPES)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--threads", type=int, help="PyTorch CPU threads (default 1)")
    parser.add_argument("--lr", type=float)


def _prediction_options(parser):
    _shared_options(parser)
    parser.add_argument("--input", type=Path, required=True, help="observation NPZ")
    parser.add_argument("--ids", type=Path, help="UTF-8 list of IDs in evaluation order")
    parser.add_argument("--limit", type=int, help="take at most this many selected records")
    parser.add_argument("--steps", type=int, help="Adam updates per record in SURE mode")
    parser.add_argument("--checkpoint", type=Path, help="frozen model checkpoint")


def _parser():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    fixture = sub.add_parser("make-fixture", help="generate disjoint paired data for a smoke test")
    fixture.add_argument("--out", type=Path, required=True)
    fixture.add_argument("--seed", type=int, default=0)
    fixture.add_argument("--length", type=int, default=256)
    train = sub.add_parser("train", help="fit from independent noisy/clean training and validation pairs")
    _shared_options(train)
    train.add_argument("--train", type=Path, required=True)
    train.add_argument("--val", type=Path, required=True)
    train.add_argument("--epochs", type=int)
    train.add_argument("--batch-size", type=int)
    predict = sub.add_parser("predict", help="denoise an observation NPZ")
    _prediction_options(predict)
    predict.add_argument("--mode", choices=("sure", "frozen"), required=True)
    bench = sub.add_parser("bench", help="predict and score several methods on the same records")
    _prediction_options(bench)
    bench.add_argument("--panel", required=True, help="name for this evaluation panel")
    bench.add_argument("--methods", nargs="+", choices=METHODS, default=DEFAULT_METHODS)
    bench.add_argument("--route3-root", type=Path, default=DEFAULT_ROUTE3, help="path to the extracted route3_test_code package")
    return parser


def _config(path: Path | None) -> dict:
    value = {} if path is None else json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(value, dict) or set(value) - {"model", "sure", "train", "threads"}:
        raise ValueError("config must have only model, sure, train, and threads keys")
    for section in ("model", "sure", "train"):
        if section in value and not isinstance(value[section], dict):
            raise ValueError(f"config section {section!r} must be an object")
    return value


def _overrides(args, values: dict, *keys) -> dict:
    return {**values, **{key: getattr(args, key) for key in keys if getattr(args, key) is not None}}


def _manifest(**items) -> dict:
    return {
        "format_version": 1,
        "python": platform.python_version(),
        "numpy": np.__version__,
        "torch": str(torch.__version__),
        "cpu_threads": torch.get_num_threads(),
        **items,
    }


def _train(args, config, model_options) -> int:
    settings = TrainConfig(**_overrides(args, config.get("train", {}), "epochs", "batch_size", "lr", "seed", "dtype", "device"))
    train = load_observations(args.train)
    val = load_observations(args.val)
    # The reference is only an initialization scale and is recorded in the model configuration.
    model = ModelConfig(**{"reference_length": train.raw.shape[1], **model_options})
    train_truth = load_truth(args.train, train)
    val_truth = load_truth(args.val, val)
    args.out.mkdir(parents=True)
    checkpoint, history = train_supervised(train, train_truth, val, val_truth, model, settings)
    temp = args.out / "best.pt.tmp"
    torch.save(checkpoint, temp)
    temp.replace(args.out / "best.pt")
    write_csv(args.out / "history.csv", history)
    write_json(
        args.out / "run.json",
        _manifest(
            command="train", model=checkpoint["model"], training=checkpoint["training"],
            best_epoch=checkpoint["best_epoch"], validation_mse=checkpoint["validation_mse"],
            completed_epochs=len(history), train=str(args.train.resolve()), val=str(args.val.resolve()),
            train_records=len(train.ids), val_records=len(val.ids),
            train_id_sha256=id_fingerprint(train.ids), val_id_sha256=id_fingerprint(val.ids),
        ),
    )
    print(f"Saved {args.out / 'best.pt'} at epoch {checkpoint['best_epoch']} "
          f"with validation MSE {checkpoint['validation_mse']:.6g}")
    return 0


def _estimators(args, config, model_options, names, n):
    estimators = {"raw": identity, "haar_sure_v1": haar_sure, "fft_wiener_v1": fft_wiener}
    metadata = {}
    if "conv_sure" in names:
        model = replace(ModelConfig(**model_options), reference_length=n)
        model.validate_length(n)
        settings = FitConfig(**_overrides(args, config.get("sure", {}), "steps", "lr", "seed", "dtype", "device"))
        estimators["conv_sure"] = partial(denoise_sure, config=model, fit_config=settings)
        metadata["conv_sure"] = {"model": asdict(model), "fit": asdict(settings)}
    if "conv_frozen" in names:
        if args.checkpoint is None:
            raise ValueError("frozen inference requires --checkpoint")
        model, saved = load_checkpoint(args.checkpoint, device=args.device or "cpu")
        model.config.validate_length(n)
        requested = ModelConfig(**model_options)
        for key in model_options:
            if getattr(requested, key) != getattr(model.config, key):
                raise ValueError(f"requested {key} differs from the frozen checkpoint")
        if args.dtype is not None and args.dtype != saved["dtype"]:
            raise ValueError(f"requested dtype {args.dtype} differs from checkpoint dtype {saved['dtype']}")
        estimators["conv_frozen"] = frozen_estimator(model)
        metadata["conv_frozen"] = {
            **saved, "checkpoint": str(args.checkpoint.resolve()),
            "checkpoint_sha256": sha256(args.checkpoint.read_bytes()).hexdigest(),
            "inference_device": str(model.raw_a0.device),
        }
    elif args.checkpoint is not None:
        raise ValueError("--checkpoint requires the frozen inference mode")
    if "lse_sub_cyclic4" in names:
        estimators["lse_sub_cyclic4"], metadata["lse_sub_cyclic4"] = load_lse(args.route3_root)
    return {name: estimators[name] for name in names}, metadata


def _predict_or_bench(args, config, model_options) -> int:
    bench = args.command == "bench"
    names = args.methods if bench else [f"conv_{args.mode}"]
    if len(set(names)) != len(names):
        raise ValueError("methods must be unique")
    obs = load_observations(args.input, args.ids, args.limit)
    mechanical = bench and args.panel == "q1"
    if mechanical and obs.raw.shape[1] <= MECHANICAL_PREFIX:
        raise ValueError(f"Q1 needs a waveform longer than {MECHANICAL_PREFIX} samples")
    estimators, parameters = _estimators(args, config, model_options, names, obs.raw.shape[1])
    args.out.mkdir(parents=True)
    methods = {}
    for name, estimator in estimators.items():
        result = predict_records(obs, estimator)
        destination = args.out
        if bench:
            destination = args.out / name
            destination.mkdir()
        result.save(destination / "predictions.npz")
        if not bench:
            write_csv(destination / "records.csv", result.diagnostics)
        methods[name] = result
        print(f"{name} produced {len(result.ids)}/{len(obs.ids)} predictions", flush=True)

    extra = {}
    if bench:
        # Access the clean key and panel metadata after all estimators have returned.
        truth = load_truth(args.input, obs)
        if mechanical:
            truth = mechanical_truth(truth, args.route3_root)
            recipe = args.route3_root / "recipes/frozen_inputs.json"
            if recipe.is_file():
                extra["q1_recipe_sha256"] = sha256(recipe.read_bytes()).hexdigest()
        records = score_predictions(obs, truth, methods, mechanical=mechanical)
        write_csv(args.out / "records.csv", records)
        write_csv(args.out / "summary.csv", summarize(records))

    counts = {
        name: {
            "completed": len(result.ids),
            "failed": len(obs.ids) - len(result.ids),
            "fallback": sum(row["status"] not in ("ok", "failed") for row in result.diagnostics),
        }
        for name, result in methods.items()
    }
    write_json(
        args.out / "run.json",
        _manifest(
            command=args.command, panel=args.panel if bench else "observations",
            input=str(args.input.resolve()), id_sha256=id_fingerprint(obs.ids),
            ids_file=str(args.ids.resolve()) if args.ids else None, limit=args.limit,
            selected=len(obs.ids), length=obs.raw.shape[1], methods=counts, parameters=parameters, **extra,
        ),
    )
    if any(count["failed"] for count in counts.values()):
        print(f"Some predictions failed. See {args.out / 'records.csv'}", file=sys.stderr)
        return 1
    return 0


def main(argv=None) -> int:
    args = _parser().parse_args(argv)
    try:
        if args.command == "make-fixture":
            make_fixture(args.out, args.seed, args.length)
            return 0
        config = _config(args.config)
        threads = args.threads if args.threads is not None else config.get("threads", 1)
        if type(threads) is not int or threads < 1:
            raise ValueError(f"threads must be a positive integer, got {threads!r}")
        torch.set_num_threads(threads)
        model_options = _overrides(args, config.get("model", {}), "boundary", "potential")
        if args.command == "train":
            return _train(args, config, model_options)
        return _predict_or_bench(args, config, model_options)
    except (ValueError, OSError, TypeError, ArithmeticError, KeyError, RuntimeError, ImportError, BadZipFile, pickle.UnpicklingError) as error:
        print(f"conv_cp_1d {args.command}: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
