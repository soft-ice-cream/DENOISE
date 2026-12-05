import contextlib
import csv
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from conv_cp_1d import FitConfig, ModelConfig, denoise_sure, load_checkpoint
from conv_cp_1d.__main__ import main
from conv_cp_1d.baselines import fft_wiener, haar_analysis, haar_sure_threshold, haar_synthesis
from conv_cp_1d.benchmark import identity, predict_records, score_predictions, summarize
from conv_cp_1d.data import Observations, Truth, check_splits, load_observations, load_truth


class WorkflowTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_haar_and_wiener_references(self):
        rng = np.random.default_rng(15)
        for length in (1, 2, 5, 8, 17):
            signal = rng.normal(size=length)
            low, levels = haar_analysis(signal)
            np.testing.assert_allclose(haar_synthesis(low, levels), signal, atol=1e-13)
            energy = np.sum(low**2) + sum(np.sum(d**2) + np.sum(tail**2) for d, tail in levels)
            self.assertAlmostEqual(energy, np.sum(signal**2))
        for detail in (np.array([-1.5, 1.5, 0.0, 0.3, -0.5, 0.0]), rng.normal(size=7)):
            for sigma in (0.25, 0.66, 1.7):
                candidates = np.unique(np.r_[0, np.abs(detail)])
                losses = [
                    len(detail) * sigma**2 + np.minimum(detail**2, t**2).sum()
                    - 2 * sigma**2 * np.count_nonzero(np.abs(detail) <= t)
                    for t in candidates
                ]
                self.assertEqual(haar_sure_threshold(detail, sigma), candidates[np.argmin(losses)])
        zero = np.zeros(11)
        np.testing.assert_array_equal(fft_wiener(zero, 0.8)[0], zero)
        wave = rng.normal(size=11)
        np.testing.assert_allclose(fft_wiener(np.roll(wave, 3), 0.3)[0], np.roll(fft_wiener(wave, 0.3)[0], 3))

    def test_per_record_fit_isolation_and_initialization(self):
        model = ModelConfig(((2, 2), (5, 3)), "same", "tanh")
        obs = Observations(
            np.array(["a", "b"]),
            np.random.default_rng(13).normal(size=(2, 19)),
            np.array([0.17, 0.35]),
        )
        fit = FitConfig(steps=4)
        first = predict_records(obs, lambda y, sigma: denoise_sure(y, sigma, model, fit))
        second = predict_records(obs.take([1, 0]), lambda y, sigma: denoise_sure(y, sigma, model, fit))
        np.testing.assert_array_equal(first.values, second.values[::-1])
        for y, sd, prediction, stats in zip(obs.raw, obs.sigma, first.values, first.diagnostics, strict=True):
            self.assertEqual(stats["status"], "ok")
            self.assertLessEqual(stats["sure_total"], stats["initial_sure_total"])
            self.assertEqual(stats["steps_executed"], fit.steps)
            init, info = denoise_sure(y, sd, model, FitConfig(steps=0))
            self.assertEqual(info["sure_total"], info["initial_sure_total"])
            self.assertEqual(info["best_step"], 0)
            if stats["best_step"] == 0:
                np.testing.assert_array_equal(init, prediction)
        invalid = ((np.ones(3), 0), (np.ones(3), [0.1]), (np.ones(3), 0.1), (np.full(19, np.nan), 0.1))
        for wave, sigma in invalid:
            with self.assertRaises(ValueError):
                denoise_sure(wave, sigma, model, fit)

    def test_nonfinite_update_preserves_best_state(self):
        y = np.linspace(-2, 1, 10)
        model = ModelConfig(((4, 3),))
        expected, _ = denoise_sure(y, 0.3, model, FitConfig(steps=0))

        def poison(optimizer):
            with torch.no_grad():
                optimizer.param_groups[0]["params"][0].fill_(torch.nan)

        with patch.object(torch.optim.Adam, "step", poison):
            prediction, info = denoise_sure(y, 0.3, model, FitConfig(steps=2))
        np.testing.assert_array_equal(prediction, expected)
        self.assertEqual(info["status"], "nonfinite_parameter")
        self.assertEqual(info["best_step"], 0)
        self.assertEqual(info["failed_step"], 1)
        self.assertEqual(info["steps_executed"], 1)

    def test_observation_schema_alignment_and_failure_reporting(self):
        with tempfile.TemporaryDirectory() as path:
            root = Path(path)
            observations = root / "obs.npz"
            ids = np.array(["乙", "甲"])
            wave = np.arange(10, dtype=float).reshape(2, 5)
            sd = np.array([0.25, 0.5])
            np.savez(observations, id=ids, raw=wave, sigma=sd)
            selected = root / "ids.txt"
            selected.write_text("甲\n乙\n", encoding="utf-8")
            obs = load_observations(observations, selected)
            np.testing.assert_array_equal(obs.ids, ids[::-1])
            truth_file = root / "truth.npz"
            np.savez(truth_file, id=ids, clean=wave, group=np.array(["g0", "g1"]))
            truth = load_truth(truth_file, obs)
            raw = predict_records(obs, identity)
            reversed_raw = type(raw)(raw.ids[::-1], raw.sigma[::-1], raw.values[::-1], raw.diagnostics[::-1])
            records = score_predictions(obs, truth, {"raw": reversed_raw})
            self.assertEqual([row["group"] for row in records], ["g1", "g0"])
            self.assertTrue(all(row["mse"] == 0 and row["snr_output_status"] == "zero_error" for row in records))

            def ignores_first(y, sigma):
                if sigma == 0.5:
                    raise FloatingPointError("test error")
                return y, {"status": "nonfinite_gradient"}

            partial = predict_records(obs, ignores_first)
            self.assertEqual(partial.ids.tolist(), ["乙"])
            result = summarize(score_predictions(obs, truth, {"test": partial}))[0]
            self.assertEqual((result["attempted"], result["scored"], result["failed"], result["fallback"]), (2, 1, 1, 1))
            for value in ("甲\n甲\n", "missing\n", "甲\nmissing\n", ""):
                selected.write_text(value, encoding="utf-8")
                with self.assertRaises(ValueError):
                    load_observations(observations, selected, 1)
            for field, values in (
                ("id", np.array(["甲", "甲"])), ("raw", wave[:0]), ("raw", wave + np.nan),
                ("sigma", np.array([0.0, 0.1])), ("sigma", np.array([0.5, np.nan])),
            ):
                np.savez(observations, **{**{"id": ids, "raw": wave, "sigma": sd}, field: values})
                with self.assertRaises(ValueError):
                    load_observations(observations)

    def test_split_overlap(self):
        a = Truth(np.array(["a"]), np.array([[1., 2.]]), np.array(["first"]))
        collisions = (
            Truth(np.array(["a"]), np.array([[3., 4.]])),
            Truth(np.array(["b"]), np.array([[3., 4.]]), np.array(["first"])),
            Truth(np.array(["b"]), a.clean.copy()),
        )
        for other in collisions:
            with self.assertRaises(ValueError):
                check_splits(a, other)

    def test_cli_training_checkpoint_and_benchmark(self):
        with tempfile.TemporaryDirectory() as path:
            root = Path(path)
            settings = root / "settings.json"
            settings.write_text(json.dumps({
                "model": {"kernel_groups": [[2, 2], [5, 3]], "potential": "debias"},
                "sure": {"steps": 2}, "train": {"epochs": 3, "batch_size": 5},
            }), encoding="utf-8")

            def run(*args, outcome=0):
                stream = io.StringIO()
                with contextlib.redirect_stdout(stream), contextlib.redirect_stderr(stream):
                    code = main(list(map(str, args)))
                self.assertEqual(code, outcome, stream.getvalue())

            data = root / "data"
            run("make-fixture", "--length", 31, "--out", data)
            splits = [data / f"{name}.npz" for name in ("train", "val", "test")]
            observations = [load_observations(p) for p in splits]
            truths = [load_truth(p, obs) for p, obs in zip(splits, observations, strict=True)]
            self.assertEqual([len(obs.ids) for obs in observations], [24, 6, 6])
            for i, truth in enumerate(truths):
                for other in truths[:i]:
                    check_splits(truth, other)
            train, val, test = splits
            trained = root / "train"
            run("train", "--train", train, "--val", val, "--epochs", 2, "--config", settings, "--out", trained)
            weights = trained / "best.pt"
            model, meta = load_checkpoint(weights)
            val_obs = observations[1]
            with torch.inference_mode():
                validation_d = model(torch.tensor(val_obs.raw), torch.tensor(val_obs.sigma)).numpy()
            self.assertAlmostEqual(meta["validation_mse"], np.mean((validation_d - truths[1].clean)**2))
            with (trained / "history.csv").open(encoding="utf-8", newline="") as stream:
                history = list(csv.DictReader(stream))
            self.assertEqual(len(history), 2)
            best = min(history, key=lambda row: float(row["validation_mse"]))
            self.assertEqual(int(best["epoch"]), meta["best_epoch"])

            test_obs = observations[2]
            hidden = root / "hidden.npz"
            altered = root / "altered.npz"
            fields = {"id": test_obs.ids, "raw": test_obs.raw, "sigma": test_obs.sigma}
            np.savez(hidden, **fields)
            np.savez(altered, **fields, clean=truths[2].clean + 2)
            frozen, frozen_altered = root / "frozen", root / "frozen_altered"
            run("predict", "--mode", "frozen", "--checkpoint", weights, "--input", hidden, "--out", frozen)
            run("predict", "--mode", "frozen", "--checkpoint", weights, "--input", altered, "--out", frozen_altered)
            with (
                np.load(frozen / "predictions.npz", allow_pickle=False) as one,
                np.load(frozen_altered / "predictions.npz", allow_pickle=False) as two,
            ):
                np.testing.assert_array_equal(one["prediction_normalized"], two["prediction_normalized"])
                with torch.inference_mode():
                    expected = model(torch.tensor(test_obs.raw), torch.tensor(test_obs.sigma)).numpy()
                np.testing.assert_allclose(one["prediction_normalized"], expected, atol=1e-13)
            run("predict", "--mode", "frozen", "--boundary", "valid", "--checkpoint", weights, "--input", test,
                "--out", root / "conflict", outcome=1)
            corrupted = torch.load(weights, weights_only=True)
            del corrupted["state_dict"]["kernels.0"]
            broken = root / "broken.pt"
            torch.save(corrupted, broken)
            with self.assertRaises(RuntimeError):
                load_checkpoint(broken)

            command = (
                "bench", "--panel", "fixture", "--methods", "raw", "conv_sure", "conv_frozen",
                "haar_sure_v1", "fft_wiener_v1", "--config", settings, "--checkpoint", weights,
            )
            first, second = root / "bench", root / "bench_altered"
            run(*command, "--input", test, "--out", first)
            run(*command, "--input", altered, "--out", second)
            for method in ("raw", "conv_sure", "conv_frozen", "haar_sure_v1", "fft_wiener_v1"):
                with (
                    np.load(first / method / "predictions.npz", allow_pickle=False) as one,
                    np.load(second / method / "predictions.npz", allow_pickle=False) as two,
                ):
                    np.testing.assert_array_equal(one["prediction_normalized"], two["prediction_normalized"])
            manifest = json.loads((first / "run.json").read_text(encoding="utf-8"))
            self.assertTrue(all(count["completed"] == 6 for count in manifest["methods"].values()))
            with (first / "records.csv").open(encoding="utf-8", newline="") as stream:
                records = list(csv.DictReader(stream))
            with (second / "records.csv").open(encoding="utf-8", newline="") as stream:
                changed_scores = list(csv.DictReader(stream))
            self.assertEqual(len(records), 30)
            self.assertTrue(all(a["mse"] != b["mse"] for a, b in zip(records, changed_scores, strict=True)))


if __name__ == "__main__":
    unittest.main()
