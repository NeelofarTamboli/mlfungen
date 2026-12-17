"""End-to-end tests for the version two trainer and checkpoint comparison.

`tests/test_cnn_v2.py` covers the architectures in `models/cnn_v2.py` directly.
These tests instead drive `models.train_cnn_v2` and `models.compare_models_v2`
through their entry points, so the pieces the architecture tests never touch --
argument handling, the split tables, the saved checkpoint, the JSON summary and
the per-site prediction file -- stay covered.
"""

from __future__ import annotations

import contextlib
import io
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch

from models.cnn_v2 import build_model, config_from_checkpoint
from models.compare_models_v2 import cnn_predictions
from models.train_cnn_v2 import main as train_cnn_v2

STORED_CONTEXT = 120
N_SITES = 12


def write_inputs(root: Path, n_sites: int = N_SITES, stored_context: int = STORED_CONTEXT) -> tuple[Path, Path]:
    """A paired site table and nucleotide-code array, as the trainer expects."""
    sites = root / "sites.tsv"
    sequences = root / "sequences.npy"
    # Four of each split, so every loader has more than one batch to iterate.
    splits = ["train", "validation", "test"] * (n_sites // 3)
    rng = np.random.default_rng(0)
    pd.DataFrame(
        {
            "site_id": [f"site{index}" for index in range(n_sites)],
            "chrom": ["chr1"] * n_sites,
            "strand": ["+"] * n_sites,
            "usage_rep1": rng.uniform(0.1, 0.9, n_sites),
            "usage_rep2": rng.uniform(0.1, 0.9, n_sites),
            "split": splits,
        }
    ).to_csv(sites, sep="\t", index=False)
    np.save(sequences, rng.integers(0, 4, size=(n_sites, stored_context), dtype=np.uint8))
    return sites, sequences


def run_trainer(extra: list[str], root: Path, output: Path) -> None:
    sites, sequences = write_inputs(root)
    arguments = [
        "train_cnn_v2",
        "--sites",
        str(sites),
        "--sequences",
        str(sequences),
        "--epochs",
        "1",
        "--batch-size",
        "2",
        "--device",
        "cpu",
        "--no-progress",
        "--out",
        str(output),
        *extra,
    ]
    with patch("sys.argv", arguments), contextlib.redirect_stdout(io.StringIO()):
        train_cnn_v2()


class TrainCNNV2Test(unittest.TestCase):
    def test_training_writes_checkpoint_summary_and_predictions(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            output = root / "run.pt"
            run_trainer(["--context", "80", "--architecture", "dilated", "--channels", "4"], root, output)

            self.assertTrue(output.exists())
            saved = torch.load(output, map_location="cpu", weights_only=True)
            self.assertEqual(saved["model_config"]["context"], 80)
            self.assertEqual(saved["model_config"]["architecture"], "dilated")
            self.assertEqual(saved["context"], 80)
            self.assertGreaterEqual(saved["receptive_field"], 80)
            self.assertEqual(saved["best_epoch"], 1)

            summary = json.loads(output.with_suffix(".json").read_text())
            self.assertEqual(summary["model_config"], saved["model_config"])
            self.assertEqual(summary["architecture"], "dilated")
            self.assertEqual(summary["epochs"], 1)
            # Four sites per split, as write_inputs lays them out.
            self.assertEqual(summary["n_train"], 4)
            self.assertEqual(summary["n_validation"], 4)
            self.assertEqual(summary["n_test"], 4)
            for metric in ("mae", "rmse", "pearson", "r2"):
                self.assertIn(metric, summary["test"]["all"])
            self.assertEqual(summary["checkpoint"], str(output))

            predictions = pd.read_csv(summary["predictions"], sep="\t")
            self.assertEqual(sorted(predictions["split"].unique()), ["test", "validation"])
            self.assertEqual(len(predictions), 8)
            self.assertEqual(
                ["site_id", "chrom", "split", "target", "prediction"], list(predictions.columns)
            )
            self.assertTrue(np.isfinite(predictions["prediction"]).all())

    def test_saved_checkpoint_reloads_into_a_matching_model(self) -> None:
        """The strict state_dict load is what catches a config/weights mismatch."""
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            output = root / "run.pt"
            run_trainer(
                [
                    "--context",
                    "80",
                    "--architecture",
                    "deep",
                    "--channels",
                    "4",
                    "--units-per-stage",
                    "1",
                    "--positional-channels",
                    "5",
                ],
                root,
                output,
            )

            saved = torch.load(output, map_location="cpu", weights_only=True)
            config = config_from_checkpoint(saved)
            self.assertEqual(config.architecture, "deep")
            self.assertEqual(config.positional_channels, 5)
            model = build_model(config)
            model.load_state_dict(saved["model_state"])

    def test_visible_context_is_recorded_in_the_summary(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            output = root / "run.pt"
            run_trainer(
                ["--context", "80", "--visible-context", "40", "--architecture", "dilated", "--channels", "4"],
                root,
                output,
            )

            summary = json.loads(output.with_suffix(".json").read_text())
            self.assertEqual(summary["visible_context"], 40)
            self.assertEqual(summary["model_config"]["visible_context"], 40)

    def test_default_output_path_carries_context_architecture_and_mask(self) -> None:
        """The results/ filename is how runs are told apart, so it is worth pinning."""
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            sites, sequences = write_inputs(root)
            arguments = [
                "train_cnn_v2",
                "--sites",
                str(sites),
                "--sequences",
                str(sequences),
                "--context",
                "80",
                "--visible-context",
                "40",
                "--architecture",
                "dilated",
                "--channels",
                "4",
                "--epochs",
                "1",
                "--batch-size",
                "2",
                "--device",
                "cpu",
                "--no-progress",
            ]
            # No --out, so the run names itself; cwd is moved so that the
            # default results/ directory lands inside the temporary tree.
            previous = Path.cwd()
            os.chdir(root)
            try:
                with patch("sys.argv", arguments), contextlib.redirect_stdout(io.StringIO()):
                    train_cnn_v2()
            finally:
                os.chdir(previous)

            expected = root / "results" / "cnn_80bp_mean_dilated_visible40bp_v2.pt"
            self.assertTrue(expected.exists())
            self.assertTrue(expected.with_suffix(".json").exists())

    def test_missing_inputs_raise_an_actionable_error(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            arguments = [
                "train_cnn_v2",
                "--sites",
                str(root / "absent.tsv"),
                "--sequences",
                str(root / "absent.npy"),
                "--context",
                "80",
                "--device",
                "cpu",
                "--no-progress",
            ]
            with patch("sys.argv", arguments), contextlib.redirect_stdout(io.StringIO()):
                with self.assertRaisesRegex(FileNotFoundError, "training input"):
                    train_cnn_v2()

    def test_mismatched_sites_and_sequences_are_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            sites, sequences = write_inputs(root)
            np.save(sequences, np.zeros((N_SITES - 1, STORED_CONTEXT), dtype=np.uint8))
            arguments = [
                "train_cnn_v2",
                "--sites",
                str(sites),
                "--sequences",
                str(sequences),
                "--context",
                "80",
                "--device",
                "cpu",
                "--no-progress",
            ]
            with patch("sys.argv", arguments), contextlib.redirect_stdout(io.StringIO()):
                with self.assertRaisesRegex(ValueError, "do not match site rows"):
                    train_cnn_v2()


class CompareModelsV2Test(unittest.TestCase):
    def test_predictions_round_trip_from_a_trained_checkpoint(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            output = root / "run.pt"
            run_trainer(["--context", "80", "--architecture", "dilated", "--channels", "4"], root, output)

            column, predictions = cnn_predictions(output, root / "sequences.npy", batch_size=4)
            self.assertEqual(column, "prediction_cnn_80bp_dilated")
            self.assertEqual(predictions.shape, (N_SITES,))
            self.assertTrue(np.isfinite(predictions).all())
            self.assertTrue(((predictions >= 0) & (predictions <= 1)).all())

    def test_masked_checkpoint_gets_its_own_column(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            output = root / "run.pt"
            run_trainer(
                ["--context", "80", "--visible-context", "40", "--architecture", "dilated", "--channels", "4"],
                root,
                output,
            )

            column, predictions = cnn_predictions(output, root / "sequences.npy", batch_size=4)
            self.assertEqual(column, "prediction_cnn_80bp_dilated_visible40bp")
            self.assertEqual(predictions.shape, (N_SITES,))


if __name__ == "__main__":
    unittest.main()
